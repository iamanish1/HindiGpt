import asyncio
from contextlib import asynccontextmanager
import json
import os
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import torch
import torch.nn.functional as F

from configs.model_config import GPTConfig
from inference.transliterate import hinglish_to_hindi
from model.transformer import HindiGPT
from tokenizer.tokenizer import HindiTokenizer


CHECKPOINT_PATH = os.getenv(
    "HINDIGPT_CKPT", "artifacts/checkpoints/hindi_gpt_sft/best_sft.pt"
)
TOKENIZER_PATH = os.getenv(
    "HINDIGPT_TOK", "artifacts/tokenizer/hindi_bpe_16384.json"
)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model_cfg = GPTConfig(**ckpt["model_config"])
    model = HindiGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = HindiTokenizer(TOKENIZER_PATH)

    state["device"] = device
    state["model"] = model
    state["tokenizer"] = tokenizer
    state["step"] = ckpt.get("step", 0)
    state["val_loss"] = round(float(ckpt.get("val_loss", 0.0)), 4)
    state["params_m"] = round(model.count_parameters() / 1e6, 2)

    print(
        f"[HindiGPT SFT Server] Loaded step {state['step']} "
        f"({state['params_m']}M params, val_loss={state['val_loss']}) on {device}"
    )
    yield
    state.clear()


app = FastAPI(title="HindiGPT Studio", lifespan=lifespan)

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class TransliterateRequest(BaseModel):
    text: str


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=140, ge=10, le=400)
    temperature: float = Field(default=0.70, ge=0.1, le=2.0)
    top_k: int = Field(default=35, ge=1, le=200)
    repetition_penalty: float = Field(default=1.18, ge=1.0, le=2.0)
    auto_transliterate: bool = True


@app.get("/")
async def index():
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.get("/api/info")
async def model_info():
    return {
        "device": state["device"],
        "step": state["step"],
        "val_loss": state["val_loss"],
        "params_m": state["params_m"],
        "vocab_size": state["tokenizer"].vocab_size,
    }


@app.post("/api/transliterate")
async def api_transliterate(req: TransliterateRequest):
    return {"hindi": hinglish_to_hindi(req.text)}


async def _token_stream(req: GenerateRequest) -> AsyncGenerator[str, None]:
    model: HindiGPT = state["model"]
    tokenizer: HindiTokenizer = state["tokenizer"]
    device: str = state["device"]

    hindi_prompt = (
        hinglish_to_hindi(req.prompt.strip())
        if req.auto_transliterate
        else req.prompt.strip()
    )

    yield f"data: {json.dumps({'type': 'meta', 'hindi_prompt': hindi_prompt}, ensure_ascii=False)}\n\n"

    # Wrap in exact SFT chat template used during training
    chat_prompt = f"<|user|>\n{hindi_prompt}\n<|assistant|>\n"
    prompt_ids = tokenizer.encode(chat_prompt, add_eos=False)
    if not prompt_ids:
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []
    emitted_len = 0

    with torch.no_grad():
        for _ in range(req.max_new_tokens):
            idx_cond = idx[:, -model.config.block_size :]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if req.repetition_penalty != 1.0 and generated_ids:
                for prev_id in set(generated_ids[-64:]):
                    if logits[0, prev_id] > 0:
                        logits[0, prev_id] /= req.repetition_penalty
                    else:
                        logits[0, prev_id] *= req.repetition_penalty

            logits = logits / max(req.temperature, 1e-5)

            if req.top_k > 0:
                v, _ = torch.topk(logits, min(req.top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = int(next_token.item())

            if token_id == tokenizer.eos_id:
                break

            generated_ids.append(token_id)
            idx = torch.cat((idx, next_token), dim=1)

            full_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            if "<|user|>" in full_decoded:
                clean_tail = full_decoded.split("<|user|>")[0][emitted_len:]
                if clean_tail:
                    yield f"data: {json.dumps({'type': 'token', 'text': clean_tail}, ensure_ascii=False)}\n\n"
                break

            delta = full_decoded[emitted_len:]
            if delta:
                emitted_len = len(full_decoded)
                yield f"data: {json.dumps({'type': 'token', 'text': delta}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.012)

    yield f"data: {json.dumps({'type': 'done', 'tokens_generated': len(generated_ids)})}\n\n"


@app.post("/api/generate")
async def api_generate(req: GenerateRequest):
    return StreamingResponse(
        _token_stream(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )