import argparse
import os
import torch
import torch.nn.functional as F

from configs.model_config import GPTConfig
from model.transformer import HindiGPT
from tokenizer.tokenizer import HindiTokenizer


@torch.no_grad()
def generate_stream(
    model: HindiGPT,
    tokenizer: HindiTokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.8,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
    stop_on_eos: bool = False,
    device: str = "cuda",
) -> str:
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(prompt, end="", flush=True)
    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # (1, vocab_size)

        # Penalize previously generated tokens to prevent Wikipedia heading loops
        if repetition_penalty != 1.0 and generated_ids:
            for prev_id in set(generated_ids[-64:]):
                if logits[0, prev_id] > 0:
                    logits[0, prev_id] /= repetition_penalty
                else:
                    logits[0, prev_id] *= repetition_penalty

        logits = logits / max(temperature, 1e-5)

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        token_id = int(next_token.item())

        if token_id == tokenizer.eos_id:
            if stop_on_eos:
                break
            # Replace mid-stream document boundary with a clean paragraph break
            print("\n\n", end="", flush=True)
            generated_ids.append(token_id)
            idx = torch.cat((idx, next_token), dim=1)
            continue

        generated_ids.append(token_id)
        idx = torch.cat((idx, next_token), dim=1)
        print(tokenizer.decode([token_id], skip_special_tokens=True), end="", flush=True)

    print("\n")
    return prompt + tokenizer.decode(generated_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hindi text from trained HindiGPT checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/hindi_gpt_small/best_model.pt",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="artifacts/tokenizer/hindi_bpe_16384.json",
    )
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model_cfg = GPTConfig(**ckpt["model_config"])
    model = HindiGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    tokenizer = HindiTokenizer(args.tokenizer_path)
    print(
        f"Loaded checkpoint from step {ckpt['step']} "
        f"(val_loss={ckpt['val_loss']:.4f}) on {device}\n"
        + "=" * 60
    )

    if args.interactive:
        while True:
            prompt = input("\nPrompt (or 'exit'): ").strip()
            if prompt.lower() in {"exit", "quit"}:
                break
            if not prompt:
                continue
            print("-" * 60)
            generate_stream(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                device=device,
            )
    else:
        demo_prompts = [
            "भारतीय स्वतंत्रता संग्राम में महात्मा गांधी ने",
            "पृथ्वी सौरमंडल का एक महत्वपूर्ण ग्रह है जो",
            "भारत की राजधानी नई दिल्ली में",
            "विज्ञान और प्रौद्योगिकी के क्षेत्र में",
        ]
        for p in demo_prompts:
            print("-" * 60)
            generate_stream(
                model,
                tokenizer,
                p,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                device=device,
            )


if __name__ == "__main__":
    main()