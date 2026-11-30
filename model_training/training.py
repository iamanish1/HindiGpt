from contextlib import nullcontext
import json
import math
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from configs.model_config import GPTConfig
from model.transformer import HindiGPT
from tokenizer.tokenizer import HindiTokenizer


class AlignedSFTDataset(Dataset):
    """Each item is a complete, role-aligned <|user|> -> <|assistant|> turn padded with -100."""

    def __init__(self, jsonl_path: str, tokenizer: HindiTokenizer, block_size: int = 512) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        self.block_size = block_size

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt_str = f"<|user|>\n{row['user'].strip()}\n<|assistant|>\n"
                reply_str = row["assistant"].strip()

                prompt_ids = tokenizer.encode(prompt_str, add_eos=False)
                reply_ids = tokenizer.encode(reply_str, add_eos=True)

                full_ids = (prompt_ids + reply_ids)[: block_size + 1]
                mask = (([0] * len(prompt_ids)) + ([1] * len(reply_ids)))[: block_size + 1]

                if sum(mask[1:]) == 0:
                    continue
                self.samples.append((full_ids, mask))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids, mask = self.samples[idx]
        x_list = ids[:-1]
        y_list = [tok if m == 1 else -100 for tok, m in zip(ids[1:], mask[1:])]

        pad_len = self.block_size - len(x_list)
        if pad_len > 0:
            x_list = x_list + [0] * pad_len
            y_list = y_list + [-100] * pad_len

        return torch.tensor(x_list, dtype=torch.long), torch.tensor(y_list, dtype=torch.long)


@torch.no_grad()
def sample_reply(model: HindiGPT, tokenizer: HindiTokenizer, user_text: str, device: str) -> str:
    model.eval()
    prompt = f"<|user|>\n{user_text}\n<|assistant|>\n"
    p_ids = tokenizer.encode(prompt)
    idx = torch.tensor([p_ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []

    for _ in range(160):
        logits, _ = model(idx[:, -model.config.block_size :])
        logits = logits[:, -1, :]
        for prev_id in set(gen_ids[-48:]):
            logits[0, prev_id] = logits[0, prev_id] / 1.18 if logits[0, prev_id] > 0 else logits[0, prev_id] * 1.18
        logits = logits / 0.65
        v, _ = torch.topk(logits, 30)
        logits[logits < v[:, [-1]]] = float("-inf")
        next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        tid = int(next_tok.item())
        if tid == tokenizer.eos_id:
            break
        gen_ids.append(tid)
        idx = torch.cat((idx, next_tok), dim=1)

        decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if "<|user|>" in decoded_so_far:
            decoded_so_far = decoded_so_far.split("<|user|>")[0]
            model.train()
            return decoded_so_far.strip()

    model.train()
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else nullcontext()
    )

    base_ckpt_path = "artifacts/checkpoints/hindi_gpt_small/best_model.pt"
    out_dir = "artifacts/checkpoints/hindi_gpt_sft"
    os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=True)
    model_cfg = GPTConfig(**ckpt["model_config"])
    model_cfg.dropout = 0.05

    model = HindiGPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    tokenizer = HindiTokenizer("artifacts/tokenizer/hindi_bpe_16384.json")
    train_ds = AlignedSFTDataset("artifacts/sft/train.jsonl", tokenizer, model_cfg.block_size)
    val_ds = AlignedSFTDataset("artifacts/sft/val.jsonl", tokenizer, model_cfg.block_size)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    max_lr = 1.5e-4
    min_lr = 1.5e-5
    warmup_steps = 120
    max_steps = 2500
    grad_accum = 2
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05)

    best_val = float("inf")
    train_iter = iter(train_loader)
    t0 = time.time()

    print(f"Starting Aligned SFT ({len(train_ds):,} turns) on {device}...")
    model.train()

    for step in range(max_steps):
        if step < warmup_steps:
            lr = max_lr * (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            with amp_ctx:
                _, loss = model(x, y)
                (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"SFT Step {step:4d}/{max_steps} | Train Loss: {step_loss:.4f} | LR: {lr:.2e} | {time.time() - t0:.1f}s")
            t0 = time.time()

        if step > 0 and (step % 250 == 0 or step == max_steps - 1):
            model.eval()
            val_losses = []
            with torch.no_grad():
                for i, (vx, vy) in enumerate(val_loader):
                    if i >= 20:
                        break
                    vx, vy = vx.to(device), vy.to(device)
                    with amp_ctx:
                        _, vloss = model(vx, vy)
                    val_losses.append(float(vloss.item()))
            val_loss = sum(val_losses) / max(1, len(val_losses))

            reply_1 = sample_reply(model, tokenizer, "और भाई कैसा है", device)
            reply_2 = sample_reply(model, tokenizer, "पानी बचाना क्यों ज़रूरी है", device)
            reply_3 = sample_reply(model, tokenizer, "भारत की स्वतंत्रता संग्राम के बारे में बताइए", device)
            print(f"\n>>> [SFT Eval @ {step}] Val Loss: {val_loss:.4f}")
            print(f">>> User: और भाई कैसा है\n>>> Assistant: {reply_1}")
            print(f">>> User: पानी बचाना क्यों ज़रूरी है\n>>> Assistant: {reply_2}")
            print(f">>> User: भारत की स्वतंत्रता संग्राम के बारे में बताइए\n>>> Assistant: {reply_3}\n")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "step": step,
                        "model_config": model_cfg.__dict__,
                        "model_state_dict": model.state_dict(),
                        "val_loss": val_loss,
                    },
                    os.path.join(out_dir, "best_sft.pt"),
                )
            model.train()


if __name__ == "__main__":
    main()