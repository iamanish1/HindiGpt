from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_preset: str = "small"          # "nano" (~17M) or "small" (~34M)
    train_bin: str = "artifacts/tokenized/train.bin"
    val_bin: str = "artifacts/tokenized/val.bin"
    tokenizer_path: str = "artifacts/tokenizer/hindi_bpe_16384.json"
    out_dir: str = "artifacts/checkpoints/hindi_gpt_small"

    # Batch & sequence dimensions (effective tokens/step = batch_size * grad_accum_steps * block_size)
    batch_size: int = 16
    grad_accum_steps: int = 4            # 16 * 4 * 512 = 32,768 tokens per optimizer update
    max_steps: int = 4000                # ~131M tokens (~2 epochs over 64M Hindi Wiki tokens)

    # Optimizer & LR schedule
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Evaluation, logging & checkpointing
    eval_interval: int = 250
    eval_iters: int = 25
    log_interval: int = 10
    save_interval: int = 500
    sample_prompt: str = "भारत का इतिहास"
    seed: int = 42