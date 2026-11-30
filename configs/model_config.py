from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    block_size: int = 512      # Maximum context length (T)
    n_layer: int = 6           # Number of Transformer blocks
    n_head: int = 6            # Number of attention heads
    d_model: int = 384         # Embedding / hidden dimension (C)
    dropout: float = 0.1       # Dropout rate for regularization
    bias: bool = False         # Bias in Linear/LayerNorm layers

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


# Preset configurations for experiments on RTX 5070 (8 GB VRAM)
MODEL_PRESETS: dict[str, GPTConfig] = {
    "nano": GPTConfig(
        vocab_size=16384,
        block_size=512,
        n_layer=6,
        n_head=6,
        d_model=384,
        dropout=0.1,
    ),
    "small": GPTConfig(
        vocab_size=16384,
        block_size=512,
        n_layer=8,
        n_head=8,
        d_model=512,
        dropout=0.1,
    ),
}