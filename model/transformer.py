import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import CausalSelfAttention
from configs.model_config import GPTConfig, MODEL_PRESETS


class FeedForward(nn.Module):
    """Position-wise MLP with 4x hidden expansion and GELU activation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.d_model, 4 * config.d_model, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.d_model, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer decoder block with residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class HindiGPT(nn.Module):
    """Decoder-only Transformer language model for Hindi text generation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.d_model),
                wpe=nn.Embedding(config.block_size, config.d_model),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.d_model, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share parameters between input token embeddings and output logits
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)
        # GPT-2 scaled initialization for residual projection layers
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, non_embedding: bool = True) -> int:
        """Return total trainable parameter count (optionally subtracting positional embeddings)."""
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length ({T}) exceeds model block_size ({self.config.block_size})."
            )

        device = idx.device
        pos = torch.arange(0, T, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)       # (B, T, C)
        pos_emb = self.transformer.wpe(pos)       # (T, C)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)              # (B, T, vocab_size)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
            return logits, loss

        # During inference without targets, only compute logits for the final token position
        logits = self.lm_head(x[:, [-1], :])      # (B, 1, vocab_size)
        return logits, None

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        eos_id: int | None = 0,
    ) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` given conditioning context `idx` (B, T)."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

            if eos_id is not None and idx.size(0) == 1 and int(next_token.item()) == eos_id:
                break

        return idx


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing HindiGPT on device: {device}")

    for name, cfg in MODEL_PRESETS.items():
        model = HindiGPT(cfg).to(device)
        x = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
        y = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

        logits, loss = model(x, y)
        expected_init_loss = math.log(cfg.vocab_size)
        print(
            f"[{name.upper()}] Non-emb params: {model.count_parameters() / 1e6:.2f}M | "
            f"Logits: {tuple(logits.shape)} | Init loss: {loss.item():.4f} "
            f"(expected ~{expected_init_loss:.4f})"
        )

        # Verify causal masking: changing token at t=10 must NOT alter logits at t < 10
        model.eval()
        with torch.no_grad():
            logits_a, _ = model(x, y)
            x_mod = x.clone()
            x_mod[:, 10] = (x_mod[:, 10] + 1) % cfg.vocab_size
            logits_b, _ = model(x_mod, y)
            assert torch.allclose(logits_a[:, :10, :], logits_b[:, :10, :], atol=1e-5), (
                "Causal mask leak detected!"
            )

    print("All model shape, initial loss, and causal mask checks PASSED!")