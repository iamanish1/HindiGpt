import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.model_config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA (FlashAttention-ready)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        # Fused Q, K, V linear projection: (B, T, C) -> (B, T, 3 * C)
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        # Output projection back into residual stream: (B, T, C) -> (B, T, C)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project and split into Query, Key, Value
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Native PyTorch scaled dot-product attention with causal masking
        attn_drop = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=attn_drop,
            is_causal=True,
        )

        # Concatenate heads: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y