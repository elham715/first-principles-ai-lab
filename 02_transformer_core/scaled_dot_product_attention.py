"""Multi-Head & Grouped-Query Attention with Causal Masking & RoPE.

Implements:
- Scaled Dot-Product Attention (Vaswani et al., 2017)
- Grouped-Query Attention — GQA (Ainslie et al., 2023) via zero-copy expand/reshape
- Optional RoPE (Su et al., 2021) and KV cache support for autoregressive decoding.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rotary_position_embedding import RotaryPositionEmbedding


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Broadcast KV heads (B, H_kv, T, d_k) -> (B, H_kv * n_rep, T, d_k) without copying memory until needed."""
    if n_rep == 1:
        return x
    b, h_kv, t, d_k = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d_k).reshape(b, h_kv * n_rep, t, d_k)


class GroupedQueryAttention(nn.Module):
    """Causal Multi-Head (n_kv_heads == n_heads) or Grouped-Query Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        use_rope: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads}).")

        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_len=max_seq_len) if use_rope else None

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass: x of shape (B, T, D) -> (out (B, T, D), updated (K, V) cache)."""
        b, t, _ = x.shape

        # Project and reshape: Q -> (B, H, T, d_k), K/V -> (B, H_kv, T, d_k)
        q = self.w_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, start_pos=start_pos)
            k = self.rope(k, start_pos=start_pos)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        # Broadcast KV heads to match Q heads: (B, H, T_total, d_k)
        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        # Attention scores: (B, H, T, T_total)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        if is_causal and t > 1:
            t_total = k_exp.shape[2]
            causal_mask = torch.triu(
                torch.full((t, t_total), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=t_total - t + 1,
            )
            scores = scores + causal_mask

        probs = F.softmax(scores, dim=-1)
        probs = self.attn_dropout(probs)

        # Weighted sum: (B, H, T, d_k) -> (B, T, D)
        out = torch.matmul(probs, v_exp)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.w_o(out), new_cache


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = GroupedQueryAttention(d_model=128, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 16, 128)
    out, (k, v) = attn(x)
    print(f"GQA out={tuple(out.shape)} | K cache={tuple(k.shape)} | V cache={tuple(v.shape)}")
