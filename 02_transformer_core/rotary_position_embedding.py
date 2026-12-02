"""Rotary Position Embedding — RoPE (Su et al., 2021).

Applies 2D plane rotations to pairs of channels in Q and K so that the inner
product <RoPE(q, m), RoPE(k, n)> depends strictly on relative distance (m - n).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotation tables of shape (max_seq_len, head_dim // 2)."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}.")
    # (head_dim // 2,)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    # (max_seq_len,)
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    # (max_seq_len, head_dim // 2)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """Apply 2D rotary embeddings to x of shape (B, H, T, d_k)."""
    _, _, seq_len, head_dim = x.shape
    # (1, 1, T, d_k // 2)
    cos_t = cos[start_pos : start_pos + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin_t = sin[start_pos : start_pos + seq_len].to(x.dtype).unsqueeze(0).unsqueeze(0)

    # Split into even/odd pairs: (B, H, T, d_k // 2)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    out_even = x_even * cos_t - x_odd * sin_t
    out_odd = x_even * sin_t + x_odd * cos_t

    # Interleave back to (B, H, T, d_k)
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RotaryPositionEmbedding(nn.Module):
    """Stateful RoPE cache module."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        cos, sin = precompute_rope_freqs(head_dim, max_seq_len, theta=theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        return apply_rope(x, self.cos, self.sin, start_pos=start_pos)


if __name__ == "__main__":
    torch.manual_seed(0)
    rope = RotaryPositionEmbedding(head_dim=32, max_seq_len=128)
    q = torch.randn(1, 1, 1, 32)
    k = torch.randn(1, 1, 1, 32)
    # Relative position invariance: <R(q, 5), R(k, 2)> == <R(q, 15), R(k, 12)>
    dot_a = (rope(q, start_pos=5) * rope(k, start_pos=2)).sum().item()
    dot_b = (rope(q, start_pos=15) * rope(k, start_pos=12)).sum().item()
    print(f"RoPE relative-distance dot diff: {abs(dot_a - dot_b):.2e}")
