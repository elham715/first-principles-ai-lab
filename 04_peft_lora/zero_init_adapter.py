"""Zero-Initialized Gated Attention Adapter (Zhang et al., 2023 — LLaMA-Adapter).

Injects learnable soft-prompt key/value prefixes into attention via a zero-initialized
scalar gate tanh(gate) so that at step 0 the pretrained attention output is preserved identically.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroInitGatedAdapter(nn.Module):
    """Zero-initialized gated cross-attention adapter for frozen Transformer layers."""

    def __init__(self, d_model: int, n_heads: int, adapter_len: int = 10) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Learnable prefix keys/values: (1, H, adapter_len, d_k)
        self.adapter_k = nn.Parameter(torch.randn(1, n_heads, adapter_len, self.head_dim) * 0.02)
        self.adapter_v = nn.Parameter(torch.randn(1, n_heads, adapter_len, self.head_dim) * 0.02)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Zero-initialized per-head gate guarantees exact step-0 identity
        self.gate = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gated adapter residual delta of shape (B, T, D)."""
        b, t, _ = x.shape
        q = self.w_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, d_k)
        scores = torch.matmul(q, self.adapter_k.transpose(-2, -1)) * self.scale  # (B, H, T, L)
        probs = F.softmax(scores, dim=-1)
        # Gate starts at tanh(0) = 0 -> exact zero perturbation at step 0
        gated = torch.tanh(self.gate) * torch.matmul(probs, self.adapter_v)
        merged = gated.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.w_o(merged)


if __name__ == "__main__":
    torch.manual_seed(0)
    adapter = ZeroInitGatedAdapter(d_model=64, n_heads=4, adapter_len=8)
    x = torch.randn(2, 12, 64)
    delta0 = adapter(x)
    print(f"Step-0 adapter delta max abs: {delta0.abs().max().item():.2e}")
