"""Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight
Eliminates mean-centering from LayerNorm while preserving re-scaling invariance:
    RMSNorm(c * x) == RMSNorm(x)  for any scalar c > 0 (as eps -> 0).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the last dimension D."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor x of shape (..., D) -> (..., D)."""
        orig_dtype = x.dtype
        x_calc = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x
        # (..., D) -> (..., 1)
        rms = torch.rsqrt(x_calc.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_calc * rms).to(orig_dtype)
        return out * self.weight


if __name__ == "__main__":
    torch.manual_seed(0)
    norm = RMSNorm(d_model=64, eps=1e-8)
    x = torch.randn(2, 16, 64)
    y1 = norm(x)
    y2 = norm(7.5 * x)
    max_diff = (y1 - y2).abs().max().item()
    print(f"RMSNorm shape: {tuple(y1.shape)} | Scale invariance max diff: {max_diff:.2e}")
