"""SwiGLU Feed-Forward Network (Shazeer, 2020).

SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down
Hidden dimension defaults to 2/3 of 4*d_model = (8/3)*d_model rounded to multiple_of
to match standard 2-matrix FFN parameter count.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    """Swish-Gated Linear Unit feed-forward block."""

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        multiple_of: int = 64,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_ff is None:
            raw_ff = int((8 * d_model) / 3)
            d_ff = multiple_of * ((raw_ff + multiple_of - 1) // multiple_of)
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform x of shape (B, T, D) -> (B, T, D)."""
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    ffn = SwiGLUFFN(d_model=128)
    x = torch.randn(2, 16, 128)
    y = ffn(x)
    print(f"SwiGLU d_ff={ffn.d_ff} | output shape={tuple(y.shape)}")
