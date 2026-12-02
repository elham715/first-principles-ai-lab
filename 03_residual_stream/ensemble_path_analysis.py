"""Residual Ensemble Path-Length Lesion Analysis (Veit et al., 2016).

Demonstrates that a residual network behaves like an ensemble of 2^L paths:
dropping a single residual block causes graceful degradation, whereas dropping
a layer in an equivalent plain (non-residual) network collapses the output.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ToggleableStack(nn.Module):
    """Deep MLP stack supporting both residual (x + F(x)) and plain (F(x)) modes."""

    def __init__(self, d_model: int = 32, n_layers: int = 10, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model, bias=False),
                nn.ReLU(),
                nn.Linear(d_model, d_model, bias=False),
            )
            for _ in range(n_layers)
        ])
        for seq in self.layers:
            if residual:
                nn.init.normal_(seq[2].weight, std=0.1 / (n_layers ** 0.5))
            else:
                nn.init.kaiming_normal_(seq[0].weight, nonlinearity="relu")
                nn.init.kaiming_normal_(seq[2].weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor, drop_layers: set[int] | None = None) -> torch.Tensor:
        drop_layers = drop_layers or set()
        h = x
        for idx, layer in enumerate(self.layers):
            if idx in drop_layers:
                if not self.residual:
                    # Plain network without skip connection loses the layer transform completely
                    h = torch.zeros_like(h)
                continue
            h = h + layer(h) if self.residual else layer(h)
        return h


def run_lesion_experiment(d_model: int = 32, n_layers: int = 10, seed: int = 0) -> dict[str, float]:
    """Compare relative output perturbation when dropping a middle layer in Residual vs Plain stacks."""
    torch.manual_seed(seed)
    x = torch.randn(32, d_model)
    res_net = ToggleableStack(d_model=d_model, n_layers=n_layers, residual=True)
    plain_net = ToggleableStack(d_model=d_model, n_layers=n_layers, residual=False)

    mid = n_layers // 2
    with torch.no_grad():
        y_res_full = res_net(x)
        y_res_drop = res_net(x, drop_layers={mid})
        res_rel_err = (y_res_full - y_res_drop).norm() / y_res_full.norm().clamp_min(1e-8)

        y_plain_full = plain_net(x)
        y_plain_drop = plain_net(x, drop_layers={mid})
        plain_rel_err = (y_plain_full - y_plain_drop).norm() / y_plain_full.norm().clamp_min(1e-8)

    return {
        "residual_drop_rel_error": float(res_rel_err.item()),
        "plain_drop_rel_error": float(plain_rel_err.item()),
    }


if __name__ == "__main__":
    out = run_lesion_experiment()
    print(
        f"Single-layer drop relative error -> "
        f"Residual: {out['residual_drop_rel_error']:.4f} | Plain: {out['plain_drop_rel_error']:.4f}"
    )
