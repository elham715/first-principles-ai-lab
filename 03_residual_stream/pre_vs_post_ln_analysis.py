"""Pre-LN vs Post-LN & DeepNet Gradient Variance Analysis.

Reproduces key depth-scaling stability findings from:
- He et al. (2015) — Identity skip connections
- Xiong et al. (2020) — Pre-LN vs Post-LN gradient norm behavior at initialization
- Wang et al. (2022) — DeepNet residual scaling alpha = (2 * N)^(1/4)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualMLPBlock(nn.Module):
    """Single residual block supporting 'pre_ln', 'post_ln', and 'deepnet'."""

    def __init__(self, d_model: int, mode: str = "pre_ln", n_layers: int = 24) -> None:
        super().__init__()
        if mode not in {"pre_ln", "post_ln", "deepnet"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.alpha = (2.0 * n_layers) ** 0.25 if mode == "deepnet" else 1.0
        if mode == "deepnet":
            beta = (8.0 * n_layers) ** -0.25
            nn.init.xavier_normal_(self.fc1.weight, gain=beta)
            nn.init.xavier_normal_(self.fc2.weight, gain=beta)

    def _sublayer(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "pre_ln":
            return x + self._sublayer(self.norm(x))
        if self.mode == "post_ln":
            return self.norm(x + self._sublayer(x))
        # DeepNet Post-LN with residual amplification alpha
        return self.norm(x * self.alpha + self._sublayer(x))


class DeepResidualStack(nn.Module):
    """Configurable deep residual stack for measuring gradient norms across depth."""

    def __init__(self, d_model: int = 64, n_layers: int = 24, mode: str = "pre_ln") -> None:
        super().__init__()
        self.mode = mode
        self.blocks = nn.ModuleList([ResidualMLPBlock(d_model, mode=mode, n_layers=n_layers) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, 1)

    def measure_layer_gradient_norms(self, x: torch.Tensor) -> list[float]:
        """Run forward + backward and return gradient L2 norm at each layer's fc1 weight."""
        self.zero_grad()
        h = x
        for blk in self.blocks:
            h = blk(h)
        loss = self.head(h).pow(2).mean()
        loss.backward()
        return [float(blk.fc1.weight.grad.norm().item()) for blk in self.blocks]


def compare_normalization_modes(d_model: int = 64, n_layers: int = 24, seed: int = 42) -> dict[str, dict[str, float]]:
    """Compare early-vs-late layer gradient ratios across Pre-LN, Post-LN, and DeepNet."""
    results: dict[str, dict[str, float]] = {}
    for mode in ("pre_ln", "post_ln", "deepnet"):
        torch.manual_seed(seed)
        x = torch.randn(16, d_model)
        stack = DeepResidualStack(d_model=d_model, n_layers=n_layers, mode=mode)
        norms = stack.measure_layer_gradient_norms(x)
        results[mode] = {
            "first_layer_grad": norms[0],
            "last_layer_grad": norms[-1],
            "late_to_early_ratio": norms[-1] / max(norms[0], 1e-12),
            "mean_grad": sum(norms) / len(norms),
        }
    return results


if __name__ == "__main__":
    summary = compare_normalization_modes(d_model=64, n_layers=24)
    for mode, stats in summary.items():
        print(
            f"{mode:8s} | L0={stats['first_layer_grad']:.4f} | "
            f"L_last={stats['last_layer_grad']:.4f} | "
            f"ratio(last/first)={stats['late_to_early_ratio']:.2f}x"
        )
