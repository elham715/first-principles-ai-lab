"""Low-Rank Adaptation (LoRA) & Soft MixLoRA from Scratch.

Implements:
- Hu et al. (2021) — LoRA: W = W_0 + (alpha / r) * B @ A with frozen W_0, B = 0 step-0 identity,
  O(r) associative contraction (x @ A^T) @ B^T, and lossless merge()/unmerge().
- Li et al. (2024) — MixLoRA: Soft routed multi-expert LoRA banks over a frozen linear layer.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen nn.Linear wrapped with trainable low-rank factors A (r, d_in) and B (d_out, r)."""

    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        # Freeze base weights permanently
        for p in self.base_layer.parameters():
            p.requires_grad = False

        d_out, d_in = base_layer.weight.shape
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute y = W_0 x + (alpha / r) * ((x A^T) B^T) in O(r) intermediate memory."""
        if self.merged:
            return self.base_layer(x)
        base_out = self.base_layer(x)
        # Associative contraction: (..., d_in) -> (..., r) -> (..., d_out)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge(self) -> None:
        """Fold (alpha / r) * B @ A into W_0 for zero-overhead inference."""
        if not self.merged:
            self.base_layer.weight.add_(self.lora_B @ self.lora_A, alpha=self.scaling)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Subtract (alpha / r) * B @ A from W_0 to resume adapter training."""
        if self.merged:
            self.base_layer.weight.sub_(self.lora_B @ self.lora_A, alpha=self.scaling)
            self.merged = False


class MixLoRALinear(nn.Module):
    """Soft Mixture-of-Experts LoRA (Li et al., 2024) with K expert adapters and linear router."""

    def __init__(
        self,
        base_layer: nn.Linear,
        num_experts: int = 3,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        d_out, d_in = base_layer.weight.shape
        self.num_experts = num_experts
        self.scaling = alpha / rank
        self.router = nn.Linear(d_in, num_experts, bias=False)
        self.lora_A = nn.Parameter(torch.empty(num_experts, rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(num_experts, d_out, rank))
        for k in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A[k], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_in) -> (B, T, d_out) with soft expert routing weights."""
        base_out = self.base_layer(x)
        gates = F.softmax(self.router(x), dim=-1)  # (B, T, K)
        # Compute each expert's low-rank delta and blend via router gates
        delta = torch.zeros_like(base_out)
        for k in range(self.num_experts):
            expert_k = F.linear(F.linear(x, self.lora_A[k]), self.lora_B[k]) * self.scaling
            delta = delta + gates[..., k : k + 1] * expert_k
        return base_out + delta


if __name__ == "__main__":
    torch.manual_seed(0)
    base = nn.Linear(64, 64, bias=False)
    x = torch.randn(2, 8, 64)
    y_base = base(x)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    step0_diff = (lora(x) - y_base).abs().max().item()
    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)
    y_unmerged = lora(x)
    lora.merge()
    y_merged = lora(x)
    merge_diff = (y_unmerged - y_merged).abs().max().item()
    print(f"LoRA step-0 identity diff={step0_diff:.2e} | merge equivalence diff={merge_diff:.2e}")
