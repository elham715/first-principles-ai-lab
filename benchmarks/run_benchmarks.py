"""CPU timing & numerical stability benchmarks across first-principles-ai-lab."""
from __future__ import annotations

import pathlib
import sys
import time
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in ("02_transformer_core", "03_residual_stream", "06_inference_systems"):
    sys.path.insert(0, str(ROOT / sub))

from pre_vs_post_ln_analysis import compare_normalization_modes
from paged_kv_cache import PagedKVCache, flash_attention_tiled


def bench_kv_cache_vs_cat(steps: int = 256, n_kv_heads: int = 4, head_dim: int = 32) -> None:
    t0 = time.perf_counter()
    k_cat = torch.empty(n_kv_heads, 0, head_dim)
    v_cat = torch.empty(n_kv_heads, 0, head_dim)
    for _ in range(steps):
        k_cat = torch.cat([k_cat, torch.randn(n_kv_heads, 1, head_dim)], dim=1)
        v_cat = torch.cat([v_cat, torch.randn(n_kv_heads, 1, head_dim)], dim=1)
    t_cat = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    paged = PagedKVCache(num_blocks=steps // 8 + 2, block_size=8, n_kv_heads=n_kv_heads, head_dim=head_dim)
    for _ in range(steps):
        paged.append(torch.randn(n_kv_heads, 1, head_dim), torch.randn(n_kv_heads, 1, head_dim))
    t_paged = (time.perf_counter() - t0) * 1000.0
    print(f"[KV Cache {steps} steps] torch.cat={t_cat:.2f} ms | PagedKVCache={t_paged:.2f} ms")


def bench_flash_tiled_accuracy() -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 4, 64, 32)
    k = torch.randn(2, 4, 64, 32)
    v = torch.randn(2, 4, 64, 32)
    t0 = time.perf_counter()
    y_tiled = flash_attention_tiled(q, k, v, block_q=16, block_kv=16, is_causal=True)
    t_tiled = (time.perf_counter() - t0) * 1000.0
    y_exact = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    err = (y_tiled - y_exact).abs().max().item()
    print(f"[FlashAttention Tiled 64x64] time={t_tiled:.2f} ms | max_err={err:.2e}")


def bench_pre_vs_post_ln() -> None:
    stats = compare_normalization_modes(d_model=64, n_layers=24)
    print("[24-Layer Residual Gradient Ratio (last/first)]")
    for mode, s in stats.items():
        print(f"  {mode:8s}: ratio={s['late_to_early_ratio']:.2f}x | L0={s['first_layer_grad']:.4f}")


if __name__ == "__main__":
    bench_kv_cache_vs_cat()
    bench_flash_tiled_accuracy()
    bench_pre_vs_post_ln()
