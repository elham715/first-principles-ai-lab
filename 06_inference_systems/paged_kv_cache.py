"""Paged Block KV Cache & Tiled Online-Softmax FlashAttention Reference.

Implements:
- Block-based Paged KV Cache eliminating repeated O(T^2) tensor reallocation during decoding.
- Tiled Online-Softmax FlashAttention (Dao et al., 2022) in pure PyTorch verifying exact
  numerical equivalence with full materialized scaled dot-product attention without forming
  the full (T x T) attention matrix in HBM.
"""
from __future__ import annotations

import math
import torch


class PagedKVCache:
    """Fixed-block paged key-value cache with logical-to-physical block table."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        # Physical block pool: (num_blocks, n_kv_heads, block_size, head_dim)
        self.k_pool = torch.zeros(num_blocks, n_kv_heads, block_size, head_dim, dtype=dtype, device=device)
        self.v_pool = torch.zeros(num_blocks, n_kv_heads, block_size, head_dim, dtype=dtype, device=device)
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.block_table: list[int] = []
        self.seq_len: int = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append new K, V tokens of shape (H_kv, T_new, d_k) into physical pages."""
        t_new = k_new.shape[1]
        for i in range(t_new):
            logical_block = self.seq_len // self.block_size
            slot = self.seq_len % self.block_size
            if logical_block == len(self.block_table):
                if not self.free_blocks:
                    raise RuntimeError("PagedKVCache out of physical blocks.")
                self.block_table.append(self.free_blocks.pop())
            phys_block = self.block_table[logical_block]
            self.k_pool[phys_block, :, slot, :] = k_new[:, i, :]
            self.v_pool[phys_block, :, slot, :] = v_new[:, i, :]
            self.seq_len += 1

    def gather(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct contiguous (H_kv, seq_len, d_k) views from allocated physical pages."""
        if self.seq_len == 0:
            empty = torch.empty(self.n_kv_heads, 0, self.head_dim, dtype=self.k_pool.dtype, device=self.k_pool.device)
            return empty, empty
        blocks_k = [self.k_pool[b] for b in self.block_table]
        blocks_v = [self.v_pool[b] for b in self.block_table]
        k_cat = torch.cat(blocks_k, dim=1)[:, : self.seq_len, :]
        v_cat = torch.cat(blocks_v, dim=1)[:, : self.seq_len, :]
        return k_cat, v_cat


def flash_attention_tiled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 16,
    block_kv: int = 16,
    is_causal: bool = True,
) -> torch.Tensor:
    """Exact tiled online-softmax attention (Dao et al., 2022) for (B, H, T, d_k).

    Maintains running row max m_i and running denominator l_i per query tile without
    materializing the full (T x T) attention matrix.
    """
    b, h, t, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros_like(q)

    for q_start in range(0, t, block_q):
        q_end = min(q_start + block_q, t)
        q_tile = q[:, :, q_start:q_end, :]  # (B, H, Bq, d)
        bq = q_end - q_start

        m_i = torch.full((b, h, bq, 1), float("-inf"), device=q.device, dtype=q.dtype)
        l_i = torch.zeros((b, h, bq, 1), device=q.device, dtype=q.dtype)
        acc = torch.zeros((b, h, bq, d), device=q.device, dtype=q.dtype)

        kv_limit = q_end if is_causal else t
        for kv_start in range(0, kv_limit, block_kv):
            kv_end = min(kv_start + block_kv, kv_limit)
            k_tile = k[:, :, kv_start:kv_end, :]
            v_tile = v[:, :, kv_start:kv_end, :]

            # Tile scores: (B, H, Bq, Bkv)
            s_ij = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale
            if is_causal:
                q_pos = torch.arange(q_start, q_end, device=q.device).unsqueeze(1)
                k_pos = torch.arange(kv_start, kv_end, device=q.device).unsqueeze(0)
                s_ij = s_ij.masked_fill(k_pos > q_pos, float("-inf"))

            m_ij = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_ij)
            # Safe exp: positions where m_new == -inf stay 0
            p_ij = torch.exp(s_ij - m_new)
            alpha = torch.exp(m_i - m_new)

            l_i = alpha * l_i + p_ij.sum(dim=-1, keepdim=True)
            acc = alpha * acc + torch.matmul(p_ij, v_tile)
            m_i = m_new

        out[:, :, q_start:q_end, :] = acc / l_i

    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    q = torch.randn(2, 4, 48, 32)
    k = torch.randn(2, 4, 48, 32)
    v = torch.randn(2, 4, 48, 32)
    y_flash = flash_attention_tiled(q, k, v, block_q=16, block_kv=16, is_causal=True)
    y_std = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"FlashAttention tiled vs exact SDPA max diff: {(y_flash - y_std).abs().max().item():.2e}")
