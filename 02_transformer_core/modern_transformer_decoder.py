"""Modern Causal Transformer Decoder (GPT-2 / LLaMA-3 Unified Architecture).

Combines:
- Pre-LN RMSNorm (Zhang & Sennrich, 2019)
- Grouped-Query Attention with RoPE (Vaswani 2017, Su 2021, Ainslie 2023)
- SwiGLU Feed-Forward Network (Shazeer, 2020)
- Weight-tied LM head (Radford et al., 2019) and incremental KV-cache decoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from rmsnorm import RMSNorm
from scaled_dot_product_attention import GroupedQueryAttention
from swiglu_ffn import SwiGLUFFN


@dataclass
class DecoderConfig:
    vocab_size: int = 512
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    max_seq_len: int = 256
    dropout: float = 0.0
    tie_weights: bool = True


class TransformerBlock(nn.Module):
    """Pre-Norm residual Transformer block: x = x + Attn(RMSNorm(x)); x = x + FFN(RMSNorm(x))."""

    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            max_seq_len=cfg.max_seq_len,
            dropout=cfg.dropout,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(d_model=cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(self.norm1(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class ModernTransformerDecoder(nn.Module):
    """Full autoregressive causal Transformer language model."""

    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass: input_ids (B, T) -> (logits (B, T, V), updated kv_caches)."""
        x = self.tok_emb(input_ids)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = None if kv_caches is None else kv_caches[idx]
            x, updated = block(x, kv_cache=layer_cache, start_pos=start_pos)
            new_caches.append(updated)
        logits = self.lm_head(self.final_norm(x))
        return logits, new_caches

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
        """Greedy autoregressive generation using incremental KV cache."""
        logits, caches = self.forward(prompt_ids, kv_caches=None, start_pos=0)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [prompt_ids, next_tok]
        cur_pos = prompt_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            logits, caches = self.forward(next_tok, kv_caches=caches, start_pos=cur_pos)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
            cur_pos += 1
        return torch.cat(generated, dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ModernTransformerDecoder(DecoderConfig())
    ids = torch.randint(0, 512, (2, 12))
    logits, _ = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 512), ids[:, 1:].reshape(-1))
    loss.backward()
    out_ids = model.generate(ids[:, :4], max_new_tokens=6)
    print(f"Logits={tuple(logits.shape)} | Loss={loss.item():.4f} | Generated={tuple(out_ids.shape)}")
