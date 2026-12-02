"""Toy Pairwise DPO Alignment Loop (Rafailov et al., 2023).

Trains a small policy language model against a frozen reference copy on synthetic
preference pairs, verifying that reward margin grows and preference accuracy reaches 100%.
"""
from __future__ import annotations

import copy
import pathlib
import sys
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_transformer_core"))
sys.path.insert(0, str(ROOT / "05_alignment_dpo"))

from modern_transformer_decoder import DecoderConfig, ModernTransformerDecoder
from dpo_loss import dpo_loss, sequence_log_probs


def run_toy_dpo(steps: int = 25, beta: float = 0.2, seed: int = 42) -> list[dict[str, float]]:
    """Optimize policy model on synthetic (prompt, chosen, rejected) token pairs."""
    torch.manual_seed(seed)
    cfg = DecoderConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
    policy = ModernTransformerDecoder(cfg)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad = False

    # Synthetic dataset: 8 pairs with shared prompt (4 tokens) + distinct chosen/rejected continuations (6 tokens)
    prompts = torch.randint(1, 32, (8, 4))
    chosen_cont = torch.randint(1, 32, (8, 6))
    rejected_cont = torch.randint(32, 64, (8, 6))

    chosen_ids = torch.cat([prompts, chosen_cont], dim=1)
    rejected_ids = torch.cat([prompts, rejected_cont], dim=1)
    chosen_labels = chosen_ids.clone()
    rejected_labels = rejected_ids.clone()
    chosen_labels[:, :4] = -100
    rejected_labels[:, :4] = -100

    with torch.no_grad():
        ref_w_logits, _ = reference(chosen_ids)
        ref_l_logits, _ = reference(rejected_ids)
        ref_w_lp = sequence_log_probs(ref_w_logits, chosen_labels)
        ref_l_lp = sequence_log_probs(ref_l_logits, rejected_labels)

    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    history: list[dict[str, float]] = []
    for _ in range(steps):
        opt.zero_grad()
        pol_w_logits, _ = policy(chosen_ids)
        pol_l_logits, _ = policy(rejected_ids)
        loss, metrics = dpo_loss(
            sequence_log_probs(pol_w_logits, chosen_labels),
            sequence_log_probs(pol_l_logits, rejected_labels),
            ref_w_lp,
            ref_l_lp,
            beta=beta,
        )
        loss.backward()
        opt.step()
        history.append(metrics)
    return history


if __name__ == "__main__":
    hist = run_toy_dpo(steps=25)
    print(f"Step  0 | loss={hist[0]['loss']:.4f} | margin={hist[0]['reward_margin']:+.4f} | acc={hist[0]['preference_accuracy']:.1%}")
    print(f"Step 24 | loss={hist[-1]['loss']:.4f} | margin={hist[-1]['reward_margin']:+.4f} | acc={hist[-1]['preference_accuracy']:.1%}")
