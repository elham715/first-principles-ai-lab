"""Speculative Decoding with Exact Rejection Sampling (Leviathan et al., 2022).

Draft model proposes gamma tokens autoregressively; target model verifies all gamma + 1
positions in a single parallel forward pass and accepts token x_i with probability
min(1, p_target(x_i) / q_draft(x_i)), resampling from norm(max(0, p - q)) on rejection.
Guarantees the exact target distribution with zero quality degradation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def speculative_decode(
    target_model: nn.Module,
    draft_model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 24,
    gamma: int = 4,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run exact speculative decoding for batch size B = 1."""
    if prompt_ids.shape[0] != 1:
        raise ValueError("speculative_decode expects batch size 1.")

    seq = prompt_ids.clone()
    target_len = prompt_ids.shape[1] + max_new_tokens
    total_drafted = 0
    total_accepted = 0
    target_calls = 0

    while seq.shape[1] < target_len:
        k_steps = min(gamma, target_len - seq.shape[1])

        # 1. Draft model proposes k_steps tokens autoregressively
        draft_seq = seq.clone()
        draft_probs_list: list[torch.Tensor] = []
        draft_tokens: list[int] = []
        for _ in range(k_steps):
            d_logits, _ = draft_model(draft_seq)
            q_dist = F.softmax(d_logits[:, -1, :] / temperature, dim=-1)  # (1, V)
            tok = _sample_from_probs(q_dist)  # (1, 1)
            draft_probs_list.append(q_dist)
            draft_tokens.append(int(tok.item()))
            draft_seq = torch.cat([draft_seq, tok], dim=1)
        total_drafted += k_steps

        # 2. Target model evaluates all k_steps + 1 positions in ONE parallel forward pass
        t_logits, _ = target_model(draft_seq)
        target_calls += 1
        base_idx = seq.shape[1] - 1

        # 3. Exact rejection sampling verification
        all_accepted = True
        for i in range(k_steps):
            p_dist = F.softmax(t_logits[:, base_idx + i, :] / temperature, dim=-1)
            q_dist = draft_probs_list[i]
            tok_id = draft_tokens[i]

            p_x = p_dist[0, tok_id].item()
            q_x = max(q_dist[0, tok_id].item(), 1e-12)
            accept_prob = min(1.0, p_x / q_x)

            if torch.rand(1).item() < accept_prob:
                seq = torch.cat([seq, torch.tensor([[tok_id]], device=seq.device)], dim=1)
                total_accepted += 1
            else:
                # Resample from normalized residual distribution max(0, p - q)
                residual = torch.clamp(p_dist - q_dist, min=0.0)
                res_sum = residual.sum(dim=-1, keepdim=True)
                if res_sum.item() > 1e-12:
                    residual = residual / res_sum
                else:
                    residual = p_dist
                corrected = _sample_from_probs(residual)
                seq = torch.cat([seq, corrected], dim=1)
                all_accepted = False
                break

        # 4. Bonus token from target model if all gamma draft tokens were accepted
        if all_accepted and seq.shape[1] < target_len:
            p_bonus = F.softmax(t_logits[:, base_idx + k_steps, :] / temperature, dim=-1)
            bonus_tok = _sample_from_probs(p_bonus)
            seq = torch.cat([seq, bonus_tok], dim=1)

    stats = {
        "total_drafted": float(total_drafted),
        "total_accepted": float(total_accepted),
        "acceptance_rate": total_accepted / max(total_drafted, 1),
        "target_forward_calls": float(target_calls),
        "generated_tokens": float(seq.shape[1] - prompt_ids.shape[1]),
    }
    return seq, stats


if __name__ == "__main__":
    import pathlib
    import sys

    ROOT = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "02_transformer_core"))
    from modern_transformer_decoder import DecoderConfig, ModernTransformerDecoder

    torch.manual_seed(0)
    target = ModernTransformerDecoder(DecoderConfig(vocab_size=64, d_model=64, n_layers=3, n_heads=4, n_kv_heads=2))
    # Identical draft == target guarantees 100% acceptance rate
    prompt = torch.randint(0, 64, (1, 4))
    out, stats = speculative_decode(target, target, prompt, max_new_tokens=16, gamma=4)
    print(f"Identical-draft acceptance={stats['acceptance_rate']:.1%} | target_calls={int(stats['target_forward_calls'])}")
