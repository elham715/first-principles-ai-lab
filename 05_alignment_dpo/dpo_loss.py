"""Direct Preference Optimization — DPO Loss (Rafailov et al., 2023).

Closed-form Bradley-Terry preference loss eliminating the explicit reward model
and cancelling the partition function Z(x) analytically:

    L_DPO = -E[ log sigmoid( beta * ((log pi(y_w|x) - log pi_ref(y_w|x))
                                   - (log pi(y_l|x) - log pi_ref(y_l|x))) ) ]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute summed token log-probabilities over non-masked response tokens.

    Args:
        logits: (B, T, V) unnormalized next-token logits.
        labels: (B, T) token IDs with prompt/pad positions set to ignore_index (-100).
    Returns:
        logps: (B,) summed log-probability per sequence.
    """
    # Autoregressive causal shift: predict token t+1 from logits at position t
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    mask = shift_labels != ignore_index
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * mask.to(token_log_probs.dtype)).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute closed-form DPO loss and diagnostic implicit reward metrics."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards

    # -log sigmoid(margins) == softplus(-margins) for numerical stability
    loss = -F.logsigmoid(margins).mean()
    metrics = {
        "loss": float(loss.item()),
        "reward_margin": float(margins.mean().item()),
        "preference_accuracy": float((margins > 0).float().mean().item()),
        "chosen_reward": float(chosen_rewards.mean().item()),
        "rejected_reward": float(rejected_rewards.mean().item()),
    }
    return loss, metrics


if __name__ == "__main__":
    torch.manual_seed(0)
    b, t, v = 4, 12, 32
    pol_w = torch.randn(b, t, v, requires_grad=True)
    pol_l = torch.randn(b, t, v, requires_grad=True)
    ref_w = pol_w.detach().clone()
    ref_l = pol_l.detach().clone()
    lbl_w = torch.randint(0, v, (b, t))
    lbl_l = torch.randint(0, v, (b, t))
    lbl_w[:, :4] = -100  # Mask prompt tokens
    lbl_l[:, :4] = -100

    loss, stats = dpo_loss(
        sequence_log_probs(pol_w, lbl_w),
        sequence_log_probs(pol_l, lbl_l),
        sequence_log_probs(ref_w, lbl_w),
        sequence_log_probs(ref_l, lbl_l),
        beta=0.1,
    )
    loss.backward()
    # When policy == reference, margin == 0 -> loss == log(2) ~= 0.6931
    print(f"Step-0 DPO loss={stats['loss']:.6f} (exact ln(2)={torch.log(torch.tensor(2.0)).item():.6f})")
