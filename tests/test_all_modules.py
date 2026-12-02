"""Comprehensive mathematical invariant & gradient-check test suite for modules 02–06."""
from __future__ import annotations

import pathlib
import sys
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
for sub in (
    "02_transformer_core",
    "03_residual_stream",
    "04_peft_lora",
    "05_alignment_dpo",
    "06_inference_systems",
):
    sys.path.insert(0, str(ROOT / sub))

from rmsnorm import RMSNorm
from rotary_position_embedding import RotaryPositionEmbedding
from swiglu_ffn import SwiGLUFFN
from scaled_dot_product_attention import GroupedQueryAttention
from modern_transformer_decoder import DecoderConfig, ModernTransformerDecoder
from pre_vs_post_ln_analysis import compare_normalization_modes
from ensemble_path_analysis import run_lesion_experiment
from lora_linear import LoRALinear, MixLoRALinear
from zero_init_adapter import ZeroInitGatedAdapter
from dpo_loss import dpo_loss, sequence_log_probs
from toy_dpo_training import run_toy_dpo
from paged_kv_cache import PagedKVCache, flash_attention_tiled
from speculative_decoder import speculative_decode


# --- 02. Transformer Core ---

def test_rmsnorm_scale_invariance_and_gradcheck():
    torch.manual_seed(0)
    norm = RMSNorm(d_model=16, eps=1e-8).double()
    x = torch.randn(2, 4, 16, dtype=torch.float64, requires_grad=True)
    y1 = norm(x)
    y2 = norm(5.25 * x)
    assert torch.allclose(y1, y2, atol=1e-6)
    assert torch.autograd.gradcheck(norm, (x,), eps=1e-6, atol=1e-4)


def test_rope_relative_position_invariance():
    torch.manual_seed(1)
    rope = RotaryPositionEmbedding(head_dim=32, max_seq_len=128)
    q = torch.randn(1, 2, 1, 32)
    k = torch.randn(1, 2, 1, 32)
    dot1 = (rope(q, start_pos=7) * rope(k, start_pos=3)).sum(dim=-1)
    dot2 = (rope(q, start_pos=47) * rope(k, start_pos=43)).sum(dim=-1)
    assert torch.allclose(dot1, dot2, atol=1e-5)


def test_swiglu_shape_and_gradflow():
    torch.manual_seed(2)
    ffn = SwiGLUFFN(d_model=32, multiple_of=16)
    x = torch.randn(2, 6, 32, requires_grad=True)
    y = ffn(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_gqa_causal_invariance_and_kv_cache_equivalence():
    torch.manual_seed(3)
    attn = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 10, 64)
    # Full forward pass
    y_full, _ = attn(x, is_causal=True)
    # Incremental KV-cache pass (prefix 6 tokens, then 4 tokens one-by-one)
    y_pre, cache = attn(x[:, :6, :], kv_cache=None, start_pos=0, is_causal=True)
    outs = [y_pre]
    for pos in range(6, 10):
        y_step, cache = attn(x[:, pos : pos + 1, :], kv_cache=cache, start_pos=pos, is_causal=True)
        outs.append(y_step)
    y_inc = torch.cat(outs, dim=1)
    assert torch.allclose(y_full, y_inc, atol=1e-5)


def test_modern_decoder_weight_tying_and_generation():
    torch.manual_seed(4)
    cfg = DecoderConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, tie_weights=True)
    model = ModernTransformerDecoder(cfg)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    prompt = torch.randint(0, 64, (2, 5))
    gen = model.generate(prompt, max_new_tokens=7)
    assert gen.shape == (2, 12)


# --- 03. Residual Stream ---

def test_pre_ln_vs_post_ln_and_deepnet_gradient_stability():
    summary = compare_normalization_modes(d_model=64, n_layers=24, seed=42)
    # Pre-LN and DeepNet avoid severe late-to-early gradient explosion compared to raw Post-LN
    assert summary["pre_ln"]["first_layer_grad"] > 0
    assert summary["deepnet"]["first_layer_grad"] > 0
    assert summary["post_ln"]["late_to_early_ratio"] > summary["pre_ln"]["late_to_early_ratio"]


def test_veit_ensemble_lesion_graceful_degradation():
    res = run_lesion_experiment(d_model=32, n_layers=10, seed=0)
    # Residual network degrades gracefully (< 0.5), whereas plain network collapses (1.0)
    assert res["residual_drop_rel_error"] < 0.35
    assert res["plain_drop_rel_error"] > 0.99


# --- 04. PEFT LoRA & Zero-Init Adapter ---

def test_lora_step0_identity_frozen_base_and_lossless_merge():
    torch.manual_seed(5)
    base = nn.Linear(32, 48, bias=False)
    x = torch.randn(2, 5, 32)
    y_base = base(x)
    lora = LoRALinear(base, rank=4, alpha=8.0)

    assert not lora.base_layer.weight.requires_grad
    assert torch.allclose(lora(x), y_base, atol=1e-7)

    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    y_unmerged = lora(x)
    lora.merge()
    y_merged = lora(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-6)
    lora.unmerge()
    assert torch.allclose(lora(x), y_unmerged, atol=1e-6)


def test_mixlora_step0_identity_and_routing_grad():
    torch.manual_seed(6)
    base = nn.Linear(32, 32, bias=False)
    x = torch.randn(2, 6, 32)
    y_base = base(x)
    mix = MixLoRALinear(base, num_experts=3, rank=4, alpha=8.0)
    assert torch.allclose(mix(x), y_base, atol=1e-7)
    with torch.no_grad():
        mix.lora_B.normal_(std=0.05)
    mix(x).sum().backward()
    assert mix.router.weight.grad is not None and mix.router.weight.grad.abs().sum() > 0


def test_zero_init_adapter_step0_identity():
    torch.manual_seed(7)
    adapter = ZeroInitGatedAdapter(d_model=64, n_heads=4, adapter_len=6)
    x = torch.randn(2, 8, 64)
    assert torch.allclose(adapter(x), torch.zeros_like(x), atol=1e-7)


# --- 05. Alignment DPO ---

def test_dpo_loss_equals_ln2_at_initialization_and_masks_prompt():
    torch.manual_seed(8)
    logits = torch.randn(3, 10, 20, requires_grad=True)
    ref = logits.detach().clone()
    labels = torch.randint(0, 20, (3, 10))
    labels[:, :4] = -100
    lp = sequence_log_probs(logits, labels)
    ref_lp = sequence_log_probs(ref, labels)
    loss, stats = dpo_loss(lp, lp, ref_lp, ref_lp, beta=0.1)
    assert abs(stats["loss"] - float(torch.log(torch.tensor(2.0)))) < 1e-6
    loss.backward()
    # Prompt positions 0..2 should receive zero gradient because positions 1..3 are masked (-100)
    assert logits.grad[:, :3, :].abs().max().item() == 0.0


def test_toy_dpo_training_achieves_perfect_preference_accuracy():
    hist = run_toy_dpo(steps=25, beta=0.2, seed=42)
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert hist[-1]["reward_margin"] > 0.5
    assert hist[-1]["preference_accuracy"] == 1.0


# --- 06. Inference Systems ---

def test_paged_kv_cache_exact_reconstruction():
    torch.manual_seed(9)
    cache = PagedKVCache(num_blocks=8, block_size=4, n_kv_heads=2, head_dim=16)
    k_all = torch.randn(2, 13, 16)
    v_all = torch.randn(2, 13, 16)
    cache.append(k_all[:, :5, :], v_all[:, :5, :])
    cache.append(k_all[:, 5:10, :], v_all[:, 5:10, :])
    cache.append(k_all[:, 10:, :], v_all[:, 10:, :])
    k_got, v_got = cache.gather()
    assert torch.allclose(k_got, k_all, atol=1e-7)
    assert torch.allclose(v_got, v_all, atol=1e-7)
    assert len(cache.block_table) == 4  # ceil(13 / 4) = 4 pages


def test_flash_attention_tiled_matches_exact_sdpa():
    torch.manual_seed(10)
    q = torch.randn(2, 4, 37, 24)
    k = torch.randn(2, 4, 37, 24)
    v = torch.randn(2, 4, 37, 24)
    y_tiled = flash_attention_tiled(q, k, v, block_q=8, block_kv=12, is_causal=True)
    y_exact = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(y_tiled, y_exact, atol=1e-5)


def test_speculative_decoding_identical_draft_100pct_acceptance():
    torch.manual_seed(11)
    model = ModernTransformerDecoder(DecoderConfig(vocab_size=32, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2))
    model.eval()
    prompt = torch.randint(0, 32, (1, 4))
    out, stats = speculative_decode(model, model, prompt, max_new_tokens=15, gamma=4)
    assert out.shape == (1, 19)
    assert stats["acceptance_rate"] == 1.0
    assert stats["target_forward_calls"] < 15
