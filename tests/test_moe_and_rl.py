"""Comprehensive unit tests for LiteMoE-RL architecture, Aux-Loss-Free MoE, Router Replay (R3), and GRPO/DAPO."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from litemoe_rl.distributed.backend import AcceleratorBackend, set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.moe_layer import FineGrainedMoELayer
from litemoe_rl.models.transformer import MoECausalLM
from litemoe_rl.rl.grpo_dapo import (
    GRPODAPOConfig,
    GRPODAPOTrainer,
    compute_group_advantages,
    compute_grpo_dapo_loss,
)


def _tiny_config(**overrides) -> MoEConfig:
    defaults = dict(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_seq_len=64,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        first_k_dense_replace=1,
        use_aux_loss_free=True,
        bias_update_speed=0.05,
        use_sandwich_norm=True,
    )
    defaults.update(overrides)
    return MoEConfig(**defaults)


def test_accelerator_backend_cpu_fallback():
    backend = AcceleratorBackend.auto_detect(preferred="cpu")
    assert backend.device_type == "cpu"
    assert backend.dist_backend == "gloo"
    assert backend.peak_memory_mb() == 0.0
    with backend.autocast_context(enabled=False):
        t = torch.ones(2, 2, device=backend.device)
        assert t.shape == (2, 2)


def test_moe_config_validation_and_yaml_roundtrip(tmp_path: Path):
    with pytest.raises(ValueError, match="divisible"):
        MoEConfig(hidden_size=50, num_attention_heads=4)
    with pytest.raises(ValueError, match="top_k"):
        MoEConfig(num_routed_experts=4, top_k=5)

    cfg = _tiny_config()
    yaml_path = tmp_path / "cfg.yaml"
    cfg.to_yaml(yaml_path)
    loaded = MoEConfig.from_yaml(yaml_path)
    assert loaded == cfg


def test_moe_causal_lm_forward_backward_and_hybrid_layers():
    set_global_seed(7)
    cfg = _tiny_config()
    model = MoECausalLM(cfg)
    assert model.moe_layer_indices == [1, 2]
    assert model.lm_head.weight is model.embed_tokens.weight

    tokens = torch.randint(0, cfg.vocab_size, (4, 16))
    out = model(tokens, labels=tokens, update_router_bias=True)
    assert out.logits.shape == (4, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert set(out.routed_experts_by_layer.keys()) == {1, 2}

    out.loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g >= 0.0 for g in grad_norms)


def test_aux_loss_free_bias_update_reduces_imbalance():
    set_global_seed(11)
    cfg = _tiny_config(bias_update_speed=0.1)
    layer = FineGrainedMoELayer(cfg)
    layer.train()

    # Artificially skew router weights toward expert 0 on heterogeneous token representations
    with torch.no_grad():
        layer.router.weight.normal_(0.0, 0.3)
        layer.router.weight[0].add_(1.5)

    x = torch.randn(8, 16, cfg.hidden_size) + 1.0
    initial_out = layer(x, update_bias=True)
    initial_vio = initial_out.max_load_violation
    assert layer.expert_bias[0] < 0.0  # Overloaded expert receives negative routing bias

    for _ in range(30):
        final_out = layer(x, update_bias=True)
    assert final_out.max_load_violation < initial_vio


def test_router_replay_preserves_exact_rollout_expert_selection_after_weight_perturbation():
    set_global_seed(19)
    cfg = _tiny_config()
    model = MoECausalLM(cfg)
    model.eval()

    seq = torch.randint(0, cfg.vocab_size, (2, 12))
    _, original_routes = model.compute_per_token_logprobs(seq, temperature=0.8)

    # Perturb router weights significantly so un-replayed routing changes
    with torch.no_grad():
        for idx in model.moe_layer_indices:
            moe_ffn = model.layers[idx].ffn
            assert isinstance(moe_ffn, FineGrainedMoELayer)
            moe_ffn.router.weight.add_(torch.randn_like(moe_ffn.router.weight) * 1.5)

    _, drifted_routes = model.compute_per_token_logprobs(seq, temperature=0.8, router_replay=None)
    _, replayed_routes = model.compute_per_token_logprobs(seq, temperature=0.8, router_replay=original_routes)

    any_drifted = any(not torch.equal(original_routes[k], drifted_routes[k]) for k in original_routes)
    assert any_drifted
    for layer_idx in original_routes:
        assert torch.equal(replayed_routes[layer_idx], original_routes[layer_idx])


def test_fp32_temperature_logprobs_avoid_bf16_temperature_rounding_drift():
    set_global_seed(23)
    cfg = _tiny_config()
    model = MoECausalLM(cfg).to(torch.bfloat16)
    model.eval()

    seq = torch.randint(0, cfg.vocab_size, (2, 10))
    # Non-power-of-two temperature like 0.7 rounds differently in BF16 vs FP32
    lps, _ = model.compute_per_token_logprobs(seq, temperature=0.7)
    assert lps.dtype == torch.float32

    with torch.no_grad():
        raw_logits = model(seq).logits[:, :-1, :].float()
        expected = torch.log_softmax(raw_logits / 0.7, dim=-1).gather(-1, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lps, expected, atol=1e-6)


def test_dapo_dynamic_zero_variance_group_filtering_and_asymmetric_clipping():
    # Group 0 has zero variance [1, 1, 1, 1]; Group 1 has non-zero variance [0, 0, 1, 1]
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    adv, keep = compute_group_advantages(rewards, group_size=4, dynamic_filter_zero_var=True)
    assert keep[:4].sum().item() == 0.0
    assert keep[4:].sum().item() == 4.0
    assert torch.allclose(adv[4:].mean(), torch.tensor(0.0), atol=1e-5)

    # Verify asymmetric Clip-Higher bounds ratio at 1 + clip_eps_high (1.28) vs 1 - clip_eps_low (0.80)
    rollout_lp = torch.zeros(2, 3)
    actor_lp = torch.tensor(
        [[0.30, 0.30, 0.30], [-0.30, -0.30, -0.30]]
    )  # exp(0.3)=1.3499 > 1.28; exp(-0.3)=0.7408 < 0.80
    ref_lp = torch.zeros(2, 3)
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.ones(2, 3)

    loss, stats = compute_grpo_dapo_loss(
        actor_log_probs=actor_lp,
        rollout_log_probs=rollout_lp,
        ref_log_probs=ref_lp,
        advantages=advantages,
        action_mask=mask,
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        kl_beta=0.05,
    )
    assert torch.isfinite(loss)
    assert stats["kl_div"] >= 0.0
    assert stats["clip_fraction"] == pytest.approx(1.0)


def test_end_to_end_grpo_dapo_trainer_step_updates_policy():
    set_global_seed(31)
    cfg = _tiny_config()
    model = MoECausalLM(cfg)
    rl_cfg = GRPODAPOConfig(group_size=4, max_new_tokens=4, ppo_epochs=2, enable_router_replay=True)

    def reward_target_token(prompts: torch.Tensor, completions: torch.Tensor) -> torch.Tensor:
        return (completions == 5).float().sum(dim=-1) + 0.1 * torch.arange(prompts.shape[0], dtype=torch.float32)

    trainer = GRPODAPOTrainer(model, rl_cfg, reward_fn=reward_target_token)
    before = model.embed_tokens.weight.detach().clone()
    prompts = torch.randint(1, 20, (3, 5))
    metrics = trainer.step(prompts)

    assert not torch.equal(model.embed_tokens.weight.detach(), before)
    assert metrics.kept_group_ratio == 1.0
    assert metrics.kl_div >= 0.0
