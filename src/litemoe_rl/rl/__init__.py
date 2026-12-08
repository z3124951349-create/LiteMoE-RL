"""Reinforcement learning post-training algorithms (GRPO / DAPO / Router Replay)."""

from litemoe_rl.rl.grpo_dapo import (
    GRPODAPOConfig,
    GRPODAPOTrainer,
    RLStepMetrics,
    compute_group_advantages,
    compute_grpo_dapo_loss,
)
from litemoe_rl.rl.hf_moe_adapter import (
    HFRouterReplayController,
    compute_topk_flip_rate,
    patch_hf_moe_grouped_gemm,
)

__all__ = [
    "GRPODAPOConfig",
    "GRPODAPOTrainer",
    "HFRouterReplayController",
    "RLStepMetrics",
    "compute_group_advantages",
    "compute_grpo_dapo_loss",
    "compute_topk_flip_rate",
    "patch_hf_moe_grouped_gemm",
]
