"""LiteMoE-RL: Fine-Grained MoE Pre-training & Verifiable RL Post-Training."""

from litemoe_rl.distributed.backend import AcceleratorBackend, set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.grouped_gemm import GroupedLinearFn, fused_grouped_swiglu_moe
from litemoe_rl.models.moe_layer import FineGrainedMoELayer
from litemoe_rl.models.transformer import MoECausalLM
from litemoe_rl.rl.grpo_dapo import GRPODAPOConfig, GRPODAPOTrainer, compute_grpo_dapo_loss
from litemoe_rl.rl.hf_moe_adapter import (
    HFRouterReplayController,
    compute_topk_flip_rate,
    patch_hf_moe_grouped_gemm,
)

__version__ = "0.2.0"

__all__ = [
    "AcceleratorBackend",
    "FineGrainedMoELayer",
    "GRPODAPOConfig",
    "GRPODAPOTrainer",
    "GroupedLinearFn",
    "HFRouterReplayController",
    "MoECausalLM",
    "MoEConfig",
    "compute_grpo_dapo_loss",
    "compute_topk_flip_rate",
    "fused_grouped_swiglu_moe",
    "patch_hf_moe_grouped_gemm",
    "set_global_seed",
]
