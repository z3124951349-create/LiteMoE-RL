"""LiteMoE-RL: Fine-Grained MoE Pre-training & Verifiable RL Post-Training."""

from litemoe_rl.distributed.backend import AcceleratorBackend, set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.moe_layer import FineGrainedMoELayer
from litemoe_rl.models.transformer import MoECausalLM
from litemoe_rl.rl.grpo_dapo import GRPODAPOConfig, GRPODAPOTrainer, compute_grpo_dapo_loss

__version__ = "0.1.0"

__all__ = [
    "AcceleratorBackend",
    "FineGrainedMoELayer",
    "GRPODAPOConfig",
    "GRPODAPOTrainer",
    "MoECausalLM",
    "MoEConfig",
    "compute_grpo_dapo_loss",
    "set_global_seed",
]
