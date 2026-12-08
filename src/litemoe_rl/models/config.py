"""Model configuration for Fine-Grained MoE Causal Language Models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class MoEConfig:
    """Configuration for MoECausalLM supporting Fine-Grained Shared+Routed MoE and Aux-Loss-Free balancing."""

    vocab_size: int = 256
    hidden_size: int = 128
    intermediate_size: int = 256
    moe_intermediate_size: int = 96
    num_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    # MoE routing parameters
    num_routed_experts: int = 8
    num_shared_experts: int = 1
    top_k: int = 2
    first_k_dense_replace: int = 1
    scoring_func: Literal["sigmoid", "softmax"] = "sigmoid"
    routed_scaling_factor: float = 1.0
    dispatch_mode: Literal["auto", "grouped_mm", "loop"] = "auto"

    # Load-balancing & pre-training stability
    use_aux_loss_free: bool = True
    bias_update_speed: float = 1e-3
    seq_aux_loss_coef: float = 1e-3
    router_z_loss_coef: float = 1e-4
    use_sandwich_norm: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.top_k > self.num_routed_experts or self.top_k < 1:
            raise ValueError("top_k must satisfy 1 <= top_k <= num_routed_experts")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> MoEConfig:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)
