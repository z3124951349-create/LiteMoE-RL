"""Hardware abstraction layer for Huawei Ascend NPU (torch_npu / HCCL), CUDA (NCCL), and CPU (Gloo)."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import random
from dataclasses import dataclass

import numpy as np
import torch


def _is_torch_npu_available() -> bool:
    if importlib.util.find_spec("torch_npu") is None:
        return False
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, PyTorch CPU, CUDA, and Ascend NPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _is_torch_npu_available():
        torch.npu.manual_seed_all(seed)


@dataclass(frozen=True)
class AcceleratorBackend:
    """Unified runtime backend abstracting Ascend NPU, NVIDIA CUDA, and CPU execution."""

    device_type: str  # "npu" | "cuda" | "cpu"
    device: torch.device
    dist_backend: str  # "hccl" | "nccl" | "gloo"
    supports_bf16: bool

    @classmethod
    def auto_detect(cls, preferred: str | None = None) -> AcceleratorBackend:
        """Detect available accelerator with priority: explicit preference -> Ascend NPU -> CUDA -> CPU."""
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        if preferred == "cpu":
            return cls("cpu", torch.device("cpu"), "gloo", supports_bf16=True)

        if preferred in (None, "npu") and _is_torch_npu_available():
            torch.npu.set_device(local_rank)
            return cls("npu", torch.device(f"npu:{local_rank}"), "hccl", supports_bf16=True)

        if preferred in (None, "cuda") and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            return cls("cuda", torch.device(f"cuda:{local_rank}"), "nccl", supports_bf16=bf16_ok)

        return cls("cpu", torch.device("cpu"), "gloo", supports_bf16=True)

    def synchronize(self) -> None:
        if self.device_type == "npu":
            torch.npu.synchronize()
        elif self.device_type == "cuda":
            torch.cuda.synchronize()

    def autocast_context(self, enabled: bool = True, dtype: torch.dtype = torch.bfloat16):
        if not enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=dtype)

    def peak_memory_mb(self) -> float:
        if self.device_type == "npu":
            return torch.npu.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        if self.device_type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        return 0.0
