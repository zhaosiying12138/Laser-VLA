"""Unified pure-PyTorch model registry for all 4+1 VLA models."""

from __future__ import annotations

from typing import Any

from .common import ModelAdapterBundle
from .gr00t_n17 import build_gr00t_n17_adapter
from .pi05 import build_pi05_adapter
from .synthetic_fifth import build_synthetic_fifth_adapter
from .wall_oss_05 import build_wall_oss_05_adapter
from .wall_oss_10_nano import build_wall_oss_10_nano_adapter

MODEL_IDS: tuple[str, ...] = (
    "wall-oss-0.5",
    "wall-oss-1.0-nano",
    "gr00t",
    "pi-0.5",
)

ALL_MODEL_IDS: tuple[str, ...] = (*MODEL_IDS, "synthetic-fifth")


def build_model_adapter(
    model_id: str,
    compact: bool = False,
    batch_size: int = 1,
    **kwargs: Any,
) -> ModelAdapterBundle:
    if model_id == "wall-oss-0.5":
        return build_wall_oss_05_adapter(compact=compact, batch_size=batch_size, **kwargs)
    if model_id == "wall-oss-1.0-nano":
        return build_wall_oss_10_nano_adapter(compact=compact, batch_size=batch_size, **kwargs)
    if model_id == "gr00t":
        return build_gr00t_n17_adapter(compact=compact, batch_size=batch_size, **kwargs)
    if model_id == "pi-0.5":
        return build_pi05_adapter(compact=compact, batch_size=batch_size, **kwargs)
    if model_id == "synthetic-fifth":
        return build_synthetic_fifth_adapter(compact=compact, batch_size=batch_size, **kwargs)
    raise KeyError(f"Unknown model_id {model_id!r}; expected one of {ALL_MODEL_IDS}")


__all__ = [
    "MODEL_IDS",
    "ALL_MODEL_IDS",
    "build_model_adapter",
]
