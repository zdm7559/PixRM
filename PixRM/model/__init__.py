"""Reward-model architecture and preference-training components.

Exports are lazy so importing :mod:`PixRM.model` does not eagerly import
PyTorch/Transformers.  Accessing an exported class loads its defining module.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "Qwen3_VLRewardModelBT_MultiHead",
    "VLMRewardTrainer",
    "PartialEmbeddingUpdateCallback",
    "compute_multi_attr_accuracy",
]

if TYPE_CHECKING:
    from PixRM.model.qwen3_vl_model import Qwen3_VLRewardModelBT_MultiHead
    from PixRM.model.reward_trainer import (
        PartialEmbeddingUpdateCallback,
        VLMRewardTrainer,
        compute_multi_attr_accuracy,
    )


def __getattr__(name: str) -> Any:
    if name == "Qwen3_VLRewardModelBT_MultiHead":
        value = import_module("PixRM.model.qwen3_vl_model").Qwen3_VLRewardModelBT_MultiHead
        globals()[name] = value
        return value
    if name in {
        "VLMRewardTrainer",
        "PartialEmbeddingUpdateCallback",
        "compute_multi_attr_accuracy",
    }:
        value = getattr(import_module("PixRM.model.reward_trainer"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
