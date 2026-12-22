"""Configuration parsing and checkpoint/training utilities."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "DataConfig",
    "TrainingConfig",
    "PEFTLoraConfig",
    "ModelConfig",
    "parse_args_with_yaml",
    "load_model_from_checkpoint",
    "find_target_linear_names",
    "get_peft_state_non_lora_maybe_zero_3",
]

if TYPE_CHECKING:
    from PixRM.utils.parser import (
        DataConfig,
        ModelConfig,
        PEFTLoraConfig,
        TrainingConfig,
        parse_args_with_yaml,
    )
    from PixRM.utils.training_utils import (
        find_target_linear_names,
        get_peft_state_non_lora_maybe_zero_3,
        load_model_from_checkpoint,
    )


def __getattr__(name: str) -> Any:
    if name in {
        "DataConfig",
        "TrainingConfig",
        "PEFTLoraConfig",
        "ModelConfig",
        "parse_args_with_yaml",
    }:
        value = getattr(import_module("PixRM.utils.parser"), name)
        globals()[name] = value
        return value
    if name in {
        "load_model_from_checkpoint",
        "find_target_linear_names",
        "get_peft_state_non_lora_maybe_zero_3",
    }:
        value = getattr(import_module("PixRM.utils.training_utils"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
