"""Preference-pair datasets, pointwise collator, and judge prompts."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = ["PairwiseEditOriginalDataset", "QWen3_VLDataCollator"]

if TYPE_CHECKING:
    from PixRM.dataset.data_collator_qwen3_edit import QWen3_VLDataCollator
    from PixRM.dataset.pairwise_edit_dataset import PairwiseEditOriginalDataset


def __getattr__(name: str) -> Any:
    if name == "PairwiseEditOriginalDataset":
        value = import_module("PixRM.dataset.pairwise_edit_dataset").PairwiseEditOriginalDataset
        globals()[name] = value
        return value
    if name == "QWen3_VLDataCollator":
        value = import_module("PixRM.dataset.data_collator_qwen3_edit").QWen3_VLDataCollator
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
