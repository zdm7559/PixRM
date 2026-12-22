"""PixRM: a multimodal reward model for instruction-based image editing.

The top-level package intentionally exposes :class:`PixRMInferencer` lazily.
Importing :mod:`PixRM` alone therefore does not import torch, transformers or
PEFT; callers that only need lightweight metadata do not pay for the model
stack.  ``from PixRM import PixRMInferencer`` continues to work.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = ["PixRMInferencer"]

if TYPE_CHECKING:
    from PixRM.inference_vl_edit import PixRMInferencer


def __getattr__(name: str) -> Any:
    if name == "PixRMInferencer":
        value = import_module("PixRM.inference_vl_edit").PixRMInferencer
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
