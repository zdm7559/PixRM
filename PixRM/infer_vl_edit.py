"""Minimal runnable inference CLI for Qwen3-VL-4B Pure-LoRA PixRM.

The implementation lives in :mod:`PixRM.inference_vl_edit`; this file is only
the argument parser and printing shell.  Example::

    python -m PixRM.infer_vl_edit \
        --checkpoint runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
        --src source.png --edited edited.png --prompt "make the sky a starry night"
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from PixRM.inference_vl_edit import PixRMInferencer

__all__ = ["main"]


def main() -> None:
    """Score aligned (source, edit, instruction) triples and print fused means."""
    parser = argparse.ArgumentParser(description="Score edited images with Qwen3-VL-4B Pure-LoRA PixRM.")
    parser.add_argument(
        "--config",
        default="PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml",
        help="Path to Pure-LoRA YAML config.",
    )
    parser.add_argument(
        "--checkpoint",
        # The local runs/ directory is not distributed.  Override with
        # $PIXRM_CHECKPOINT or pass a path to your own delta/full checkpoint.
        default=os.environ.get(
            "PIXRM_CHECKPOINT",
            "runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt",
        ),
        help="Path to *_delta.pt or full checkpoint directory (default: $PIXRM_CHECKPOINT or local runs/ path).",
    )
    parser.add_argument("--src", nargs="+", required=True, help="Source image path(s).")
    parser.add_argument("--edited", nargs="+", required=True, help="Edited image path(s).")
    parser.add_argument("--prompt", nargs="+", required=True, help="Editing instruction(s).")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not len(args.src) == len(args.edited) == len(args.prompt):
        parser.error("--src, --edited and --prompt must have equal lengths")

    # rm_head_type is fixed to the released two-head recipe here; the
    # implementation also supports single-head configs via its constructor.
    inferencer = PixRMInferencer(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        rm_head_type="ranknet_multi_head",
    )
    with torch.no_grad():
        rewards = inferencer.reward(prompts=args.prompt, image_src=args.src, image_paths=args.edited)
    scores = [float(r[0]) if hasattr(r, "__len__") else float(r) for r in rewards]
    for i, s in enumerate(scores):
        print(f"[{i}] score={s:.4f} | edited={args.edited[i]}")


if __name__ == "__main__":
    main()
