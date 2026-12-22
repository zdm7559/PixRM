r"""Lossless delta compressor and watcher for PixRM Qwen3-VL LoRA checkpoints.

Extracts only the trainable parameters (LoRA adapters, reward heads, and
special-token embedding rows) from a full 9.2 GB ``model.pth`` into a ~164 MiB
``*_delta.pt`` file.  Applying the delta copies those tensors onto a freshly
loaded base model, so the compact file is mathematically equivalent to the full
checkpoint while remaining small enough to archive and transfer.

The compressed checkpoint is applied by
:func:`scripts.compress_pixrm_ckpt.apply_delta_to_model` and is used by the
PixRM evaluation scripts and by ``PixRM/infer_vl_edit.py``.

Run from the repository root::

    python scripts/compress_pixrm_ckpt.py \
        --run-dir runs/pure_lora_qwen3_vl_4b/<config-stem> \
        --out-dir runs/pure_lora_qwen3_vl_4b/compressed --watch
"""

__all__ = ["compress_checkpoint", "apply_delta_to_model", "scan_once", "main"]

import argparse
import gc
import os
import time
from pathlib import Path

import torch


# Metadata only (stored in the delta payload); not needed to apply the delta.
# Override with --base-model or $PIXRM_BASE_MODEL.
DEFAULT_BASE_MODEL = os.environ.get("PIXRM_BASE_MODEL", "/path/to/Qwen3-VL-4B-Instruct")


def compress_checkpoint(
    src_pth: Path,
    dst_pt: Path,
    special_token_ids=(151669,),
    base_model_path: str = DEFAULT_BASE_MODEL,
    include_visual: bool = False,
) -> Path:
    """Write a ``*_delta.pt`` containing only trainable PixRM tensors.

    ``special_token_ids`` must match the id(s) assigned to ``<|Reward|>`` by the
    tokenizer (151669 in the Qwen3-VL recipe).  ``include_visual`` additionally
    stores visual-tower tensors; the released recipe keeps them in LoRA.
    """
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd = torch.load(src_pth, map_location="cpu", weights_only=False, mmap=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    delta_sd = {}
    embed_key = None
    embed_rows = None
    vocab_size = None

    for k, v in sd.items():
        if "lora_" in k or "rm_head" in k or (include_visual and ".visual." in k):
            delta_sd[k] = v.detach().cpu().clone()
        elif "embed_tokens.weight" in k:
            embed_key = k
            vocab_size = int(v.shape[0])
            idx = torch.tensor(list(special_token_ids), dtype=torch.long)
            embed_rows = v[idx].detach().cpu().clone()

    if not delta_sd:
        raise RuntimeError(f"No lora_ or rm_head keys found in {src_pth}")
    if embed_key is None or embed_rows is None:
        raise RuntimeError(f"No embed_tokens.weight found in {src_pth}")

    payload = {
        "format": "pixrm_lora_delta_v1",
        "base_model_path": base_model_path,
        "source_file": str(src_pth),
        "vocab_size": vocab_size,
        "embed_tokens_key": embed_key,
        "special_token_ids": list(special_token_ids),
        "special_token_embeddings": embed_rows,
        "delta_state_dict": delta_sd,
    }

    tmp_path = dst_pt.with_suffix(dst_pt.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, dst_pt)

    del sd, delta_sd, payload
    gc.collect()

    size_mb = dst_pt.stat().st_size / (1024 * 1024)
    print(
        f"[OK] {src_pth} -> {dst_pt} ({size_mb:.1f} MB, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return dst_pt


def apply_delta_to_model(model: torch.nn.Module, delta_path: str | Path) -> torch.nn.Module:
    """Restore a delta checkpoint onto a freshly constructed base model."""
    payload = torch.load(delta_path, map_location="cpu", weights_only=False)
    if not str(payload.get("format", "")).endswith("_lora_delta_v1"):
        raise ValueError(f"Unsupported delta format in {delta_path}")

    state = model.state_dict()
    for k, v in payload["delta_state_dict"].items():
        if k not in state:
            raise KeyError(f"Delta key missing from model: {k}")
        state[k].copy_(v.to(dtype=state[k].dtype, device=state[k].device))

    emb_key = payload["embed_tokens_key"]
    if emb_key not in state:
        raise KeyError(f"Embedding key missing from model: {emb_key}")
    emb_w = state[emb_key]
    idx = torch.tensor(payload["special_token_ids"], dtype=torch.long, device=emb_w.device)
    emb_w[idx] = payload["special_token_embeddings"].to(dtype=emb_w.dtype, device=emb_w.device)
    return model


def scan_once(run_dir: Path, out_dir: Path, extra_ckpts: list[Path], special_token_ids,
              base_model_path: str = DEFAULT_BASE_MODEL):
    """Compress any new checkpoint/final model once; return True when final is done."""
    done_final = False

    for extra in extra_ckpts:
        pth = extra / "model.pth" if extra.is_dir() else extra
        name = extra.name.replace("saved_", "")
        dst = out_dir / f"{name}_delta.pt"
        if pth.is_file() and not dst.exists():
            compress_checkpoint(pth, dst, special_token_ids=special_token_ids,
                                base_model_path=base_model_path)

    if run_dir.is_dir():
        for ckpt_dir in sorted(run_dir.glob("checkpoint-*")):
            if not ckpt_dir.is_dir():
                continue
            pth = ckpt_dir / "model.pth"
            sentinel = ckpt_dir / "training_args.bin"
            dst = out_dir / f"{ckpt_dir.name}_delta.pt"
            if pth.is_file() and sentinel.is_file() and not dst.exists():
                compress_checkpoint(pth, dst, special_token_ids=special_token_ids,
                                    base_model_path=base_model_path)

        final_pth = run_dir / "final_model.pth"
        final_sentinel = run_dir / "config.json"
        final_dst = out_dir / "final_model_delta.pt"
        if final_pth.is_file() and final_sentinel.is_file():
            if not final_dst.exists():
                compress_checkpoint(final_pth, final_dst, special_token_ids=special_token_ids,
                                    base_model_path=base_model_path)
            done_final = True

    return done_final


def main():
    parser = argparse.ArgumentParser(description="Compress PixRM LoRA checkpoints into small delta files.")
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Training output directory containing checkpoint-* / final_model.pth.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Destination directory for *_delta.pt files.")
    parser.add_argument("--extra", type=Path, nargs="*", default=[],
                        help="Additional checkpoint files/directories to pack.")
    parser.add_argument("--special-token-ids", type=int, nargs="+", default=[151669],
                        help="Tokenizer id(s) of <|Reward|> (default: 151669 for Qwen3-VL).")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL,
                        help="Base-model path stored as metadata ($PIXRM_BASE_MODEL or placeholder).")
    parser.add_argument("--watch", action="store_true",
                        help="Poll until final_model.pth has been compressed.")
    parser.add_argument("--interval", type=int, default=60,
                        help="Watch polling interval in seconds.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Compressor started: run_dir={args.run_dir}, out_dir={args.out_dir}", flush=True)

    while True:
        done_final = scan_once(args.run_dir, args.out_dir, args.extra, args.special_token_ids,
                               args.base_model)
        if not args.watch or done_final:
            if done_final:
                print("Final model compressed. Exiting watcher cleanly.", flush=True)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
