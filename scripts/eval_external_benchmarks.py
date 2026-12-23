r"""Evaluate PixRM on external image-editing benchmarks.

1. **GenAI-Bench** (TIGER-Lab/GenAI-Bench, ``image_edition``; test=983,
   test_v1=919 pairs): pairwise accuracy with and without ties.  The dataset is
   fetched through Hugging Face ``datasets``.
2. **AURORA-Bench** (McGill-NLP/AURORA human ratings; 2,000 items -> 4,000
   pairs): pairwise accuracy with/without ties and pointwise Spearman.

The README reports the no-tie pairwise accuracy for GenAI-Bench and
AURORA-Bench.  AURORA JSON files must be prepared locally under
``data/ext_bench/aurora``, while GenAI-Bench is downloaded by ``datasets`` on
first use.

Run from the repository root::

    PYTHONPATH=. python scripts/eval_external_benchmarks.py \
        --config PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml \
        --delta-ckpt runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
        --label ep1.00 --out-json runs/pure_lora_qwen3_vl_4b/external_ep1.json
"""

__all__ = [
    "evaluate_genai_bench",
    "evaluate_aurora_bench",
    "main",
]
import argparse
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr

from PixRM.evaluate.calc_accuracy import (
    calc_accuracy_with_ties,
    calc_accuracy_without_ties,
)
from scripts.eval_bench_and_valid import (
    load_model,
    score_items_batched,
)


def evaluate_genai_bench(model, processor, model_config, data_config, batch_size: int, device: str):
    """Score GenAI-Bench test/test_v1 and report with/without-tie accuracy."""
    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704
    ds = load_dataset("TIGER-Lab/GenAI-Bench", "image_edition")

    out = {}
    for split in ["test", "test_v1"]:
        d = ds[split]
        items_a, items_b, human_labels = [], [], []
        for row in d:
            prompt = row["instruct_prompt"]
            src = row["source_image"].convert("RGB")
            left = row["left_output_image"].convert("RGB")
            right = row["right_output_image"].convert("RGB")
            items_a.append((src, left, prompt))
            items_b.append((src, right, prompt))
            vt = row["vote_type"]
            if vt == "leftvote":
                human_labels.append(1)
            elif vt == "rightvote":
                human_labels.append(-1)
            else:
                human_labels.append(0)

        scores_a = score_items_batched(
            model, processor, items_a, model_config.use_special_tokens,
            min_pixels, max_pixels, batch_size=batch_size, device=device,
            desc=f"GenAI-Bench {split} (left)",
        )
        scores_b = score_items_batched(
            model, processor, items_b, model_config.use_special_tokens,
            min_pixels, max_pixels, batch_size=batch_size, device=device,
            desc=f"GenAI-Bench {split} (right)",
        )
        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        acc_ties = calc_accuracy_with_ties(human_labels, diffs)
        acc_noties = calc_accuracy_without_ties(human_labels, diffs)
        out[split] = {
            "total_pairs": len(human_labels),
            "non_tie_pairs": sum(1 for h in human_labels if h != 0),
            "acc_with_ties": float(acc_ties),
            "acc_without_ties": float(acc_noties),
        }
    return out


def evaluate_aurora_bench(model, processor, model_config, data_config, aurora_dir: str, batch_size: int, device: str):
    """Score AURORA pointwise and build pairwise + Spearman metrics.

    The human score is a 1-5 rating.  Pairwise labels compare two model outputs
    for the same (input, prompt); ties are handled by the shared metric helpers.
    """
    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704
    aurora_root = Path(aurora_dir)
    with open(aurora_root / "aurora_human_ratings.json", "r", encoding="utf-8") as f:
        rows = json.load(f)

    def resolve_path(rel_p: str) -> Path:
        p1 = aurora_root / rel_p
        if p1.is_file():
            return p1
        if rel_p.startswith("human_ratings/"):
            p2 = aurora_root / rel_p[len("human_ratings/"):]
            if p2.is_file():
                return p2
        raise FileNotFoundError(f"AURORA image not found: {rel_p} under {aurora_root}")

    items = []
    valid_rows = []
    for r in rows:
        inp = resolve_path(r["input"])
        gen = resolve_path(r["gen"])
        items.append((str(inp), str(gen), r["prompt"]))
        valid_rows.append(r)

    preds = score_items_batched(
        model, processor, items, model_config.use_special_tokens,
        min_pixels, max_pixels, batch_size=batch_size, device=device,
        desc="AURORA-Bench (2000 imgs)",
    )

    by_prompt = defaultdict(list)
    by_model = defaultdict(list)
    for r, pred in zip(valid_rows, preds):
        entry = {"score": float(r["score"]), "pred": float(pred), "model": r["model"], "task": r.get("task", "")}
        by_prompt[(r["input"], r["prompt"])].append(entry)
        by_model[r["model"]].append(entry)

    human_labels, model_diffs = [], []
    for key, group in by_prompt.items():
        for a, b in combinations(group, 2):
            if a["score"] > b["score"]:
                gt = 1
            elif a["score"] < b["score"]:
                gt = -1
            else:
                gt = 0
            human_labels.append(gt)
            model_diffs.append(a["pred"] - b["pred"])

    acc_ties = calc_accuracy_with_ties(human_labels, model_diffs)
    acc_noties = calc_accuracy_without_ties(human_labels, model_diffs)

    per_model_spearman = {}
    for m, lst in by_model.items():
        r_val, _ = spearmanr([x["pred"] for x in lst], [x["score"] for x in lst])
        per_model_spearman[m] = float(r_val)
    global_spearman, _ = spearmanr(preds, [float(r["score"]) for r in valid_rows])

    return {
        "total_images": len(valid_rows),
        "total_prompts": len(by_prompt),
        "total_pairs": len(human_labels),
        "non_tie_pairs": sum(1 for h in human_labels if h != 0),
        "acc_with_ties": float(acc_ties),
        "acc_without_ties": float(acc_noties),
        "pointwise_mean_model_spearman": float(np.mean(list(per_model_spearman.values()))),
        "pointwise_global_spearman": float(global_spearman),
        "per_model_spearman": per_model_spearman,
    }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate a PixRM delta checkpoint on external benchmarks.")
    parser.add_argument("--config", required=True, help="Path to the PixRM YAML config.")
    parser.add_argument("--delta-ckpt", required=True, help="Path to *_delta.pt.")
    parser.add_argument("--label", required=True, help="Label written into the output JSON.")
    parser.add_argument("--aurora-dir", default="data/ext_bench/aurora")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== External Benchmarks Eval [{args.label}] ===", flush=True)
    model, processor, model_config, data_config = load_model(args.config, args.delta_ckpt, device="cuda")

    genai = evaluate_genai_bench(model, processor, model_config, data_config, args.batch_size, device="cuda")
    aurora = evaluate_aurora_bench(model, processor, model_config, data_config, args.aurora_dir, args.batch_size, device="cuda")

    elapsed = time.time() - t0
    summary = {
        "label": args.label,
        "delta_ckpt": args.delta_ckpt,
        "elapsed_sec": round(elapsed, 1),
        "genai_bench": genai,
        "aurora_bench": aurora,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE {args.label}] in {elapsed:.1f}s -> {out_path}", flush=True)
    print(f"  GenAI-Bench test (983):   acc_with_ties={genai['test']['acc_with_ties']*100:.2f}% | no_ties={genai['test']['acc_without_ties']*100:.2f}%", flush=True)
    print(f"  GenAI-Bench test_v1(919): acc_with_ties={genai['test_v1']['acc_with_ties']*100:.2f}% | no_ties={genai['test_v1']['acc_without_ties']*100:.2f}%", flush=True)
    print(f"  AURORA-Bench (4000 pairs): acc_with_ties={aurora['acc_with_ties']*100:.2f}% | no_ties={aurora['acc_without_ties']*100:.2f}% | Spearman={aurora['pointwise_global_spearman']*100:.2f}", flush=True)


if __name__ == "__main__":
    main()
