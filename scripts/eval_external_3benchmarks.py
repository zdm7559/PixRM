r"""Evaluate PixRM on three external image-editing benchmarks.

1. **GenAI-Bench** (TIGER-Lab/GenAI-Bench, ``image_edition``; test=983,
   test_v1=919 pairs): pairwise accuracy with and without ties.  The dataset is
   fetched through Hugging Face ``datasets``.
2. **AURORA-Bench** (McGill-NLP/AURORA human ratings; 2,000 items -> 4,000
   pairs): pairwise accuracy with/without ties and pointwise Spearman.
3. **ImagenHub** (Text-Guided IE; 179 prompts x 8 models = 1,432 items):
   Spearman v1/v2 and per-model correlations.

The README reports the no-tie pairwise accuracy for GenAI-Bench and
AURORA-Bench.  This script keeps the existing local path names
(``data/ext_bench/...``); AURORA and ImagenHub JSON files must be prepared
locally, while GenAI-Bench is downloaded by ``datasets`` on first use.

Run from the repository root::

    PYTHONPATH=. python scripts/eval_external_3benchmarks.py \
        --config PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml \
        --delta-ckpt runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
        --label ep1.00 --out-json runs/pure_lora_qwen3_vl_4b/external_ep1.json
"""

__all__ = [
    "evaluate_genai_bench",
    "evaluate_aurora_bench",
    "evaluate_imagenhub",
    "main",
]
import argparse
import json
import math
import os
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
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
        # Some zips extract without the leading 'human_ratings/' or with an extra folder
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

    # 1. Pairwise evaluation (group by input + prompt -> all pairs among models)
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

    # 2. Pointwise Spearman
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


def evaluate_imagenhub(model, processor, model_config, data_config, imagenhub_json: str, batch_size: int, device: str):
    """Score ImagenHub and compute v1/v2 Spearman correlations."""
    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704
    with open(imagenhub_json, "r", encoding="utf-8") as f:
        rows = json.load(f)

    items = [(r["input_path"], r["output_path"], r["instruction"]) for r in rows]
    preds = score_items_batched(
        model, processor, items, model_config.use_special_tokens,
        min_pixels, max_pixels, batch_size=batch_size, device=device,
        desc="ImagenHub TIE (1432 imgs)",
    )

    by_model = defaultdict(list)
    by_prompt = defaultdict(list)
    for r, pred in zip(rows, preds):
        gt = float(r["score"])
        by_model[r["model"]].append((gt, float(pred)))
        by_prompt[r["filename"]].append((gt, float(pred)))

    # v1: per-model Spearman + tanh(mean(r))
    per_model_r = {}
    for m, lst in by_model.items():
        r_val, _ = spearmanr([x[1] for x in lst], [x[0] for x in lst])
        per_model_r[m] = float(r_val)
    mean_model_r = float(np.mean(list(per_model_r.values())))
    eval_bench_v1_r = float((math.exp(2 * mean_model_r) - 1) / (math.exp(2 * mean_model_r) + 1))

    # Fisher-Z proper average
    zs = [math.atanh(max(-0.9999, min(0.9999, r))) for r in per_model_r.values()]
    fisher_z_r = float(math.tanh(np.mean(zs)))

    # v2: per-prompt Spearman & global Z-score Spearman
    per_prompt_rs = []
    all_gt, all_zpred = [], []
    for uid, lst in by_prompt.items():
        gt_l = [x[0] for x in lst]
        pr_l = [x[1] for x in lst]
        rp, _ = spearmanr(pr_l, gt_l)
        if not np.isnan(rp):
            per_prompt_rs.append(float(rp))
        mu, sd = float(np.mean(pr_l)), float(np.std(pr_l))
        z_l = [(x - mu) / sd if sd > 1e-6 else 0.0 for x in pr_l]
        all_gt.extend(gt_l)
        all_zpred.extend(z_l)

    v2_per_prompt_r = float(np.mean(per_prompt_rs))
    v2_zscore_r = float(spearmanr(all_zpred, all_gt)[0])
    global_raw_r = float(spearmanr(preds, [float(r["score"]) for r in rows])[0])

    return {
        "total_images": len(rows),
        "eval_bench_v1_spearman": eval_bench_v1_r,
        "mean_per_model_spearman": mean_model_r,
        "fisher_z_per_model_spearman": fisher_z_r,
        "v2_avg_per_prompt_spearman": v2_per_prompt_r,
        "v2_global_zscore_spearman": v2_zscore_r,
        "global_raw_spearman": global_raw_r,
        "per_model_spearman": per_model_r,
    }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate an PixRM delta checkpoint on 3 external benchmarks.")
    parser.add_argument("--config", required=True, help="Path to the PixRM YAML config.")
    parser.add_argument("--delta-ckpt", required=True, help="Path to *_delta.pt.")
    parser.add_argument("--label", required=True, help="Label written into the output JSON.")
    parser.add_argument("--aurora-dir", default="data/ext_bench/aurora")
    parser.add_argument("--imagenhub-json", default="data/ext_bench/imagenhub_tie/imagenhub_tie.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== External 3-Benchmark Eval [{args.label}] ===", flush=True)
    model, processor, model_config, data_config = load_model(args.config, args.delta_ckpt, device="cuda")

    genai = evaluate_genai_bench(model, processor, model_config, data_config, args.batch_size, device="cuda")
    aurora = evaluate_aurora_bench(model, processor, model_config, data_config, args.aurora_dir, args.batch_size, device="cuda")
    imagenhub = evaluate_imagenhub(model, processor, model_config, data_config, args.imagenhub_json, args.batch_size, device="cuda")

    elapsed = time.time() - t0
    summary = {
        "label": args.label,
        "delta_ckpt": args.delta_ckpt,
        "elapsed_sec": round(elapsed, 1),
        "genai_bench": genai,
        "aurora_bench": aurora,
        "imagenhub": imagenhub,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE {args.label}] in {elapsed:.1f}s -> {out_path}", flush=True)
    print(f"  GenAI-Bench test (983):   acc_with_ties={genai['test']['acc_with_ties']*100:.2f}% | no_ties={genai['test']['acc_without_ties']*100:.2f}%", flush=True)
    print(f"  GenAI-Bench test_v1(919): acc_with_ties={genai['test_v1']['acc_with_ties']*100:.2f}% | no_ties={genai['test_v1']['acc_without_ties']*100:.2f}%", flush=True)
    print(f"  AURORA-Bench (4000 pairs): acc_with_ties={aurora['acc_with_ties']*100:.2f}% | no_ties={aurora['acc_without_ties']*100:.2f}% | Spearman={aurora['pointwise_global_spearman']*100:.2f}", flush=True)
    print(f"  ImagenHub (1432 imgs):    v1={imagenhub['eval_bench_v1_spearman']*100:.2f} | mean_model={imagenhub['mean_per_model_spearman']*100:.2f} | v2_zscore={imagenhub['v2_global_zscore_spearman']*100:.2f} | raw={imagenhub['global_raw_spearman']*100:.2f}", flush=True)


if __name__ == "__main__":
    main()
