r"""Fast batched evaluator for PixRM Qwen3-VL pure-LoRA delta checkpoints.

Evaluates a single checkpoint on:

1. **EditReward-Bench** (local Parquet: 2pair=133 groups, 3pair=150 groups,
   4pair=148 groups) with strict group-ranking and pairwise accuracy following
   ``PixRM/evaluate/calc_accuracy.py``.
2. Full ``data/pairs4b/valid.json`` (6,780 non-tie pairs) plus the 1,000-pair
   Valid-1000 cross-check.

``score_items_batched`` is pointwise: each (source, candidate, prompt) is
encoded independently, and duplicate candidates are scored once.  Candidate A
and B never share a prompt, so swapping their order only permutes two
independent forward passes.

Run from the repository root::

    PYTHONPATH=. python scripts/eval_bench_and_valid.py \
        --config PixRM/config/PixRM-Qwen3-VL-4B-PureLoRA.yaml \
        --delta-ckpt runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt \
        --label ep1.00 --out-json runs/pure_lora_qwen3_vl_4b/eval_ep1.json
"""

__all__ = [
    "load_model",
    "build_dim_messages",
    "score_items_batched",
    "evaluate_editreward_bench",
    "evaluate_valid_json",
    "main",
]
import argparse
import glob
import io
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from tqdm import tqdm

from PixRM.dataset.prompts import (
    INSTRUCTION_EDIT_FOLLOWING,
    INSTRUCTION_EDIT_QUALITY,
    prompt_with_special_token,
    prompt_without_special_token,
)
from PixRM.evaluate.calc_accuracy import (
    calc_accuracy_with_ties_for_editreward_bench,
    calc_accuracy_without_ties,
)
from PixRM.train_qwen_vl_edit import create_model_and_processor
from PixRM.utils.parser import (
    DataConfig,
    ModelConfig,
    PEFTLoraConfig,
    TrainingConfig,
    parse_args_with_yaml,
)
from scripts.compress_pixrm_ckpt import apply_delta_to_model


def load_model(config_path: str, delta_ckpt: str, device: str = "cuda"):
    """Load the base model from YAML and apply a compressed ``*_delta.pt``."""
    (data_config, training_args, model_config, peft_lora_config), _ = parse_args_with_yaml(
        (DataConfig, TrainingConfig, ModelConfig, PEFTLoraConfig),
        config_path,
        is_train=False,
    )
    model, processor, _ = create_model_and_processor(
        model_config=model_config,
        peft_lora_config=peft_lora_config,
        training_args=training_args,
    )
    apply_delta_to_model(model, delta_ckpt)
    model.eval().to(device)

    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size = {
            "shortest_edge": min_pixels,
            "longest_edge": max_pixels,
        }
    return model, processor, model_config, data_config


def build_dim_messages(items, use_special_tokens: bool, reward_dim: str, min_pixels: int, max_pixels: int):
    """Render pointwise chat messages for one reward dimension."""
    tmpl = INSTRUCTION_EDIT_FOLLOWING if reward_dim == "dim1" else INSTRUCTION_EDIT_QUALITY
    suffix = prompt_with_special_token if use_special_tokens else prompt_without_special_token
    msgs = []
    for src_img, cand_img, text in items:
        final_text = tmpl.format(text_prompt=text) + suffix
        msgs.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": src_img, "min_pixels": min_pixels, "max_pixels": max_pixels},
                        {"type": "image", "image": cand_img, "min_pixels": min_pixels, "max_pixels": max_pixels},
                        {"type": "text", "text": final_text},
                    ],
                }
            ]
        )
    return msgs


@torch.no_grad()
def score_items_batched(
    model,
    processor,
    items,
    use_special_tokens: bool,
    min_pixels: int,
    max_pixels: int,
    batch_size: int = 8,
    device: str = "cuda",
    desc: str = "Scoring",
) -> list[float]:
    """Score a list of (src_image_or_path, cand_image_or_path, instruction) items."""
    scores = []
    for i in tqdm(range(0, len(items), batch_size), desc=desc, mininterval=5.0):
        chunk = items[i : i + batch_size]
        msgs_d1 = build_dim_messages(chunk, use_special_tokens, "dim1", min_pixels, max_pixels)
        msgs_d2 = build_dim_messages(chunk, use_special_tokens, "dim2", min_pixels, max_pixels)

        b1 = processor.apply_chat_template(
            msgs_d1,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        b2 = processor.apply_chat_template(
            msgs_d2,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        b1 = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in b1.items()}
        b2 = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in b2.items()}

        logits = model(return_dict=True, batch_dim1=b1, batch_dim2=b2)["logits"]
        scores.extend(logits[:, 0].float().cpu().tolist())
    return scores


def decode_pil(img_field) -> Image.Image:
    if isinstance(img_field, dict) and "bytes" in img_field:
        return Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if isinstance(img_field, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_field)).convert("RGB")
    return Image.open(img_field).convert("RGB")


def parse_comp_letters(comp_type: str) -> tuple[str, str]:
    c = comp_type.replace("vs", "v")
    parts = c.split("v")
    assert len(parts) == 2, f"Unexpected comparison_type: {comp_type}"
    return parts[0].strip(), parts[1].strip()


def parse_pair_gt(ranking: str, left_letter: str, right_letter: str) -> int:
    r = ranking.strip()
    if "=" in r:
        return 0
    if ">" in r:
        hi, lo = [x.strip() for x in r.split(">")]
        if hi == left_letter and lo == right_letter:
            return 1
        if hi == right_letter and lo == left_letter:
            return -1
    if "<" in r:
        lo, hi = [x.strip() for x in r.split("<")]
        if hi == left_letter and lo == right_letter:
            return 1
        if hi == right_letter and lo == left_letter:
            return -1
    raise ValueError(f"Cannot parse ranking '{ranking}' for ({left_letter}, {right_letter})")


def evaluate_editreward_bench(model, processor, model_config, data_config, bench_dir: str, batch_size: int, device: str):
    """Evaluate EditReward-Bench and return per-split strict/pairwise metrics.

    Each group has one instruction and K candidates (K=2,3,4).  ``strict``
    ranking requires every pair in the group to be ordered correctly; pairwise
    accuracy is computed over all K*(K-1)/2 comparisons in the group.  The
    2-pair split also reports the tie-calibrated 2-choice accuracy and its
    in-set optimal epsilon (used for diagnostic comparison with VLM judges).
    """
    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704

    overall_h, overall_m = [], []
    overall_strict_correct = 0
    overall_strict_total = 0
    bench_results = {}

    for split_name in ["2pair", "3pair", "4pair"]:
        files = sorted(glob.glob(os.path.join(bench_dir, split_name, "*.parquet")))
        rows = []
        for f in files:
            rows.extend(pq.read_table(f).to_pylist())

        # Group by original sample id prefix and deduplicate candidate images per group
        groups = defaultdict(lambda: {"instruction": None, "src": None, "cands": {}, "pairs": []})
        for r in rows:
            gid = r["id"].split("_")[0] if "_" in r["id"] else r["id"]
            g = groups[gid]
            if g["instruction"] is None:
                g["instruction"] = r["instruction"]
                g["src"] = decode_pil(r["source_image"])
            l1, l2 = parse_comp_letters(r["comparison_type"])
            if l1 not in g["cands"]:
                g["cands"][l1] = decode_pil(r["candidate_1"])
            if l2 not in g["cands"]:
                g["cands"][l2] = decode_pil(r["candidate_2"])
            gt = parse_pair_gt(r["ranking"], l1, l2)
            g["pairs"].append((l1, l2, gt, r["ranking"]))

        # Flatten unique (group, letter) items for batched scoring
        item_keys = []
        items = []
        for gid in sorted(groups.keys()):
            g = groups[gid]
            for letter in sorted(g["cands"].keys()):
                item_keys.append((gid, letter))
                items.append((g["src"], g["cands"][letter], g["instruction"]))

        raw_scores = score_items_batched(
            model,
            processor,
            items,
            use_special_tokens=model_config.use_special_tokens,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            batch_size=batch_size,
            device=device,
            desc=f"EditReward-Bench {split_name}",
        )
        score_map = dict(zip(item_keys, raw_scores))

        # Compute pairwise labels & diffs
        split_h, split_m = [], []
        for gid in sorted(groups.keys()):
            g = groups[gid]
            for l1, l2, gt, _ in g["pairs"]:
                diff = score_map[(gid, l1)] - score_map[(gid, l2)]
                split_h.append(gt)
                split_m.append(diff)

        opt_eps = 0.0
        if split_name == "2pair":
            pair_acc, opt_eps = calc_accuracy_with_ties_for_editreward_bench(split_h, split_m)
            pair_acc_notie = calc_accuracy_without_ties(split_h, split_m)
        else:
            pair_acc = calc_accuracy_without_ties(split_h, split_m)
            pair_acc_notie = pair_acc

        # Strict ranking accuracy per group
        strict_correct = 0
        strict_correct_strict_eps = 0
        total_groups = len(groups)
        for gid in sorted(groups.keys()):
            g = groups[gid]
            if split_name == "2pair":
                l1, l2, gt, _ = g["pairs"][0]
                diff = score_map[(gid, l1)] - score_map[(gid, l2)]
                if gt == 0:
                    ok = abs(diff) <= opt_eps
                    ok_strict = ok
                else:
                    ok = (gt * diff) > 0
                    ok_strict = (gt * diff) > 0 and abs(diff) > opt_eps
                strict_correct += int(ok)
                strict_correct_strict_eps += int(ok_strict)
            else:
                ok = all((gt * (score_map[(gid, l1)] - score_map[(gid, l2)])) > 0 for l1, l2, gt, _ in g["pairs"])
                strict_correct += int(ok)
                strict_correct_strict_eps += int(ok)

        bench_results[split_name] = {
            "groups": total_groups,
            "pairs": len(split_h),
            "strict_ranking_acc": strict_correct / total_groups,
            "strict_ranking_acc_eps": strict_correct_strict_eps / total_groups,
            "strict_correct": strict_correct,
            "pairwise_acc": pair_acc,
            "pairwise_acc_notie": pair_acc_notie,
            "optimal_epsilon": opt_eps,
        }
        overall_h.extend(split_h)
        overall_m.extend(split_m)
        overall_strict_correct += strict_correct
        overall_strict_total += total_groups

    overall_pair_acc, overall_eps = calc_accuracy_with_ties_for_editreward_bench(overall_h, overall_m)
    overall_strict_acc = overall_strict_correct / overall_strict_total
    overall_strict_eps_correct = (
        round(bench_results["2pair"]["strict_ranking_acc_eps"] * bench_results["2pair"]["groups"])
        + bench_results["3pair"]["strict_correct"]
        + bench_results["4pair"]["strict_correct"]
    )
    bench_results["overall"] = {
        "groups": overall_strict_total,
        "pairs": len(overall_h),
        "strict_ranking_acc": overall_strict_acc,
        "strict_ranking_acc_eps": overall_strict_eps_correct / overall_strict_total,
        "strict_correct": overall_strict_correct,
        "pairwise_acc_with_ties": overall_pair_acc,
        "overall_optimal_epsilon": overall_eps,
    }
    return bench_results


def evaluate_valid_json(
    model,
    processor,
    model_config,
    data_config,
    valid_json_path: str,
    valid_1000_path: str,
    batch_size: int,
    device: str,
):
    """Evaluate the 6,780-pair validation file and the Valid-1000 subset.

    Candidate scores are computed once per unique (source, candidate, prompt)
    triple, then reused for both files.  Accuracy counts ``score(path1) >
    score(path2)``; ties count as errors.  This is the same pairwise convention
    used by the base VLM judge on Valid-1000.
    """
    min_pixels = getattr(data_config, "min_pixels", None) or 200704
    max_pixels = getattr(data_config, "max_pixels", None) or 200704

    with open(valid_json_path, "r", encoding="utf-8") as f:
        valid_rows = json.load(f)

    uniq_keys = []
    seen = set()
    for r in valid_rows:
        for p in (r["path1"], r["path2"]):
            k = (r["path_src"], p, r["prompt"])
            if k not in seen:
                seen.add(k)
                uniq_keys.append(k)

    raw_scores = score_items_batched(
        model,
        processor,
        uniq_keys,
        use_special_tokens=model_config.use_special_tokens,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        batch_size=batch_size,
        device=device,
        desc="Full valid.json (unique imgs)",
    )
    score_map = dict(zip(uniq_keys, raw_scores))

    def _eval_rows(rows):
        correct = 0
        s1_list, s2_list = [], []
        for r in rows:
            s1 = score_map[(r["path_src"], r["path1"], r["prompt"])]
            s2 = score_map[(r["path_src"], r["path2"], r["prompt"])]
            s1_list.append(s1)
            s2_list.append(s2)
            if s1 > s2:
                correct += 1
        # Select samples strictly by |mu_A - mu_B| (no labels or variance); stable sort breaks ties deterministically.
        gaps = np.asarray(s1_list) - np.asarray(s2_list)
        top = np.argsort(-np.abs(gaps), kind="stable")[:len(rows) // 2]
        return {
            "top_half_by_gap": {
                "pairs": len(top),
                "acc": float(np.mean(gaps[top] > 0)) if len(top) else None,
            },
            "total_pairs": len(rows),
            "correct": correct,
            "acc": correct / len(rows),
            "r_chosen_avg": float(np.mean(s1_list)),
            "r_rejected_avg": float(np.mean(s2_list)),
        }

    out = {"valid_full": _eval_rows(valid_rows)}
    if valid_1000_path and os.path.exists(valid_1000_path):
        with open(valid_1000_path, "r", encoding="utf-8") as f:
            v1000 = json.load(f)
        out["valid_1000_crosscheck"] = _eval_rows(v1000)
    return out


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate an PixRM delta checkpoint on EditReward-Bench + Valid-1000.")
    parser.add_argument("--config", required=True, help="Path to the PixRM YAML config.")
    parser.add_argument("--delta-ckpt", required=True, help="Path to *_delta.pt.")
    parser.add_argument("--label", required=True, help="Label written into the output JSON.")
    parser.add_argument("--bench-dir", default="data/EditReward-Bench",
                        help="EditReward-Bench Parquet root.")
    parser.add_argument("--valid-json", default="data/pairs4b/valid.json")
    parser.add_argument("--valid-1000-json", default="data/pairs4b/valid_1000.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-json", required=True, help="Destination JSON summary.")
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== Evaluating [{args.label}] ({args.delta_ckpt}) ===", flush=True)
    model, processor, model_config, data_config = load_model(args.config, args.delta_ckpt, device="cuda")

    bench = evaluate_editreward_bench(
        model, processor, model_config, data_config, args.bench_dir, args.batch_size, device="cuda"
    )
    valid = evaluate_valid_json(
        model,
        processor,
        model_config,
        data_config,
        args.valid_json,
        args.valid_1000_json,
        args.batch_size,
        device="cuda",
    )

    elapsed = time.time() - t0
    summary = {
        "label": args.label,
        "delta_ckpt": args.delta_ckpt,
        "elapsed_sec": round(elapsed, 1),
        "editreward_bench": bench,
        "valid_pairs4b": valid,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE {args.label}] in {elapsed:.1f}s -> {out_path}", flush=True)
    print(
        f"  EditReward-Bench Strict Acc: K=2 {bench['2pair']['strict_ranking_acc']*100:.2f}% "
        f"(eps-strict {bench['2pair']['strict_ranking_acc_eps']*100:.2f}%) | "
        f"K=3 {bench['3pair']['strict_ranking_acc']*100:.2f}% | "
        f"K=4 {bench['4pair']['strict_ranking_acc']*100:.2f}% | "
        f"Overall {bench['overall']['strict_ranking_acc']*100:.2f}% "
        f"(eps-strict {bench['overall']['strict_ranking_acc_eps']*100:.2f}%)",
        flush=True,
    )
    print(
        f"  valid.json (6,780 pairs): Acc {valid['valid_full']['acc']*100:.2f}% | "
        f"valid_1000 crosscheck: Acc {valid['valid_1000_crosscheck']['acc']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
