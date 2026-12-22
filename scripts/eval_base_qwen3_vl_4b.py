r"""Zero-shot VLM-as-a-Judge evaluator for the base Qwen3-VL-4B-Instruct judge.

This is the comparison baseline in the README.  It uses the official prompt
templates and parsing protocols under ``PixRM/evaluate/templates/``:

1. EditReward-Bench (2pair=133, 3pair=150 groups/450 pairs, 4pair=148 groups/888
   pairs) -> ``pairwise_2pair.txt`` / ``pairwise_3pair.txt`` /
   ``pairwise_4pair.txt``.
2. GenAI-Bench (TIGER-Lab/GenAI-Bench image_edition: test=983, test_v1=919) ->
   ``pairwise.txt``.
3. AURORA-Bench (McGill-NLP/AURORA human_ratings: 4,000 pairwise comparisons) ->
   ``pairwise_aurora.txt`` (supports ``--shard_idx``/``--num_shards``).
4. ImagenHub (Text-Guided IE: 1,432 images) -> ``viescore.txt``
   (VIEScore O = sqrt(min(s1, s2) * min(s3, s4))).
5. ``valid_1000.json`` (1,000 non-tie held-out pairs, 50/50 randomized L/R swap
   to measure positional bias) -> ``pairwise_3pair.txt`` (forced binary
   choice).
"""
import argparse
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

__all__ = [
    "load_base_model",
    "generate_batched_lazy",
    "run_editreward_bench",
    "run_valid_1000",
    "run_genai_bench",
    "run_imagenhub",
    "run_aurora_shard",
    "main",
]

TEMPLATE_DIR = Path("PixRM/evaluate/templates")

try:
    import flash_attn  # noqa: F401
    _HAS_FLASH_ATTN = True
except ImportError:
    _HAS_FLASH_ATTN = False


def load_template(rel_path: str) -> str:
    return (TEMPLATE_DIR / rel_path).read_text(encoding="utf-8")


def decode_pil(img_field) -> Image.Image:
    if isinstance(img_field, Image.Image):
        return img_field.convert("RGB")
    if isinstance(img_field, dict) and "bytes" in img_field:
        return Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if isinstance(img_field, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_field)).convert("RGB")
    return Image.open(img_field).convert("RGB")


def load_base_model(model_path: str, device: str, min_pixels: int = 200704, max_pixels: int = 200704):
    processor = AutoProcessor.from_pretrained(model_path)
    processor.tokenizer.padding_side = "left"
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size = {
            "shortest_edge": min_pixels,
            "longest_edge": max_pixels,
        }
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        # FlashAttention-2 when available, otherwise PyTorch SDPA.  This keeps
        # the baseline runnable on machines without the CUDA extension.
        attn_implementation="flash_attention_2" if _HAS_FLASH_ATTN else "sdpa",
    )
    model.eval().to(device)
    return model, processor


def build_interleaved_message(prompt_text: str, image_placeholders: list[tuple[str, object]], min_pixels: int, max_pixels: int):
    """Split prompt_text sequentially on image placeholders, lazily decoding PIL images."""
    content = []
    remaining = prompt_text
    for placeholder, img_src in image_placeholders:
        parts = remaining.split(placeholder, 1)
        assert len(parts) == 2, f"Placeholder {placeholder} not found in template"
        if parts[0]:
            content.append({"type": "text", "text": parts[0]})
        content.append({
            "type": "image",
            "image": decode_pil(img_src),
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
        })
        remaining = parts[1]
    if remaining:
        content.append({"type": "text", "text": remaining})
    return [{"role": "user", "content": content}]


@torch.no_grad()
def generate_batched_lazy(
    model,
    processor,
    specs: list[tuple[str, list[tuple[str, object]]]],
    min_pixels: int = 200704,
    max_pixels: int = 200704,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    device: str = "cuda",
    desc: str = "Generating",
) -> list[str]:
    """Decode images lazily per batch to keep host RAM low."""
    outputs_text = []
    for i in tqdm(range(0, len(specs), batch_size), desc=desc, mininterval=5.0):
        chunk_specs = specs[i : i + batch_size]
        chunk_msgs = [
            build_interleaved_message(p_text, img_phs, min_pixels, max_pixels)
            for p_text, img_phs in chunk_specs
        ]
        inputs = processor.apply_chat_template(
            chunk_msgs,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        trimmed = gen_ids[:, in_len:]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
        outputs_text.extend(decoded)
    return outputs_text


# ---- Official pairwise & VIEScore response parsers ----

def parse_2pair_response(response: str) -> str:
    patterns = [
        r"\[\[([^\]]+)\]\]",
        r"\\boxed\{([^}]+)\}",
        r"\[([ABab][><=][ABab])\]",
        r"(?:Final verdict|verdict|answer):\s*([ABab][><=][ABab])(?:\s*$|\s*\.?\s*$)",
        r"\b([ABab]\s*[><=]\s*[ABab])\b(?=\s*(?:\.|$|,|\s))",
        r"(?:Model\s+)?([ABab])\s+is\s+better",
        r"both\s+(?:are\s+)?(?:equal|same|tie|tied)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, response, re.IGNORECASE | re.MULTILINE))
        if matches:
            match = matches[-1]
            raw = (match.group(1) if match.groups() else match.group(0)).strip().upper().replace(" ", "")
            if "A>B" in raw or "LEFT>RIGHT" in raw:
                return "A>B"
            if "B>A" in raw or "RIGHT>LEFT" in raw:
                return "B>A"
            if "A=B" in raw or "A==B" in raw or "TIE" in raw or "EQUAL" in raw:
                return "A=B"
    better_match = re.search(r"\b([ABab])\s+is\s+better", response, re.IGNORECASE)
    if better_match:
        letter = better_match.group(1).upper()
        return f"{letter}>{'B' if letter == 'A' else 'A'}"
    for pat in [
        r"both\s+(?:are\s+)?(?:equal|same|tie|tied|equivalent)",
        r"(?:they\s+are\s+)?(?:equal|same|tie|tied|equivalent)",
        r"no\s+difference",
        r"can't\s+decide",
        r"both\s+(?:look|are)\s+good",
        r"both\s+(?:look|are)\s+bad",
    ]:
        if re.search(pat, response, re.IGNORECASE):
            return "A=B"
    return "Unknown"


def parse_genai_response(response: str) -> tuple[str, int | None]:
    """Return (4-class label, 3-class int in {1, -1, 0, None})."""
    matches = list(re.finditer(r"\[\[([^\]]+)\]\]", response, re.IGNORECASE))
    if matches:
        raw = matches[-1].group(1).strip().upper().replace(" ", "")
        if "A=B=GOOD" in raw:
            return "A=B=Good", 0
        if "A=B=BAD" in raw:
            return "A=B=Bad", 0
        if "A=B" in raw or "TIE" in raw:
            return "A=B", 0
        if "A>B" in raw or "LEFT>RIGHT" in raw:
            return "A>B", 1
        if "B>A" in raw or "RIGHT>LEFT" in raw:
            return "B>A", -1
    v2 = parse_2pair_response(response)
    if v2 == "A>B":
        return "A>B", 1
    if v2 == "B>A":
        return "B>A", -1
    if v2 == "A=B":
        return "A=B", 0
    return "Unknown", None


def parse_multi_pair_response(response: str, comparison_type: str) -> str:
    c = comparison_type.replace("vs", "v")
    left_l, right_l = [x.strip().upper() for x in c.split("v")]
    patterns = [
        r"\[\[([^\]]+)\]\]",
        r"\\boxed\{([^}]+)\}",
        r"\[([ABCDabcd][><][ABCDabcd])\]",
        r"\[(Left>Right|Right>Left)\]",
        r"(?:Final verdict|verdict|answer):\s*([ABCDabcd][><][ABCDabcd])(?:\s*$|\s*\.?\s*$)",
        r"\b([ABCDabcd]\s*[><]\s*[ABCDabcd])\b(?=\s*(?:\.|$|,|\s))",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, response, re.IGNORECASE | re.MULTILINE))
        if matches:
            match = matches[-1]
            raw = (match.group(1) if match.groups() else match.group(0)).strip().upper().replace(" ", "")
            if "LEFT>RIGHT" in raw:
                return f"{left_l}>{right_l}"
            if "RIGHT>LEFT" in raw:
                return f"{right_l}>{left_l}"
            if f"{left_l}>{right_l}" in raw or f"{right_l}<{left_l}" in raw:
                return f"{left_l}>{right_l}"
            if f"{right_l}>{left_l}" in raw or f"{left_l}<{right_l}" in raw:
                return f"{right_l}>{left_l}"
    if re.search(r"left\s+(?:image\s+)?is\s+better", response, re.IGNORECASE):
        return f"{left_l}>{right_l}"
    if re.search(r"right\s+(?:image\s+)?is\s+better", response, re.IGNORECASE):
        return f"{right_l}>{left_l}"
    m = re.search(r"\b([ABCDabcd])\s+is\s+better", response, re.IGNORECASE)
    if m:
        win = m.group(1).upper()
        if win == left_l:
            return f"{left_l}>{right_l}"
        if win == right_l:
            return f"{right_l}>{left_l}"
    return "Unknown"


def parse_viescore_response(response: str) -> tuple[list[float] | None, float | None, float | None]:
    """Parse [s1, s2, s3, s4] from VIEScore JSON output.
    Returns (scores_4, vie_overall=sqrt(min(s1,s2)*min(s3,s4)), mean_score).
    """
    scores = None
    json_blocks = re.findall(r"\{[^{}]*\"score\"[^{}]*\}", response, re.DOTALL | re.IGNORECASE)
    for blk in reversed(json_blocks):
        try:
            obj = json.loads(blk)
            if isinstance(obj.get("score"), list) and len(obj["score"]) >= 4:
                scores = [float(x) for x in obj["score"][:4]]
                break
        except Exception:
            pass
    if scores is None:
        m = re.search(
            r"\"?score\"?\s*:\s*\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)",
            response,
            re.IGNORECASE,
        )
        if m:
            scores = [float(m.group(i)) for i in range(1, 5)]
    if scores is None:
        return None, None, None
    scores = [max(0.0, min(10.0, x)) for x in scores]
    sc = min(scores[0], scores[1])
    pq_s = min(scores[2], scores[3])
    overall = math.sqrt(sc * pq_s)
    mean_s = float(np.mean(scores))
    return scores, overall, mean_s


# ---- Benchmark runners ----

def run_editreward_bench(model, processor, bench_dir: str, batch_size: int, max_new_tokens: int, device: str, min_pixels: int, max_pixels: int, out_dir: Path, limit_rows: int | None = None):
    """Run the zero-shot judge on EditReward-Bench and return group/pair metrics.

    ``strict_acc`` requires the complete predicted ordering to match the human
    order within each group; ``pair_acc`` is the accuracy over every comparison
    in the group.  Unknown/parse-failed responses are counted separately.
    """
    results = {}
    total_correct_groups = 0
    total_groups_all = 0

    for split_name, tmpl_rel in [
        ("2pair", "image_edition/pairwise_2pair.txt"),
        ("3pair", "image_edition/pairwise_3pair.txt"),
        ("4pair", "image_edition/pairwise_4pair.txt"),
    ]:
        tmpl = load_template(tmpl_rel)
        files = sorted(glob.glob(os.path.join(bench_dir, split_name, "*.parquet")))
        rows = []
        for f in files:
            rows.extend(pq.read_table(f).to_pylist())
        if limit_rows is not None:
            rows = rows[:limit_rows]

        specs = []
        for r in rows:
            p = tmpl.replace("<source_prompt>", "").replace("<target_prompt>", "")
            p = p.replace("<instruct_prompt>", r["instruction"])
            p = p.replace("<comparison_type>", r.get("comparison_type", "AvsB"))
            specs.append((p, [
                ("<source_image>", r["source_image"]),
                ("<left_output_image>", r["candidate_1"]),
                ("<right_output_image>", r["candidate_2"]),
            ]))

        responses = generate_batched_lazy(
            model, processor, specs, min_pixels=min_pixels, max_pixels=max_pixels,
            batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, desc=f"Base EditReward-Bench {split_name}",
        )

        groups = defaultdict(list)
        pair_correct = 0
        unknown_cnt = 0
        raw_records = []
        for r, resp in zip(rows, responses):
            gid = r["id"].split("_")[0] if "_" in r["id"] else r["id"]
            if split_name == "2pair":
                pred = parse_2pair_response(resp)
            else:
                pred = parse_multi_pair_response(resp, r["comparison_type"])
            gt = r["ranking"].strip()
            ok = (pred == gt)
            if pred == "Unknown":
                unknown_cnt += 1
            pair_correct += int(ok)
            groups[gid].append(ok)
            raw_records.append({
                "id": r["id"],
                "comparison_type": r.get("comparison_type"),
                "gt": gt,
                "pred": pred,
                "ok": ok,
                "response": resp,
            })

        strict_correct = sum(1 for oks in groups.values() if all(oks))
        n_groups = len(groups)
        total_correct_groups += strict_correct
        total_groups_all += n_groups

        results[split_name] = {
            "num_groups": n_groups,
            "num_pairs": len(rows),
            "strict_correct": strict_correct,
            "strict_acc": strict_correct / n_groups if n_groups else 0.0,
            "pair_correct": pair_correct,
            "pair_acc": pair_correct / len(rows) if rows else 0.0,
            "unknown_count": unknown_cnt,
        }
        (out_dir / f"editreward_bench_{split_name}_raw.json").write_text(
            json.dumps(raw_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    results["overall_strict_correct"] = total_correct_groups
    results["overall_strict_total"] = total_groups_all
    results["overall_strict_acc"] = total_correct_groups / total_groups_all if total_groups_all else 0.0
    return results


def run_valid_1000(model, processor, valid_json: str, batch_size: int, max_new_tokens: int, device: str, min_pixels: int, max_pixels: int, out_dir: Path, limit_rows: int | None = None):
    """Evaluate the base judge on 1,000 pairs with a randomized left/right swap.

    ``left_bias_rate`` is ``pred_left / (pred_left + pred_right)`` over
    non-unknown predictions.  The 50/50 random swap means a position-agnostic
    judge should sit near 50%; the local base model is reported at 67.0%.
    """
    rows = json.loads(Path(valid_json).read_text(encoding="utf-8"))
    if limit_rows is not None:
        rows = rows[:limit_rows]
    tmpl = load_template("image_edition/pairwise_3pair.txt")
    rng = random.Random(42)
    swaps = [rng.random() < 0.5 for _ in rows]

    specs = []
    for r, swap in zip(rows, swaps):
        left_p = r["path2"] if swap else r["path1"]
        right_p = r["path1"] if swap else r["path2"]
        p = tmpl.replace("<source_prompt>", "").replace("<target_prompt>", "")
        p = p.replace("<instruct_prompt>", r["prompt"]).replace("<comparison_type>", "AvsB")
        specs.append((p, [
            ("<source_image>", r["path_src"]),
            ("<left_output_image>", left_p),
            ("<right_output_image>", right_p),
        ]))

    responses = generate_batched_lazy(
        model, processor, specs, min_pixels=min_pixels, max_pixels=max_pixels,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
        device=device, desc=f"Base valid_1000 ({len(rows)} pairs)",
    )
    correct = 0
    unknown = 0
    pred_left = 0
    pred_right = 0
    for swap, resp in zip(swaps, responses):
        pred = parse_multi_pair_response(resp, "AvsB")
        gt = "B>A" if swap else "A>B"
        if pred == "A>B":
            pred_left += 1
        elif pred == "B>A":
            pred_right += 1
        else:
            unknown += 1
        correct += int(pred == gt)

    return {
        "total_pairs": len(rows),
        "correct": correct,
        "acc": correct / len(rows) if rows else 0.0,
        "unknown_count": unknown,
        "pred_left_count": pred_left,
        "pred_right_count": pred_right,
        "left_bias_rate": pred_left / max(1, pred_left + pred_right),
    }


def _img_hash(pil_img: Image.Image) -> str:
    thumb = pil_img.convert("RGB").resize((16, 16))
    return hashlib.md5(thumb.tobytes()).hexdigest()


def run_genai_bench(model, processor, batch_size: int, max_new_tokens: int, device: str, min_pixels: int, max_pixels: int, out_dir: Path, limit_rows: int | None = None):
    ds = load_dataset("TIGER-Lab/GenAI-Bench", "image_edition")
    tmpl = load_template("image_edition/pairwise.txt")

    def row_key(r):
        return (
            r["source_prompt"], r["target_prompt"], r["instruct_prompt"],
            r["left_model"], r["right_model"],
            _img_hash(r["source_image"]), _img_hash(r["left_output_image"]), _img_hash(r["right_output_image"]),
        )

    split_keys = {}
    unique_keys = []
    key_to_row = {}
    for split in ["test", "test_v1"]:
        d = ds[split]
        n = len(d) if limit_rows is None else min(limit_rows, len(d))
        keys_s = []
        for idx in range(n):
            r = d[idx]
            k = row_key(r)
            keys_s.append((k, r["vote_type"]))
            if k not in key_to_row:
                key_to_row[k] = r
                unique_keys.append(k)
        split_keys[split] = keys_s

    specs = []
    for k in unique_keys:
        r = key_to_row[k]
        p = tmpl.replace("<source_prompt>", r.get("source_prompt", "") or "")
        p = p.replace("<target_prompt>", r.get("target_prompt", "") or "")
        p = p.replace("<instruct_prompt>", r["instruct_prompt"])
        specs.append((p, [
            ("<source_image>", r["source_image"]),
            ("<left_output_image>", r["left_output_image"]),
            ("<right_output_image>", r["right_output_image"]),
        ]))

    responses = generate_batched_lazy(
        model, processor, specs, min_pixels=min_pixels, max_pixels=max_pixels,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
        device=device, desc=f"Base GenAI-Bench ({len(unique_keys)} unique pairs)",
    )
    key_to_pred = {}
    for k, resp in zip(unique_keys, responses):
        lbl, cls3 = parse_genai_response(resp)
        key_to_pred[k] = (lbl, cls3, resp)

    out = {}
    for split in ["test", "test_v1"]:
        items_s = split_keys[split]
        c3 = 0
        c4 = 0
        nt_c = 0
        nt_tot = 0
        unk = 0
        for k, vt in items_s:
            lbl, cls3, _ = key_to_pred[k]
            gt3 = 1 if vt == "leftvote" else (-1 if vt == "rightvote" else 0)
            gt4 = {"leftvote": "A>B", "rightvote": "B>A", "tievote": "A=B=Good", "bothbad_vote": "A=B=Bad"}.get(vt, "A=B")
            if cls3 is None:
                unk += 1
            else:
                if cls3 == gt3:
                    c3 += 1
                if lbl == gt4:
                    c4 += 1
            if gt3 != 0:
                nt_tot += 1
                if cls3 == gt3:
                    nt_c += 1
        out[split] = {
            "total_pairs": len(items_s),
            "non_tie_pairs": nt_tot,
            "acc_with_ties": c3 / len(items_s) if items_s else 0.0,
            "acc_4class": c4 / len(items_s) if items_s else 0.0,
            "acc_without_ties": nt_c / nt_tot if nt_tot else 0.0,
            "unknown_count": unk,
        }
    return out


def run_imagenhub(model, processor, imagenhub_json: str, batch_size: int, max_new_tokens: int, device: str, min_pixels: int, max_pixels: int, out_dir: Path, limit_rows: int | None = None):
    rows = json.loads(Path(imagenhub_json).read_text(encoding="utf-8"))
    if limit_rows is not None:
        rows = rows[:limit_rows]
    tmpl = load_template("image_edition/viescore.txt")
    specs = []
    for r in rows:
        p = tmpl.replace("<source_prompt>", "").replace("<target_prompt>", "")
        p = p.replace("<instruct_prompt>", r["instruction"])
        specs.append((p, [
            ("<source_image>", r["input_path"]),
            ("<output_image>", r["output_path"]),
        ]))

    responses = generate_batched_lazy(
        model, processor, specs, min_pixels=min_pixels, max_pixels=max_pixels,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
        device=device, desc=f"Base ImagenHub VIEScore ({len(rows)} imgs)",
    )

    parsed_overall = []
    parsed_mean = []
    fail_cnt = 0
    raw_records = []
    for r, resp in zip(rows, responses):
        s4, ov, mn = parse_viescore_response(resp)
        if ov is None:
            fail_cnt += 1
            ov = 5.0
            mn = 5.0
        parsed_overall.append(ov)
        parsed_mean.append(mn)
        raw_records.append({
            "filename": r["filename"],
            "model": r["model"],
            "gt": float(r["score"]),
            "scores_4": s4,
            "vie_overall": ov,
            "mean_score": mn,
            "response": resp,
        })
    (out_dir / "imagenhub_raw.json").write_text(
        json.dumps(raw_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def compute_spearman_suite(preds):
        by_model = defaultdict(list)
        by_prompt = defaultdict(list)
        for r, pred in zip(rows, preds):
            gt = float(r["score"])
            by_model[r["model"]].append((gt, float(pred)))
            by_prompt[r["filename"]].append((gt, float(pred)))
        per_model_r = {}
        for m, lst in by_model.items():
            rv, _ = spearmanr([x[1] for x in lst], [x[0] for x in lst])
            per_model_r[m] = 0.0 if np.isnan(rv) else float(rv)
        mean_r = float(np.mean(list(per_model_r.values())))
        v1_r = float((math.exp(2 * mean_r) - 1) / (math.exp(2 * mean_r) + 1))

        all_gt, all_zp = [], []
        per_prompt_rs = []
        for uid, lst in by_prompt.items():
            gt_l = [x[0] for x in lst]
            pr_l = [x[1] for x in lst]
            rp, _ = spearmanr(pr_l, gt_l)
            if not np.isnan(rp):
                per_prompt_rs.append(float(rp))
            mu, sd = float(np.mean(pr_l)), float(np.std(pr_l))
            z_l = [(x - mu) / sd if sd > 1e-6 else 0.0 for x in pr_l]
            all_gt.extend(gt_l)
            all_zp.extend(z_l)
        return {
            "eval_bench_v1_spearman": v1_r,
            "mean_per_model_spearman": mean_r,
            "v2_avg_per_prompt_spearman": float(np.mean(per_prompt_rs)) if per_prompt_rs else 0.0,
            "v2_global_zscore_spearman": float(spearmanr(all_zp, all_gt)[0]) if len(all_gt) > 2 else 0.0,
            "global_raw_spearman": float(spearmanr(preds, [float(r["score"]) for r in rows])[0]) if len(rows) > 2 else 0.0,
            "per_model_spearman": per_model_r,
        }

    return {
        "total_images": len(rows),
        "parse_fail_count": fail_cnt,
        "viescore_overall": compute_spearman_suite(parsed_overall),
        "mean4_score": compute_spearman_suite(parsed_mean),
    }


def build_aurora_pairs(aurora_dir: str):
    aurora_root = Path(aurora_dir)
    rows = json.loads((aurora_root / "aurora_human_ratings.json").read_text(encoding="utf-8"))

    def resolve_path(rel_p: str) -> str:
        p1 = aurora_root / rel_p
        if p1.is_file():
            return str(p1)
        if rel_p.startswith("human_ratings/"):
            p2 = aurora_root / rel_p[len("human_ratings/"):]
            if p2.is_file():
                return str(p2)
        raise FileNotFoundError(f"AURORA image not found: {rel_p}")

    by_prompt = defaultdict(list)
    for r in rows:
        by_prompt[(r["input"], r["prompt"])].append({
            "input": resolve_path(r["input"]),
            "gen": resolve_path(r["gen"]),
            "prompt": r["prompt"],
            "score": float(r["score"]),
            "model": r["model"],
        })

    pairs = []
    for key in sorted(by_prompt.keys()):
        group = by_prompt[key]
        for a, b in combinations(group, 2):
            gt = 1 if a["score"] > b["score"] else (-1 if a["score"] < b["score"] else 0)
            pairs.append({
                "src": a["input"],
                "left": a["gen"],
                "right": b["gen"],
                "prompt": a["prompt"],
                "gt": gt,
                "model_a": a["model"],
                "model_b": b["model"],
            })
    return pairs


def run_aurora_shard(model, processor, aurora_dir: str, shard_idx: int, num_shards: int, batch_size: int, max_new_tokens: int, device: str, min_pixels: int, max_pixels: int, out_dir: Path, limit_rows: int | None = None):
    pairs = build_aurora_pairs(aurora_dir)
    n = len(pairs)
    chunk_size = (n + num_shards - 1) // num_shards
    start = shard_idx * chunk_size
    end = min(n, start + chunk_size)
    sub = pairs[start:end]
    if limit_rows is not None:
        sub = sub[:limit_rows]

    tmpl = load_template("image_edition_aurora/pairwise_aurora.txt")
    specs = []
    for item in sub:
        p = tmpl.replace("<instruct_prompt>", item["prompt"])
        specs.append((p, [
            ("<source_image>", item["src"]),
            ("<left_output_image>", item["left"]),
            ("<right_output_image>", item["right"]),
        ]))

    responses = generate_batched_lazy(
        model, processor, specs, min_pixels=min_pixels, max_pixels=max_pixels,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
        device=device, desc=f"Base AURORA shard {shard_idx}/{num_shards} ({len(sub)} pairs)",
    )

    c_ties = 0
    c_noties = 0
    n_noties = 0
    unk = 0
    for item, resp in zip(sub, responses):
        pred_str = parse_2pair_response(resp)
        pred_cls = {"A>B": 1, "B>A": -1, "A=B": 0}.get(pred_str, None)
        gt = item["gt"]
        if pred_cls is None:
            unk += 1
        elif pred_cls == gt:
            c_ties += 1
        if gt != 0:
            n_noties += 1
            if pred_cls == gt:
                c_noties += 1

    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "start": start,
        "end": end,
        "total_pairs": len(sub),
        "non_tie_pairs": n_noties,
        "correct_with_ties": c_ties,
        "correct_without_ties": c_noties,
        "unknown_count": unk,
        "acc_with_ties": c_ties / len(sub) if sub else 0.0,
        "acc_without_ties": c_noties / n_noties if n_noties else 0.0,
    }
    (out_dir / f"aurora_shard_{shard_idx}_of_{num_shards}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Zero-shot Qwen3-VL-4B judge baseline on EditReward-Bench + external benchmarks.")
    # Override with --model_path or $PIXRM_BASE_MODEL; the default is a placeholder.
    parser.add_argument("--model_path", default=os.environ.get("PIXRM_BASE_MODEL", "/path/to/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--out_dir", default="runs/base_qwen3_vl_4b_eval")
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--bench_dir", default="data/EditReward-Bench")
    parser.add_argument("--valid_json", default="data/pairs4b/valid_1000.json")
    parser.add_argument("--aurora_dir", default="data/ext_bench/aurora")
    parser.add_argument("--imagenhub_json", default="data/ext_bench/imagenhub_tie/imagenhub_tie.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda"
    model, processor = load_base_model(args.model_path, device=device)

    er_res = run_editreward_bench(model, processor, args.bench_dir, args.batch_size, args.max_new_tokens, device, 200704, 200704, out_dir)
    ga_res = run_genai_bench(model, processor, args.batch_size, args.max_new_tokens, device, 200704, 200704, out_dir)
    au_res = run_aurora_shard(model, processor, args.aurora_dir, 0, 1, args.batch_size, args.max_new_tokens, device, 200704, 200704, out_dir)
    ih_res = run_imagenhub(model, processor, args.imagenhub_json, args.batch_size, args.max_new_tokens, device, 200704, 200704, out_dir)
    v_res = run_valid_1000(model, processor, args.valid_json, args.batch_size, args.max_new_tokens, device, 200704, 200704, out_dir)

    unified = {
        "model": args.model_path,
        "eval_mode": "zero_shot_vlm_judge_official_templates",
        "elapsed_sec": round(time.time() - t0, 1),
        "editreward_bench": er_res,
        "genai_bench": ga_res,
        "aurora_bench": au_res,
        "imagenhub": ih_res,
        "valid_1000": v_res,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(json.dumps(unified, indent=2))


if __name__ == "__main__":
    main()
