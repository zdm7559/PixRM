"""Unified 3-benchmark evaluator for baseline VLMs and specialized image-editing Reward Models.

Evaluates models on the exact same 3 benchmarks and metrics as PixRM:
1. EditReward-Bench (data/EditReward-Bench: 2pair=133, 3pair=150, 4pair=148; 431 groups)
2. GenAI-Bench (TIGER-Lab/GenAI-Bench image_edition: test=983, test_v1=919)
3. AURORA-Bench (data/ext_bench/aurora: 2,000 images -> 4,000 pairs)

Supported backends (--backend):
- hf_chat      : Qwen3-VL-4B-Thinking, Qwen3.5-9B, gemma-4-E4B-it, gemma-4-12B-it
- internvl     : InternVL3_5-4B (trust_remote_code + dynamic_preprocess + batch_chat)
- editscore    : EditScore-Qwen3-VL-4B-Instruct (PEFT LoRA + official 0-25 SC/PQ pointwise scoring)
- unifiedreward: UnifiedReward-2.0-qwen35-9b (Qwen3.5-9B RM, enable_thinking=False)
"""
import argparse
import fcntl
import gc
import glob
import hashlib
import inspect
import io
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from datasets import load_dataset
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm

from PixRM.evaluate.calc_accuracy import (
    calc_accuracy_with_ties,
    calc_accuracy_with_ties_for_editreward_bench as calc_accuracy_with_ties_for_edit_reward_bench,
    calc_accuracy_without_ties,
)

TEMPLATE_DIR = Path("PixRM/evaluate/templates")

# ---- Official VectorSpaceLab/EditScore & UnifiedReward-Edit 0-25 SC/PQ prompts ----
EDITSCORE_CONTEXT = """You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules.
All the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.

IMPORTANT: You will have to give your output in this way (Keep your reasoning concise and short.):
{
"reasoning" : "...",
"score" : [...]
}
"""

EDITSCORE_TWO_IMG_RULE = """RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how successfully the editing instruction has been executed in the second image.

Note that sometimes the two images might look identical due to the failure of image edit.
"""

EDITSCORE_SC_RULE_25 = """
From scale 0 to 25: 
A score from 0 to 25 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 25 indicates that the scene in the edited image follow the editing instruction text perfectly.)
A second score from 0 to 25 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 25 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)
Put the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.

Editing instruction: <instruction>
"""

EDITSCORE_PQ_RULE_25 = """RULES:

The image is an AI-generated image.
The objective is to evaluate how successfully the image has been generated.

From scale 0 to 25: 
A score from 0 to 25 will be given based on image naturalness. 
(
    0 indicates that the scene in the image does not look natural at all or give a unnatural feeling such as wrong sense of distance, or wrong shadow, or wrong lighting. 
    25 indicates that the image looks natural.
)
A second score from 0 to 25 will rate the image artifacts. 
(
    0 indicates that the image contains a large portion of distortion, or watermark, or scratches, or blurred faces, or unusual body parts, or subjects not harmonized. 
    25 indicates the image has no artifacts.
)
Put the score in a list such that output score = [naturalness, artifacts]
"""

EDITSCORE_SC_PROMPT = "\n".join([EDITSCORE_CONTEXT, EDITSCORE_TWO_IMG_RULE, EDITSCORE_SC_RULE_25])
EDITSCORE_PQ_PROMPT = "\n".join([EDITSCORE_CONTEXT, EDITSCORE_PQ_RULE_25])


def load_template(rel_path: str) -> str:
    return (TEMPLATE_DIR / rel_path).read_text(encoding="utf-8")


def decode_pil(img_field, max_side: int | None = None) -> Image.Image:
    if isinstance(img_field, Image.Image):
        img = img_field.convert("RGB")
    elif isinstance(img_field, dict) and "bytes" in img_field:
        img = Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    elif isinstance(img_field, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img_field)).convert("RGB")
    else:
        img = Image.open(img_field).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.BICUBIC)
    return img


def strip_thinking(text: str) -> str:
    """Remove thinking traces (<think>...</think> or Gemma4 <|thought|>...<|thought|>) before verdict parsing."""
    # Qwen3-Thinking / Qwen3.5 style: everything up to last </think>
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    # Gemma 4 style: <|thought|>...<|thought|> or <thought>...</thought>
    text = re.sub(r"<\|?thought\|?>.*?</?\|?thought\|?>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


# ---- Response parsers (exact match with PixRM base evaluation) ----

def parse_2pair_response(response: str) -> str:
    response = strip_thinking(response)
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
            if "A>B" in raw or "LEFT>RIGHT" in raw or "IMAGE1>IMAGE2" in raw:
                return "A>B"
            if "B>A" in raw or "RIGHT>LEFT" in raw or "IMAGE2>IMAGE1" in raw:
                return "B>A"
            if "A=B" in raw or "A==B" in raw or "TIE" in raw or "EQUAL" in raw:
                return "A=B"
    better_match = re.search(r"\b(?:Model\s+)?([ABab])\s+is\s+better", response, re.IGNORECASE)
    if better_match:
        letter = better_match.group(1).upper()
        return f"{letter}>{'B' if letter == 'A' else 'A'}"
    if re.search(r"image\s*1\s+is\s+better|edited\s+image\s*1\s+is\s+better|left\s+(?:image\s+)?is\s+better", response, re.IGNORECASE):
        return "A>B"
    if re.search(r"image\s*2\s+is\s+better|edited\s+image\s*2\s+is\s+better|right\s+(?:image\s+)?is\s+better", response, re.IGNORECASE):
        return "B>A"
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
    cleaned = strip_thinking(response)
    matches = list(re.finditer(r"\[\[([^\]]+)\]\]", cleaned, re.IGNORECASE))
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
    v2 = parse_2pair_response(cleaned)
    if v2 == "A>B":
        return "A>B", 1
    if v2 == "B>A":
        return "B>A", -1
    if v2 == "A=B":
        return "A=B", 0
    return "Unknown", None


def parse_multi_pair_response(response: str, comparison_type: str) -> str:
    response = strip_thinking(response)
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


def parse_score_list(response: str, expected_len: int, score_max: float) -> list[float] | None:
    """Parse JSON or regex score list [s1, s2, ...] from EditScore output."""
    cleaned = strip_thinking(response)
    scores = None
    json_blocks = re.findall(r"\{[^{}]*\"score\"[^{}]*\}", cleaned, re.DOTALL | re.IGNORECASE)
    for blk in reversed(json_blocks):
        try:
            obj = json.loads(blk)
            if isinstance(obj.get("score"), list) and len(obj["score"]) >= expected_len:
                scores = [float(x) for x in obj["score"][:expected_len]]
                break
        except Exception:
            pass
    if scores is None:
        num_pat = r"([0-9]+(?:\.[0-9]+)?)"
        list_pat = r"\s*,\s*".join([num_pat] * expected_len)
        m = re.search(r"\"?score\"?\s*:\s*\[\s*" + list_pat, cleaned, re.IGNORECASE)
        if m:
            scores = [float(m.group(i)) for i in range(1, expected_len + 1)]
    if scores is None:
        return None
    return [max(0.0, min(score_max, x)) for x in scores]


# ---- Inference Backends ----

class BaseBackend:
    def generate_interleaved(
        self,
        specs: list[tuple[str, list[tuple[str, object]]]],
        batch_size: int,
        max_new_tokens: int,
        desc: str,
    ) -> list[str]:
        raise NotImplementedError


class HFChatBackend(BaseBackend):
    """Supports Qwen3-VL-Thinking, Qwen3.5-9B, gemma-4-E4B-it, gemma-4-12B-it, UnifiedReward-2.0, EditScore."""

    def __init__(
        self,
        model_path: str,
        lora_path: str | None = None,
        enable_thinking: bool = False,
        min_pixels: int = 200704,
        max_pixels: int = 200704,
        max_side: int | None = None,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
    ):
        import transformers
        from transformers import AutoConfig, AutoProcessor

        self.enable_thinking = enable_thinking
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_side = max_side
        self.repetition_penalty = repetition_penalty
        self.temperature = temperature

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model_type = getattr(cfg, "model_type", "")
        self.model_type = model_type

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "size"):
            sz = self.processor.image_processor.size
            if isinstance(sz, dict) and "shortest_edge" in sz and "longest_edge" in sz:
                self.processor.image_processor.size = {
                    "shortest_edge": min_pixels,
                    "longest_edge": max_pixels,
                }
        # For Gemma 4 (variable resolution), cap PIL side to 512px if not overridden
        if "gemma4" in model_type and self.max_side is None:
            self.max_side = 512

        # Choose attn_implementation safely
        attn_impl = "sdpa"
        if model_type == "qwen3_vl":
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
            except Exception:
                attn_impl = "sdpa"

        load_kwargs = dict(
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        if torch.cuda.device_count() == 2:
            # Leave ~15 GiB headroom on GPU 0 for vision encoder + prefill activations (9+20=29 GiB fits 23 GB Gemma-4-12B too)
            load_kwargs["max_memory"] = {0: "9GiB", 1: "20GiB"}
        # transformers 5.x prefers `dtype`, 4.x uses `torch_dtype`
        tf_major = int(transformers.__version__.split(".")[0])
        if tf_major >= 5:
            load_kwargs["dtype"] = load_kwargs.pop("torch_dtype")

        if "gemma4" in model_type and hasattr(transformers, "AutoModelForMultimodalLM"):
            model_cls = transformers.AutoModelForMultimodalLM
        elif model_type == "qwen3_vl" and hasattr(transformers, "Qwen3VLForConditionalGeneration"):
            model_cls = transformers.Qwen3VLForConditionalGeneration
        elif hasattr(transformers, "AutoModelForImageTextToText"):
            model_cls = transformers.AutoModelForImageTextToText
        else:
            model_cls = transformers.AutoModelForVision2Seq

        print(f"[HFChatBackend] Loading {model_path} ({model_type}) via {model_cls.__name__} (attn={attn_impl}, thinking={enable_thinking})", flush=True)
        model = model_cls.from_pretrained(model_path, **load_kwargs)
        if lora_path:
            from peft import PeftModel
            print(f"[HFChatBackend] Merging PEFT LoRA from {lora_path} ...", flush=True)
            model = PeftModel.from_pretrained(model, lora_path)
            model = model.merge_and_unload()
        self.model = model.eval()
        self.first_device = next(self.model.parameters()).device

        # Check if apply_chat_template accepts enable_thinking
        sig = inspect.signature(self.processor.apply_chat_template)
        self._accepts_enable_thinking = (
            "enable_thinking" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )

    def _build_msg(self, prompt_text: str, image_placeholders: list[tuple[str, object]]):
        content = []
        remaining = prompt_text
        for placeholder, img_src in image_placeholders:
            if placeholder in remaining:
                parts = remaining.split(placeholder, 1)
                if parts[0]:
                    content.append({"type": "text", "text": parts[0]})
                img_item = {"type": "image", "image": decode_pil(img_src, max_side=self.max_side)}
                if "qwen" in self.model_type:
                    img_item["min_pixels"] = self.min_pixels
                    img_item["max_pixels"] = self.max_pixels
                content.append(img_item)
                remaining = parts[1]
            else:
                img_item = {"type": "image", "image": decode_pil(img_src, max_side=self.max_side)}
                if "qwen" in self.model_type:
                    img_item["min_pixels"] = self.min_pixels
                    img_item["max_pixels"] = self.max_pixels
                content.append(img_item)
        if remaining:
            content.append({"type": "text", "text": remaining})
        return [{"role": "user", "content": content}]

    @torch.inference_mode()
    def _generate_chunk(self, chunk, max_new_tokens: int) -> list[str]:
        msgs = [self._build_msg(p_text, img_phs) for p_text, img_phs in chunk]
        tpl_kwargs = dict(
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if self._accepts_enable_thinking and ("qwen3_5" in self.model_type or "gemma4" in self.model_type):
            tpl_kwargs["enable_thinking"] = self.enable_thinking
        if "gemma4" in self.model_type or "qwen3_5" in self.model_type:
            tpl_kwargs["processor_kwargs"] = {"padding": True}
        else:
            tpl_kwargs["padding"] = True
        inputs = self.processor.apply_chat_template(msgs, **tpl_kwargs)
        inputs = {
            k: v.to(self.first_device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        in_len = inputs["input_ids"].shape[1]
        gen_kwargs = dict(max_new_tokens=max_new_tokens, use_cache=True)
        if self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=0.95)
        else:
            gen_kwargs["do_sample"] = False
        if self.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = self.repetition_penalty
        gen_ids = self.model.generate(**inputs, **gen_kwargs)
        trimmed = gen_ids[:, in_len:].cpu()
        del inputs, gen_ids
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)

    @torch.inference_mode()
    def _generate_with_oom_fallback(self, chunk, max_new_tokens: int) -> list[str]:
        try:
            return self._generate_chunk(chunk, max_new_tokens)
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            gc.collect()
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            mid = len(chunk) // 2
            print(f"\n[OOM fallback] splitting batch {len(chunk)} -> {mid} + {len(chunk) - mid}", flush=True)
            return (
                self._generate_with_oom_fallback(chunk[:mid], max_new_tokens)
                + self._generate_with_oom_fallback(chunk[mid:], max_new_tokens)
            )

    @torch.inference_mode()
    def generate_interleaved(self, specs, batch_size: int, max_new_tokens: int, desc: str) -> list[str]:
        outputs_text = []
        for i in tqdm(range(0, len(specs), batch_size), desc=desc, mininterval=5.0):
            chunk = specs[i : i + batch_size]
            outputs_text.extend(self._generate_with_oom_fallback(chunk, max_new_tokens))
        return outputs_text


class InternVLBackend(BaseBackend):
    """Adapter for InternVL3_5-4B using official 448x448 tiling + batch_chat."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, model_path: str, input_size: int = 448):
        from transformers import AutoModel, AutoTokenizer

        self.input_size = input_size
        self.transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
        ])
        print(f"[InternVLBackend] Loading {model_path} ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
        ).eval().cuda()

    @torch.inference_mode()
    def generate_interleaved(self, specs, batch_size: int, max_new_tokens: int, desc: str) -> list[str]:
        outputs_text = []
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)
        for i in tqdm(range(0, len(specs), batch_size), desc=desc, mininterval=5.0):
            chunk = specs[i : i + batch_size]
            questions = []
            pixel_tensors = []
            num_patches_list = []
            for p_text, img_phs in chunk:
                q = p_text
                for placeholder, img_src in img_phs:
                    if placeholder in q:
                        q = q.replace(placeholder, "<image>", 1)
                    else:
                        q = "<image>\n" + q
                    pil_img = decode_pil(img_src)
                    pixel_tensors.append(self.transform(pil_img))
                questions.append(q)
                num_patches_list.append(len(img_phs))
            pixel_values = torch.stack(pixel_tensors, dim=0).to(dtype=torch.bfloat16, device="cuda")
            responses = self.model.batch_chat(
                self.tokenizer,
                pixel_values,
                num_patches_list=num_patches_list,
                questions=questions,
                generation_config=gen_cfg,
            )
            outputs_text.extend(responses)
        return outputs_text


class VLLMBackend(BaseBackend):
    """High-throughput continuous-batching vLLM backend (SHEIN env, vLLM 0.11.2) for Qwen3-VL & InternVL3.5."""

    def __init__(
        self,
        model_path: str,
        lora_path: str | None = None,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.80,
        max_num_seqs: int = 32,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
    ):
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.model_type = getattr(cfg, "model_type", "")
        self.repetition_penalty = repetition_penalty
        self.temperature = temperature
        self.lora_request = LoRARequest("adapter", 1, lora_path) if lora_path else None

        llm_kwargs = dict(
            model=model_path,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            limit_mm_per_prompt={"image": 3},
            enable_prefix_caching=True,
        )
        if lora_path:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = 64
        if "qwen3_vl" in self.model_type:
            llm_kwargs["mm_processor_kwargs"] = {
                "min_pixels": 200704,
                "max_pixels": 200704,
            }
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        else:
            llm_kwargs["mm_processor_kwargs"] = {"max_dynamic_patch": 1}
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        print(f"[VLLMBackend] Loading {model_path} ({self.model_type}, lora={bool(lora_path)}, max_num_seqs={max_num_seqs}) ...", flush=True)
        self.llm = LLM(**llm_kwargs)

    def _build_vllm_item(self, prompt_text: str, image_placeholders: list[tuple[str, object]]):
        if "qwen3_vl" in self.model_type:
            content = []
            images = []
            remaining = prompt_text
            for placeholder, img_src in image_placeholders:
                pil_img = decode_pil(img_src)
                images.append(pil_img)
                if placeholder in remaining:
                    parts = remaining.split(placeholder, 1)
                    if parts[0]:
                        content.append({"type": "text", "text": parts[0]})
                    content.append({"type": "image"})
                    remaining = parts[1]
                else:
                    content.append({"type": "image"})
            if remaining:
                content.append({"type": "text", "text": remaining})
            prompt_str = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return {"prompt": prompt_str, "multi_modal_data": {"image": images}}
        else:
            # InternVL3.5: resize to 448x448 and replace placeholders with <image>
            q = prompt_text
            images = []
            for placeholder, img_src in image_placeholders:
                pil_img = decode_pil(img_src, max_side=448)
                images.append(pil_img)
                if placeholder in q:
                    q = q.replace(placeholder, "<image>", 1)
                else:
                    q = "<image>\n" + q
            prompt_str = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return {"prompt": prompt_str, "multi_modal_data": {"image": images}}

    def generate_interleaved(self, specs, batch_size: int, max_new_tokens: int, desc: str) -> list[str]:
        from vllm import SamplingParams

        sp_kwargs = dict(max_tokens=max_new_tokens, temperature=self.temperature)
        if self.temperature > 0:
            sp_kwargs["top_p"] = 0.95
        if self.repetition_penalty != 1.0:
            sp_kwargs["repetition_penalty"] = self.repetition_penalty
        sampling_params = SamplingParams(**sp_kwargs)

        # Chunk specs into large windows (e.g. 256) to keep PIL RAM tiny while saturating vLLM continuous batching
        chunk_sz = max(batch_size, 128)
        outputs_text = []
        for i in tqdm(range(0, len(specs), chunk_sz), desc=desc, mininterval=5.0):
            chunk = specs[i : i + chunk_sz]
            vllm_inputs = [self._build_vllm_item(p_text, img_phs) for p_text, img_phs in chunk]
            outs = self.llm.generate(
                vllm_inputs,
                sampling_params=sampling_params,
                lora_request=self.lora_request,
                use_tqdm=True,
            )
            outputs_text.extend([o.outputs[0].text for o in outs])
        return outputs_text


# ---- Pointwise Scorer Wrapper (for EditScore 0-25 SC/PQ & UnifiedReward-Edit pointwise) ----

def score_items_editscore_0_25(
    backend: BaseBackend,
    items: list[tuple[object, object, str]],
    batch_size: int,
    max_new_tokens: int,
    desc: str,
) -> tuple[list[float], int]:
    """Score unique (src_img, edited_img, instruction) items with official EditScore 0-25 SC + PQ prompts."""
    sc_specs = []
    pq_specs = []
    for src_img, cand_img, inst in items:
        sc_text = EDITSCORE_SC_PROMPT.replace("<instruction>", inst)
        sc_specs.append((sc_text, [("__PREPEND_1__", src_img), ("__PREPEND_2__", cand_img)]))
        pq_specs.append((EDITSCORE_PQ_PROMPT, [("__PREPEND_1__", cand_img)]))

    sc_resps = backend.generate_interleaved(sc_specs, batch_size=batch_size, max_new_tokens=max_new_tokens, desc=f"{desc} [SC]")
    pq_resps = backend.generate_interleaved(pq_specs, batch_size=batch_size, max_new_tokens=max_new_tokens, desc=f"{desc} [PQ]")
    if len(items) <= 4:
        print(f"  [PREVIEW {desc}] SC[0]={sc_resps[0][:240]!r} | PQ[0]={pq_resps[0][:240]!r}", flush=True)

    scores = []
    fail_cnt = 0
    for sc_r, pq_r in zip(sc_resps, pq_resps):
        sc_list = parse_score_list(sc_r, expected_len=2, score_max=25.0)
        pq_list = parse_score_list(pq_r, expected_len=2, score_max=25.0)
        if sc_list is None or pq_list is None:
            fail_cnt += 1
            scores.append(5.0)
            continue
        sc_s = min(sc_list) / 2.5
        pq_s = min(pq_list) / 2.5
        scores.append(math.sqrt(sc_s * pq_s))
    return scores, fail_cnt


# ---- Helpers for benchmark datasets ----

def _img_hash(pil_img: Image.Image) -> str:
    thumb = pil_img.convert("RGB").resize((16, 16))
    return hashlib.md5(thumb.tobytes()).hexdigest()


def parse_comp_letters(comp_type: str) -> tuple[str, str]:
    c = comp_type.replace("vs", "v")
    parts = c.split("v")
    return parts[0].strip(), parts[1].strip()


def parse_pair_gt_int(ranking: str, left_letter: str, right_letter: str) -> int:
    r = ranking.strip()
    if "=" in r:
        return 0
    if ">" in r:
        hi, lo = [x.strip() for x in r.split(">")]
        return 1 if (hi == left_letter and lo == right_letter) else -1
    if "<" in r:
        lo, hi = [x.strip() for x in r.split("<")]
        return 1 if (hi == left_letter and lo == right_letter) else -1
    raise ValueError(f"Cannot parse ranking '{ranking}'")


def load_aurora_items_and_pairs(aurora_dir: str):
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

    resolved_rows = []
    by_prompt = defaultdict(list)
    for idx, r in enumerate(rows):
        entry = {
            "idx": idx,
            "input": resolve_path(r["input"]),
            "gen": resolve_path(r["gen"]),
            "prompt": r["prompt"],
            "score": float(r["score"]),
            "model": r["model"],
        }
        resolved_rows.append(entry)
        by_prompt[(r["input"], r["prompt"])].append(entry)

    pairs = []
    for key in sorted(by_prompt.keys()):
        group = by_prompt[key]
        for a, b in combinations(group, 2):
            gt = 1 if a["score"] > b["score"] else (-1 if a["score"] < b["score"] else 0)
            pairs.append({
                "idx_a": a["idx"],
                "idx_b": b["idx"],
                "src": a["input"],
                "left": a["gen"],
                "right": b["gen"],
                "prompt": a["prompt"],
                "gt": gt,
            })
    return resolved_rows, pairs


def save_summary_atomic(out_path: Path, meta: dict, bench_updates: dict) -> dict:
    """Atomically merge benchmark results into one clean eval_summary.json across cooperating GPUs."""
    with open(os.path.join(tempfile.gettempdir(), "pixrm_summary.lock"), "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        merged = {}
        if out_path.exists():
            try:
                merged = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:
                merged = {}
        merged.update(meta)
        merged.update(bench_updates)
        # Keep canonical key order
        ordered = {}
        for k in ["name", "model_path", "lora_path", "backend", "eval_mode", "enable_thinking", "limit", "elapsed_sec",
                  "editreward_bench", "genai_bench", "aurora_bench"]:
            if k in merged:
                ordered[k] = merged[k]
        for k, v in merged.items():
            if k not in ordered:
                ordered[k] = v
        out_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
        return ordered


# ---- Full 3-Benchmark Runner: Pairwise Judge Mode ----

def eval_3bench_pairwise_judge(
    backend: BaseBackend,
    bench_dir: str,
    aurora_dir: str,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None = None,
    benchmarks: set[str] | None = None,
    on_bench_done=None,
) -> dict:
    run_set = benchmarks or {"editreward", "genai", "aurora"}
    results = {}

    # 1. EditReward-Bench
    if "editreward" in run_set:
        er = {}
        tot_c, tot_g = 0, 0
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
            if limit is not None:
                rows = rows[:limit]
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
            resps = backend.generate_interleaved(specs, batch_size, max_new_tokens, f"EditReward-Bench {split_name}")
            groups = defaultdict(list)
            pair_ok = unk = 0
            sample_preview = []
            for r, resp in zip(rows, resps):
                gid = r["id"].split("_")[0] if "_" in r["id"] else r["id"]
                pred = parse_2pair_response(resp) if split_name == "2pair" else parse_multi_pair_response(resp, r["comparison_type"])
                gt = r["ranking"].strip()
                ok = (pred == gt)
                unk += int(pred == "Unknown")
                pair_ok += int(ok)
                groups[gid].append(ok)
                if len(sample_preview) < 2:
                    sample_preview.append({"id": r["id"], "gt": gt, "pred": pred, "tail": resp[-200:]})
            sc = sum(1 for oks in groups.values() if all(oks))
            ng = len(groups)
            tot_c += sc
            tot_g += ng
            er[split_name] = {
                "num_groups": ng, "num_pairs": len(rows),
                "strict_correct": sc, "strict_acc": sc / ng if ng else 0.0,
                "pair_correct": pair_ok, "pair_acc": pair_ok / len(rows) if rows else 0.0,
                "unknown_count": unk,
            }
            if limit is not None:
                er[split_name]["sample_preview"] = sample_preview
        er["overall_strict_correct"] = tot_c
        er["overall_strict_total"] = tot_g
        er["overall_strict_acc"] = tot_c / tot_g if tot_g else 0.0
        results["editreward_bench"] = er
        if on_bench_done:
            on_bench_done({"editreward_bench": er})

    # 2. GenAI-Bench
    if "genai" in run_set:
        ds = load_dataset("TIGER-Lab/GenAI-Bench", "image_edition")
        tmpl = load_template("image_edition/pairwise.txt")

        def row_key(r):
            return (
                r["source_prompt"], r["target_prompt"], r["instruct_prompt"],
                r["left_model"], r["right_model"],
                _img_hash(r["source_image"]), _img_hash(r["left_output_image"]), _img_hash(r["right_output_image"]),
            )

        split_keys, unique_keys, key_to_row = {}, [], {}
        for split in ["test", "test_v1"]:
            d = ds[split]
            n = len(d) if limit is None else min(limit, len(d))
            ks = []
            for idx in range(n):
                r = d[idx]
                k = row_key(r)
                ks.append((k, r["vote_type"]))
                if k not in key_to_row:
                    key_to_row[k] = r
                    unique_keys.append(k)
            split_keys[split] = ks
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
        resps = backend.generate_interleaved(specs, batch_size, max_new_tokens, f"GenAI-Bench ({len(unique_keys)} unique)")
        key_to_pred = {k: parse_genai_response(resp) for k, resp in zip(unique_keys, resps)}
        genai = {}
        for split in ["test", "test_v1"]:
            c3 = c4 = nt_c = nt_tot = unk = 0
            for k, vt in split_keys[split]:
                lbl, cls3 = key_to_pred[k]
                gt3 = 1 if vt == "leftvote" else (-1 if vt == "rightvote" else 0)
                gt4 = {"leftvote": "A>B", "rightvote": "B>A", "tievote": "A=B=Good", "bothbad_vote": "A=B=Bad"}.get(vt, "A=B")
                if cls3 is None:
                    unk += 1
                else:
                    c3 += int(cls3 == gt3)
                    c4 += int(lbl == gt4)
                if gt3 != 0:
                    nt_tot += 1
                    nt_c += int(cls3 == gt3)
            n_s = len(split_keys[split])
            genai[split] = {
                "total_pairs": n_s, "non_tie_pairs": nt_tot,
                "acc_with_ties": c3 / n_s if n_s else 0.0,
                "acc_4class": c4 / n_s if n_s else 0.0,
                "acc_without_ties": nt_c / nt_tot if nt_tot else 0.0,
                "unknown_count": unk,
            }
        results["genai_bench"] = genai
        if on_bench_done:
            on_bench_done({"genai_bench": genai})

    # 3. AURORA-Bench (4,000 pairs)
    if "aurora" in run_set:
        _, au_pairs = load_aurora_items_and_pairs(aurora_dir)
        if limit is not None:
            au_pairs = au_pairs[:limit]
        au_tmpl = load_template("image_edition_aurora/pairwise_aurora.txt")
        au_specs = [
            (au_tmpl.replace("<instruct_prompt>", item["prompt"]), [
                ("<source_image>", item["src"]),
                ("<left_output_image>", item["left"]),
                ("<right_output_image>", item["right"]),
            ])
            for item in au_pairs
        ]
        au_resps = backend.generate_interleaved(au_specs, batch_size, max_new_tokens, f"AURORA-Bench ({len(au_pairs)} pairs)")
        c_ties = c_noties = n_noties = unk = 0
        for item, resp in zip(au_pairs, au_resps):
            pred_cls = {"A>B": 1, "B>A": -1, "A=B": 0}.get(parse_2pair_response(resp), None)
            gt = item["gt"]
            if pred_cls is None:
                unk += 1
            elif pred_cls == gt:
                c_ties += 1
            if gt != 0:
                n_noties += 1
                c_noties += int(pred_cls == gt)
        aurora = {
            "total_pairs": len(au_pairs), "non_tie_pairs": n_noties,
            "acc_with_ties": c_ties / len(au_pairs) if au_pairs else 0.0,
            "acc_without_ties": c_noties / n_noties if n_noties else 0.0,
            "unknown_count": unk,
        }
        results["aurora_bench"] = aurora
        if on_bench_done:
            on_bench_done({"aurora_bench": aurora})

    return results


# ---- Full 3-Benchmark Runner: Pointwise 0-25 SC/PQ RM Mode (EditScore) ----

def eval_3bench_pointwise_sc_pq(
    backend: BaseBackend,
    bench_dir: str,
    aurora_dir: str,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None = None,
) -> dict:
    # 1. EditReward-Bench (deduplicated unique candidates!)
    er = {}
    tot_c, tot_g = 0, 0
    for split_name in ["2pair", "3pair", "4pair"]:
        files = sorted(glob.glob(os.path.join(bench_dir, split_name, "*.parquet")))
        rows = []
        for f in files:
            rows.extend(pq.read_table(f).to_pylist())
        if limit is not None:
            rows = rows[:limit]
        groups = defaultdict(lambda: {"instruction": None, "src": None, "cands": {}, "pairs": []})
        for r in rows:
            gid = r["id"].split("_")[0] if "_" in r["id"] else r["id"]
            g = groups[gid]
            if g["instruction"] is None:
                g["instruction"] = r["instruction"]
                g["src"] = r["source_image"]
            l1, l2 = parse_comp_letters(r["comparison_type"])
            g["cands"].setdefault(l1, r["candidate_1"])
            g["cands"].setdefault(l2, r["candidate_2"])
            gt = parse_pair_gt_int(r["ranking"], l1, l2)
            g["pairs"].append((l1, l2, gt))

        keys, items = [], []
        for gid in sorted(groups.keys()):
            g = groups[gid]
            for lt in sorted(g["cands"].keys()):
                keys.append((gid, lt))
                items.append((g["src"], g["cands"][lt], g["instruction"]))

        raw_scores, fail_cnt = score_items_editscore_0_25(
            backend, items, batch_size, max_new_tokens, f"EditReward-Bench {split_name}"
        )
        smap = dict(zip(keys, raw_scores))

        sh, sm = [], []
        for gid in sorted(groups.keys()):
            for l1, l2, gt in groups[gid]["pairs"]:
                sh.append(gt)
                sm.append(smap[(gid, l1)] - smap[(gid, l2)])

        if split_name == "2pair":
            pair_acc, opt_eps = calc_accuracy_with_ties_for_edit_reward_bench(sh, sm)
        else:
            pair_acc = calc_accuracy_without_ties(sh, sm)
            opt_eps = 0.0

        sc = 0
        for gid in sorted(groups.keys()):
            g = groups[gid]
            if split_name == "2pair":
                l1, l2, gt = g["pairs"][0]
                diff = smap[(gid, l1)] - smap[(gid, l2)]
                ok = (abs(diff) <= opt_eps) if gt == 0 else ((gt * diff) > 0)
            else:
                ok = all((gt * (smap[(gid, l1)] - smap[(gid, l2)])) > 0 for l1, l2, gt in g["pairs"])
            sc += int(ok)
        ng = len(groups)
        tot_c += sc
        tot_g += ng
        er[split_name] = {
            "num_groups": ng, "num_pairs": len(rows),
            "strict_correct": sc, "strict_acc": sc / ng if ng else 0.0,
            "pair_acc": float(pair_acc), "optimal_epsilon": float(opt_eps),
            "parse_fail_count": fail_cnt,
        }
    er["overall_strict_correct"] = tot_c
    er["overall_strict_total"] = tot_g
    er["overall_strict_acc"] = tot_c / tot_g if tot_g else 0.0

    # 2. GenAI-Bench (deduplicated unique (src, cand, inst) across test & test_v1)
    ds = load_dataset("TIGER-Lab/GenAI-Bench", "image_edition")
    uniq_items, key_to_idx = [], {}
    split_refs = {}

    def add_item(src, cand, inst):
        k = (inst, _img_hash(src), _img_hash(cand))
        if k not in key_to_idx:
            key_to_idx[k] = len(uniq_items)
            uniq_items.append((src, cand, inst))
        return key_to_idx[k]

    for split in ["test", "test_v1"]:
        d = ds[split]
        n = len(d) if limit is None else min(limit, len(d))
        refs = []
        for idx in range(n):
            r = d[idx]
            ia = add_item(r["source_image"], r["left_output_image"], r["instruct_prompt"])
            ib = add_item(r["source_image"], r["right_output_image"], r["instruct_prompt"])
            vt = r["vote_type"]
            gt = 1 if vt == "leftvote" else (-1 if vt == "rightvote" else 0)
            refs.append((ia, ib, gt))
        split_refs[split] = refs

    ga_scores, ga_fails = score_items_editscore_0_25(
        backend, uniq_items, batch_size, max_new_tokens, f"GenAI-Bench ({len(uniq_items)} unique imgs)"
    )
    genai = {}
    for split in ["test", "test_v1"]:
        refs = split_refs[split]
        hs = [gt for _, _, gt in refs]
        diffs = [ga_scores[ia] - ga_scores[ib] for ia, ib, _ in refs]
        genai[split] = {
            "total_pairs": len(hs),
            "non_tie_pairs": sum(1 for h in hs if h != 0),
            "acc_with_ties": float(calc_accuracy_with_ties(hs, diffs)),
            "acc_without_ties": float(calc_accuracy_without_ties(hs, diffs)),
            "parse_fail_count": ga_fails,
        }

    # 3. AURORA-Bench (2,000 unique images -> 4,000 pairs!)
    au_rows, au_pairs = load_aurora_items_and_pairs(aurora_dir)
    if limit is not None:
        # Keep only first `limit` images and pairs whose endpoints are inside them
        au_rows = au_rows[: max(limit, 10)]
        valid_ids = {r["idx"] for r in au_rows}
        au_pairs = [p for p in au_pairs if p["idx_a"] in valid_ids and p["idx_b"] in valid_ids]
    au_items = [(r["input"], r["gen"], r["prompt"]) for r in au_rows]
    au_scores, au_fails = score_items_editscore_0_25(
        backend, au_items, batch_size, max_new_tokens, f"AURORA-Bench ({len(au_items)} imgs)"
    )
    idx_to_score = {r["idx"]: s for r, s in zip(au_rows, au_scores)}
    au_h = [p["gt"] for p in au_pairs]
    au_d = [idx_to_score[p["idx_a"]] - idx_to_score[p["idx_b"]] for p in au_pairs]
    aurora = {
        "total_images": len(au_rows),
        "total_pairs": len(au_pairs),
        "non_tie_pairs": sum(1 for h in au_h if h != 0),
        "acc_with_ties": float(calc_accuracy_with_ties(au_h, au_d)) if au_h else 0.0,
        "acc_without_ties": float(calc_accuracy_without_ties(au_h, au_d)) if au_h else 0.0,
        "parse_fail_count": au_fails,
    }

    return {
        "editreward_bench": er,
        "genai_bench": genai,
        "aurora_bench": aurora,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Model display name for output folder")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--backend", required=True, choices=["hf_chat", "internvl", "editscore", "unifiedreward", "vllm"])
    parser.add_argument("--eval_mode", default="auto", choices=["auto", "pairwise_judge", "pointwise_sc_pq"])
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Limit rows per split for smoke test")
    parser.add_argument("--probe_only", action="store_true", help="Fast 2-sample probe on 2pair only")
    parser.add_argument("--benchmarks", default="all", help="Comma-separated subset: editreward,genai,aurora or 'all'")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--bench_dir", default="data/EditReward-Bench")
    parser.add_argument("--aurora_dir", default="data/ext_bench/aurora")
    args = parser.parse_args()

    out_dir = Path(args.out_dir or f"runs/eval_baselines/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.backend == "internvl":
        backend = InternVLBackend(args.model_path)
    elif args.backend == "vllm":
        backend = VLLMBackend(
            model_path=args.model_path,
            lora_path=args.lora_path,
            max_model_len=max(4096, args.max_new_tokens + 2048),
            repetition_penalty=args.repetition_penalty,
            temperature=args.temperature,
        )
    elif args.backend == "editscore":
        backend = HFChatBackend(
            model_path=args.model_path,
            lora_path=args.lora_path,
            enable_thinking=False,
            repetition_penalty=args.repetition_penalty,
            temperature=args.temperature,
        )
    else:
        backend = HFChatBackend(
            model_path=args.model_path,
            lora_path=args.lora_path,
            enable_thinking=args.enable_thinking,
            repetition_penalty=args.repetition_penalty,
            temperature=args.temperature,
        )

    mode = args.eval_mode
    if mode == "auto":
        mode = "pointwise_sc_pq" if (args.backend == "editscore" or (args.backend == "vllm" and args.lora_path)) else "pairwise_judge"

    if args.probe_only:
        # Ultra-fast verification: 2 EditReward-Bench 2pair samples, printing raw output & parsed verdict
        f2 = sorted(glob.glob(os.path.join(args.bench_dir, "2pair", "*.parquet")))[0]
        r2 = pq.read_table(f2).to_pylist()[:2]
        if mode == "pointwise_sc_pq":
            s_er, f_er = score_items_editscore_0_25(
                backend, [(r2[0]["source_image"], r2[0]["candidate_1"], r2[0]["instruction"]), (r2[0]["source_image"], r2[0]["candidate_2"], r2[0]["instruction"])],
                args.batch_size, args.max_new_tokens, "Probe 2pair",
            )
            print(json.dumps({"probe": args.name, "mode": mode, "er_scores": s_er, "er_fails": f_er}, indent=2))
        else:
            t2 = load_template("image_edition/pairwise_2pair.txt")
            sp2 = [
                (t2.replace("<source_prompt>", "").replace("<target_prompt>", "").replace("<instruct_prompt>", r["instruction"]),
                 [("<source_image>", r["source_image"]), ("<left_output_image>", r["candidate_1"]), ("<right_output_image>", r["candidate_2"])])
                for r in r2
            ]
            o2 = backend.generate_interleaved(sp2, args.batch_size, args.max_new_tokens, "Probe 2pair")
            print(json.dumps({
                "probe": args.name, "mode": mode,
                "2pair": [{"gt": r["ranking"], "pred": parse_2pair_response(o), "len": len(o), "tail": o[-220:]} for r, o in zip(r2, o2)],
            }, indent=2, ensure_ascii=False))
        return

    fname = "smoke_summary.json" if args.limit is not None else "eval_summary.json"
    out_path = out_dir / fname
    meta = {
        "name": args.name,
        "model_path": args.model_path,
        "lora_path": args.lora_path,
        "backend": args.backend,
        "eval_mode": mode,
        "enable_thinking": args.enable_thinking,
        "limit": args.limit,
    }
    bench_set = None if args.benchmarks == "all" else {b.strip() for b in args.benchmarks.split(",") if b.strip()}

    def _on_done(partial):
        save_summary_atomic(out_path, {**meta, "elapsed_sec": round(time.time() - t0, 1)}, partial)

    if mode == "pointwise_sc_pq":
        res = eval_3bench_pointwise_sc_pq(
            backend, args.bench_dir, args.aurora_dir,
            args.batch_size, args.max_new_tokens, limit=args.limit,
        )
        summary = save_summary_atomic(out_path, {**meta, "elapsed_sec": round(time.time() - t0, 1)}, res)
    else:
        res = eval_3bench_pairwise_judge(
            backend, args.bench_dir, args.aurora_dir,
            args.batch_size, args.max_new_tokens, limit=args.limit,
            benchmarks=bench_set, on_bench_done=_on_done,
        )
        summary = save_summary_atomic(out_path, {**meta, "elapsed_sec": round(time.time() - t0, 1)}, res)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
