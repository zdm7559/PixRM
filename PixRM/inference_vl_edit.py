"""Inference implementation for PixRM.

The public entry point is :class:`PixRMInferencer`, which loads a Qwen3-VL
backbone plus the Pure-LoRA reward heads and scores edited candidates.  It is a
pointwise scorer: one call contains source image, edited image, and instruction,
and returns the fused reward vector ``[B, 2] = [mu, log_sigma]``.  The thin CLI
in :mod:`PixRM.infer_vl_edit` parses arguments and prints the reward.

Checkpoint formats
------------------
* ``*_delta.pt``: compressed trainable-parameter delta produced by
  ``scripts/compress_pixrm_ckpt.py`` (LoRA + reward heads + special-token rows);
* full checkpoint directory containing ``model.pth`` or ``model.safetensors``.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import safetensors.torch
import torch

from .dataset.prompts import (
    INSTRUCTION_EDIT_FOLLOWING,
    INSTRUCTION_EDIT_OVERALL,
    INSTRUCTION_EDIT_OVERALL_DETAILED,
    INSTRUCTION_EDIT_QUALITY,
    prompt_with_special_token,
    prompt_without_special_token,
)
from .train_qwen_vl_edit import create_model_and_processor
from .utils.parser import (
    DataConfig,
    ModelConfig,
    PEFTLoraConfig,
    TrainingConfig,
    parse_args_with_yaml,
)

__all__ = ["PixRMInferencer"]

_MODEL_CONFIG_PATH = Path(__file__).parent / "config/"
_DEFAULT_CONFIG_FILENAME = "PixRM-Qwen3-VL-4B-PureLoRA.yaml"
_DEFAULT_CHECKPOINT = "runs/pure_lora_qwen3_vl_4b/compressed/checkpoint-6030_delta.pt"


def _resolve_config_path(config_path):
    if config_path is None:
        return str(_MODEL_CONFIG_PATH / _DEFAULT_CONFIG_FILENAME)

    candidate_paths = [
        Path(config_path),
        _MODEL_CONFIG_PATH.parent / config_path,
        _MODEL_CONFIG_PATH / Path(config_path).name,
    ]
    for candidate in candidate_paths:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        f"Config not found: {config_path}. "
        f"Checked {[str(path) for path in candidate_paths]}"
    )


class PixRMInferencer:
    """Load PixRM and score pointwise (source, edited, instruction) triples.

    Parameters
    ----------
    config_path : str or None
        YAML config; relative paths are resolved against the package config
        directory.
    checkpoint_path : str or Path or None
        Delta checkpoint or full checkpoint directory.  If ``None``, uses
        ``$PIXRM_CHECKPOINT`` or the local ``runs/...`` default.
    device : str
        ``"cuda"`` (default) or another torch device supported by the model.
    reward_dim, rm_head_type : str
        Kept for single-head compatibility; the Pure-LoRA config uses
        ``rm_head_type="ranknet_multi_head"`` and its two dimension prompts.
    """

    def __init__(
        self,
        config_path=None,
        checkpoint_path=None,
        device="cuda",
        reward_dim="dim1",
        rm_head_type="ranknet_multi_head",
    ):
        config_path = _resolve_config_path(config_path)
        if checkpoint_path is None:
            checkpoint_path = os.environ.get("PIXRM_CHECKPOINT", _DEFAULT_CHECKPOINT)

        print(f"config_path: {config_path}\n")
        (data_config, training_args, model_config, peft_lora_config), config_path = (
            parse_args_with_yaml(
                (DataConfig, TrainingConfig, ModelConfig, PEFTLoraConfig),
                config_path,
                is_train=False,
            )
        )
        training_args.output_dir = os.path.join(
            training_args.output_dir, config_path.split("/")[-1].split(".")[0]
        )

        model, processor, _ = create_model_and_processor(
            model_config=model_config,
            peft_lora_config=peft_lora_config,
            training_args=training_args,
        )

        self.device = device
        self.use_special_tokens = model_config.use_special_tokens
        self.reward_dim = reward_dim
        self.rm_head_type = rm_head_type

        if os.path.isfile(checkpoint_path) and str(checkpoint_path).endswith("_delta.pt"):
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = model.state_dict()
            for k, v in payload["delta_state_dict"].items():
                state[k].copy_(v.to(dtype=state[k].dtype, device=state[k].device))
            emb_w = state[payload["embed_tokens_key"]]
            idx = torch.tensor(payload["special_token_ids"], dtype=torch.long, device=emb_w.device)
            emb_w[idx] = payload["special_token_embeddings"].to(dtype=emb_w.dtype, device=emb_w.device)
        else:
            full_ckpt = os.path.join(checkpoint_path, "model.pth")
            full_ckpt_safetensors = os.path.join(checkpoint_path, "model.safetensors")

            if os.path.exists(full_ckpt):
                state_dict = torch.load(full_ckpt, map_location="cpu", weights_only=False)
            elif os.path.exists(full_ckpt_safetensors):
                state_dict = safetensors.torch.load_file(full_ckpt_safetensors, device="cpu")
            else:
                raise ValueError(f"Checkpoint not found at {checkpoint_path}")

            if "model" in state_dict:
                state_dict = state_dict["model"]
            model.load_state_dict(state_dict, strict=True)

        model.eval()
        self.model = model
        self.processor = processor
        self.model.to(self.device)
        self.data_config = data_config
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "size"):
            min_pixels = getattr(data_config, "min_pixels", None) or 256 * 28 * 28
            max_pixels = getattr(data_config, "max_pixels", None) or 256 * 28 * 28
            self.processor.image_processor.size = {
                "shortest_edge": min_pixels,
                "longest_edge": max_pixels,
            }

    def _prepare_input(self, data):
        """Move nested tensors to ``self.device``; other objects pass through."""
        if isinstance(data, Mapping):
            return type(data)({k: self._prepare_input(v) for k, v in data.items()})
        if isinstance(data, (tuple, list)):
            return type(data)(self._prepare_input(v) for v in data)
        if isinstance(data, torch.Tensor):
            return data.to(device=self.device)
        return data

    def _prepare_inputs(self, inputs):
        """Prepare a processor batch and reject empty batches."""
        inputs = self._prepare_input(inputs)
        if len(inputs) == 0:
            raise ValueError
        return inputs

    def prepare_batch(self, image_src, image_paths, prompts):
        """Build processor batches for the configured reward dimensions.

        Each item is a (source image, edited image, prompt) triple.  For the
        multi-head recipe the same item is rendered with the IF and VQ prompts
        into ``batch_dim1`` and ``batch_dim2``.  Returns a dict accepted by
        ``Qwen3_VLRewardModelBT_MultiHead.forward``.
        """
        max_pixels = 256 * 28 * 28
        min_pixels = 256 * 28 * 28

        def _build_messages(prompts, image_src, image_paths, reward_dim):
            message_list = []
            for text, src, img in zip(prompts, image_src, image_paths):
                if reward_dim == "dim1":
                    base_prompt = INSTRUCTION_EDIT_FOLLOWING.format(text_prompt=text)
                elif reward_dim == "dim2":
                    base_prompt = INSTRUCTION_EDIT_QUALITY.format(text_prompt=text)
                elif reward_dim == "overall":
                    base_prompt = INSTRUCTION_EDIT_OVERALL.format(text_prompt=text)
                elif reward_dim == "overall_detail":
                    base_prompt = INSTRUCTION_EDIT_OVERALL_DETAILED.format(text_prompt=text)
                else:
                    raise ValueError(f"Unknown reward_dim: {reward_dim}")

                final_text = (
                    base_prompt + prompt_with_special_token
                    if self.use_special_tokens
                    else base_prompt + prompt_without_special_token
                )

                out_message = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": src, "min_pixels": min_pixels, "max_pixels": max_pixels},
                            {"type": "image", "image": img, "min_pixels": min_pixels, "max_pixels": max_pixels},
                            {"type": "text", "text": final_text},
                        ],
                    }
                ]
                message_list.append(out_message)
            return message_list

        def build_batch(prompts, image_src, image_paths, reward_dim):
            messages = _build_messages(prompts, image_src, image_paths, reward_dim)
            batch = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            )
            batch = self._prepare_inputs(batch)
            return batch

        if self.rm_head_type == "ranknet_multi_head":
            batch_dim1 = build_batch(prompts, image_src, image_paths, reward_dim="dim1")
            batch_dim2 = build_batch(prompts, image_src, image_paths, reward_dim="dim2")
            return {"batch_dim1": batch_dim1, "batch_dim2": batch_dim2}

        batch = build_batch(prompts, image_src, image_paths, reward_dim=self.reward_dim)
        return {"batch": batch}

    def reward(self, prompts, image_src, image_paths):
        """Return ``[B, 2]`` rewards for a batch of pointwise candidates."""
        batch = self.prepare_batch(image_src, image_paths, prompts)
        if "batch" in batch:
            rewards = self.model(return_dict=True, **batch["batch"])["logits"]
        else:
            rewards = self.model(
                return_dict=True,
                batch_dim1=batch["batch_dim1"],
                batch_dim2=batch["batch_dim2"],
            )["logits"]
        return rewards
