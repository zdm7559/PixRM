"""Pointwise multi-modal collator for PixRM preference pairs.

A preference record contains two edited candidates.  This collator deliberately
does **not** place A and B in one prompt.  For each candidate it builds
``[source image, candidate image, instruction + <|Reward|>]`` and runs the
processor separately; the two pointwise batches only share padding length so
that their tensors can be stacked by the Trainer.

For the multi-head recipe the same candidate is tokenised twice, once with the
Instruction Following prompt (``batch_*_dim1``) and once with the Visual
Quality prompt (``batch_*_dim2``).  Those two batches are reward dimensions, not
candidate identities.
"""

import torch

from PixRM.dataset.prompts import (
    INSTRUCTION_EDIT_FOLLOWING,
    INSTRUCTION_EDIT_QUALITY,
    INSTRUCTION_EDIT_OVERALL,
    INSTRUCTION_EDIT_OVERALL_DETAILED,
    prompt_with_special_token,
    prompt_without_special_token,
)

__all__ = ["QWen3_VLDataCollator"]


class QWen3_VLDataCollator:
    """Build pointwise Qwen3-VL batches for chosen/rejected candidates.

    Parameters
    ----------
    processor : transformers.ProcessorMixin
        Qwen3-VL processor configured with right padding.
    with_instruction : bool
        Retained for API compatibility; the current PixRM prompts always
        include the edit instruction.
    max_pixels, min_pixels : int
        Image resize bounds passed to the processor and to the chat template.
        The released config uses ``256 * 28 * 28 = 200704``.
    use_special_tokens : bool
        Append the ``<|Reward|>`` readout prompt.
    reward_dim : str
        Prompt dimension for single-head recipes (``dim1``, ``dim2``,
        ``overall``, ``overall_detail``).  Multi-head recipes always build
        ``dim1`` and ``dim2`` and ignore this field.
    rm_head_type : str
        Must match the model wrapper; chooses the batch key layout.
    """
    def __init__(
        self,
        processor,
        with_instruction=True,
        max_pixels=256 * 28 * 28,
        min_pixels=256 * 28 * 28,
        use_special_tokens=True,
        reward_dim="instruction",
        rm_head_type="single_head",
    ):
        self.processor = processor
        self.with_instruction = with_instruction
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.use_special_tokens = use_special_tokens
        self.reward_dim = reward_dim
        self.rm_head_type = rm_head_type
        # The processor's image size is shared by every prompt in this collator.
        if hasattr(self.processor, "image_processor") and hasattr(self.processor.image_processor, "size"):
            self.processor.image_processor.size = {
                "shortest_edge": self.min_pixels,
                "longest_edge": self.max_pixels,
            }

    def _clean_message(
        self,
        texts,
        images_src,
        images,
        max_pixels=256 * 28 * 28,
        min_pixels=256 * 28 * 28,
        use_special_tokens=True,
        reward_dim="dim1",
    ):
        """Render one source and one edit per chat, with the dimension-specific rubric."""
        message_list = []
        for text, image_src, image in zip(texts, images_src, images):
            if reward_dim == "dim1":
                base_prompt = INSTRUCTION_EDIT_FOLLOWING.format(text_prompt=text)
            elif reward_dim == "dim2":
                base_prompt = INSTRUCTION_EDIT_QUALITY.format(text_prompt=text)
            elif reward_dim == "overall":
                base_prompt = INSTRUCTION_EDIT_OVERALL.format(text_prompt=text)
            elif reward_dim == "overall_detail":
                base_prompt = INSTRUCTION_EDIT_OVERALL_DETAILED.format(text_prompt=text)
            else:
                base_prompt = INSTRUCTION_EDIT_FOLLOWING.format(text_prompt=text)

            final_text = (
                base_prompt + prompt_with_special_token
                if use_special_tokens
                else base_prompt + prompt_without_special_token
            )

            out_message = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image_src,
                            "min_pixels": min_pixels,
                            "max_pixels": max_pixels,
                        },
                        {
                            "type": "image",
                            "image": image,
                            "min_pixels": min_pixels,
                            "max_pixels": max_pixels,
                        },
                        {"type": "text", "text": final_text},
                    ],
                }
            ]
            message_list.append(out_message)
        return message_list

    def _pad_sequence(self, sequences, attention_mask, max_len, padding_side="right"):
        """Pad token ids to ``max_len``; padded positions get attention mask 0."""
        assert padding_side in ["right", "left"]
        if sequences.shape[1] >= max_len:
            return sequences, attention_mask
        pad_len = max_len - sequences.shape[1]
        padding = (0, pad_len) if padding_side == "right" else (pad_len, 0)
        sequences_padded = torch.nn.functional.pad(
            sequences, padding, "constant", self.processor.tokenizer.pad_token_id
        )
        attention_mask_padded = torch.nn.functional.pad(attention_mask, padding, "constant", 0)
        return sequences_padded, attention_mask_padded

    def __call__(self, inputs, with_instruction=True):
        """Convert B ordered pairs to four processor batches in the two-head recipe.

        Each dimension d pads both sides to its own L_d. The token ids and
        attention masks are [B, L_d]. Visual patches retain processor layout.
        """
        images_src, images_1, images_2, texts_1, texts_2 = [], [], [], [], []
        for batch in inputs:
            images_src.append(batch["image_src"])
            texts_1.append(batch["text_1"])
            texts_2.append(batch["text_2"])
            images_1.append(batch["image_1"])
            images_2.append(batch["image_2"])

        def _build_batch(texts_1, texts_2, images_src, images_1, images_2, reward_dim):
            # Candidate 1 -> batch 1, candidate 2 -> batch 2.  Each candidate is
            # encoded with the source image and instruction in its own prompt.
            messages_batch_1 = self._clean_message(
                texts_1,
                images_src,
                images_1,
                max_pixels=self.max_pixels,
                min_pixels=self.min_pixels,
                use_special_tokens=self.use_special_tokens,
                reward_dim=reward_dim,
            )
            messages_batch_2 = self._clean_message(
                texts_2,
                images_src,
                images_2,
                max_pixels=self.max_pixels,
                min_pixels=self.min_pixels,
                use_special_tokens=self.use_special_tokens,
                reward_dim=reward_dim,
            )

            image_urls_1 = [
                [c["image"] for c in m[0]["content"] if c["type"] == "image"]
                for m in messages_batch_1
            ]
            image_urls_2 = [
                [c["image"] for c in m[0]["content"] if c["type"] == "image"]
                for m in messages_batch_2
            ]

            batch_1 = self.processor.apply_chat_template(
                messages_batch_1,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            )
            batch_2 = self.processor.apply_chat_template(
                messages_batch_2,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            )

            # The two candidate batches may have different token lengths; pad
            # both to the same length so the Trainer can stack them.  Attention
            # masks mark padded tokens so they never enter attention or the
            # special-token readout.
            max_len = max(batch_1["input_ids"].shape[1], batch_2["input_ids"].shape[1])
            batch_1["input_ids"], batch_1["attention_mask"] = self._pad_sequence(
                batch_1["input_ids"], batch_1["attention_mask"], max_len, "right"
            )
            batch_2["input_ids"], batch_2["attention_mask"] = self._pad_sequence(
                batch_2["input_ids"], batch_2["attention_mask"], max_len, "right"
            )

            return batch_1, batch_2, image_urls_1, image_urls_2

        if (
            self.rm_head_type == "ranknet_multi_head"
            or self.rm_head_type == "ranknet_share_head"
            or self.rm_head_type == "ranknet_multi_head_regression"
        ):
            # Two reward dimensions for each candidate.  ``batch_1_dim1`` and
            # ``batch_1_dim2`` are the same candidate under two prompts; the
            # model fuses their heads into [mu, log_sigma].
            batch_1_dim1, batch_2_dim1, image_inputs_1, image_inputs_2 = _build_batch(
                texts_1, texts_2, images_src, images_1, images_2, reward_dim="dim1"
            )
            batch_1_dim2, batch_2_dim2, _, _ = _build_batch(
                texts_1, texts_2, images_src, images_1, images_2, reward_dim="dim2"
            )

            A_scores = torch.stack([torch.tensor(x["A_scores"]) for x in inputs])
            B_scores = torch.stack([torch.tensor(x["B_scores"]) for x in inputs])

            batch = {
                "batch_1_dim1": batch_1_dim1,
                "batch_2_dim1": batch_2_dim1,
                "batch_1_dim2": batch_1_dim2,
                "batch_2_dim2": batch_2_dim2,
                "text_1": texts_1,
                "text_2": texts_2,
                "image_src": images_src,
                "image_1": image_inputs_1,
                "image_2": image_inputs_2,
                "A_scores": A_scores,
                "B_scores": B_scores,
            }

            if "A_scores_overall" in inputs[0] and "B_scores_overall" in inputs[0]:
                batch["A_scores_overall"] = torch.stack(
                    [torch.tensor(x["A_scores_overall"]) for x in inputs]
                )
                batch["B_scores_overall"] = torch.stack(
                    [torch.tensor(x["B_scores_overall"]) for x in inputs]
                )

            return batch

        batch_1, batch_2, image_inputs_1, image_inputs_2 = _build_batch(
            texts_1, texts_2, images_src, images_1, images_2, reward_dim=self.reward_dim
        )
        A_scores = torch.stack([torch.tensor(x["A_scores"]) for x in inputs])
        B_scores = torch.stack([torch.tensor(x["B_scores"]) for x in inputs])
        return {
            "batch_1": batch_1,
            "batch_2": batch_2,
            "text_1": texts_1,
            "text_2": texts_2,
            "image_src": images_src,
            "image_1": image_inputs_1,
            "image_2": image_inputs_2,
            "A_scores": A_scores,
            "B_scores": B_scores,
        }
