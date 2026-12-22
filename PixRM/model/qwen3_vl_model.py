"""Qwen3-VL backbone with PixRM reward heads.

Scoring is pointwise: a candidate image is paired with the source image and the
edit instruction in one multimodal prompt, and the model reads the hidden state
at the dedicated ``<|Reward|>`` token.  No second candidate ever appears in the
same sequence, so the usual pairwise A/B position bias cannot be encoded by the
backbone: swapping candidates only changes the order of two independent forward
passes.

The training entry adds rank-32 LoRA adapters to vision and language layers
after constructing the shared backbone. The wrapper owns two FP32 heads, one for Instruction
Following and one for Visual Quality.  Each head returns ``[mu, log_sigma]``;
``pooling_strategy`` fuses the two dimension heads into the final
``[batch, 2]`` tensor consumed by the uncertainty-aware Bradley-Terry loss.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from transformers import Qwen3VLForConditionalGeneration

__all__ = ["Qwen3_VLRewardModelBT_MultiHead"]


class Qwen3_VLRewardModelBT_MultiHead(Qwen3VLForConditionalGeneration):
    """Reward-model wrapper around Qwen3-VL.

    Shapes
    ------
    ``input_ids`` : ``[B, L]``
    ``hidden_states`` : ``[B, L, H]`` with ``H = config.text_config.hidden_size``
        (2560 for Qwen3-VL-4B).
    ``head_module(hidden_states)`` : ``[B, L, output_dim]``.
    ``forward(...) -> {"logits": [B, output_dim]}`` for a single candidate batch,
    or ``{"logits": [B, output_dim]}`` after fusing the per-dimension head
    batches.  With the provided config, ``output_dim=2`` and channel 0 is the
    predicted mean while channel 1 is ``log sigma``.

    ``rm_head_type`` values routed by :meth:`forward`:
    ``ranknet`` (single head), ``ranknet_share_head`` (one head applied to two
    dimension prompts), and ``ranknet_multi_head`` /
    ``ranknet_multi_head_regression`` (one trainable head per dimension).  The
    legacy ``default`` linear head is only constructed for compatibility and is
    not used by the PixRM training entry.
    """

    def __init__(
        self,
        config,
        output_dim=4,
        reward_token="last",
        special_token_ids=None,
        rm_head_type="default",
        rm_head_kwargs=None,
        pooling_strategy="min",
    ):
        super().__init__(config)
        self.output_dim = output_dim
        self.rm_head_type = rm_head_type
        self.reward_token = reward_token
        self.special_token_ids = special_token_ids
        self.pooling_strategy = pooling_strategy

        self.rm_head = None
        self.rm_heads = None
        hidden_size = getattr(config, "hidden_size", None) or config.text_config.hidden_size

        # ``default`` and ``ranknet*`` create one head; ``ranknet_multi_head*``
        # creates a ModuleDict with one independent head per reward dimension.
        if rm_head_type == "default":
            self.rm_head = nn.Linear(hidden_size, output_dim, bias=False)

        elif rm_head_type == "ranknet" or rm_head_type == "ranknet_share_head":
            if rm_head_kwargs is not None:
                layers = []
                num_layers = rm_head_kwargs.get("num_layers", 3)
                for layer in range(num_layers):
                    if layer == 0:
                        layers = [
                            nn.Linear(hidden_size, rm_head_kwargs["hidden_size"]),
                            nn.ReLU(),
                            nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                        ]
                    elif layer < num_layers - 1:
                        layers += [
                            nn.Linear(rm_head_kwargs["hidden_size"], rm_head_kwargs["hidden_size"]),
                            nn.ReLU(),
                            nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                        ]
                    else:
                        layers.append(
                            nn.Linear(
                                rm_head_kwargs["hidden_size"],
                                output_dim,
                                bias=rm_head_kwargs.get("bias", False),
                            )
                        )
                self.rm_head = nn.Sequential(*layers)
            else:
                # Default MLP for the single-head variant:
                # H -> 1024 -> 16 -> output_dim.
                self.rm_head = nn.Sequential(
                    nn.Linear(hidden_size, 1024),
                    nn.ReLU(),
                    nn.Dropout(0.05),
                    nn.Linear(1024, 16),
                    nn.ReLU(),
                    nn.Linear(16, output_dim),
                )

        elif rm_head_type == "ranknet_multi_head" or rm_head_type == "ranknet_multi_head_regression":
            num_heads = 2
            if rm_head_kwargs is not None:
                num_heads = rm_head_kwargs.get("num_heads", 2)
            self.rm_heads = nn.ModuleDict()
            for i in range(num_heads):
                if rm_head_kwargs is not None:
                    head_layers = []
                    num_layers = rm_head_kwargs.get("num_layers", 3)
                    for layer in range(num_layers):
                        if layer == 0:
                            head_layers += [
                                nn.Linear(hidden_size, rm_head_kwargs["hidden_size"]),
                                nn.ReLU(),
                                nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                            ]
                        elif layer < num_layers - 1:
                            head_layers += [
                                nn.Linear(rm_head_kwargs["hidden_size"], rm_head_kwargs["hidden_size"]),
                                nn.ReLU(),
                                nn.Dropout(rm_head_kwargs.get("dropout", 0.1)),
                            ]
                        else:
                            head_layers.append(
                                nn.Linear(
                                    rm_head_kwargs["hidden_size"],
                                    output_dim,
                                    bias=rm_head_kwargs.get("bias", False),
                                )
                            )
                    self.rm_heads[f"head_{i}"] = nn.Sequential(*head_layers)
                else:
                    self.rm_heads[f"head_{i}"] = nn.Sequential(
                        nn.Linear(hidden_size, 1024),
                        nn.ReLU(),
                        nn.Dropout(0.05),
                        nn.Linear(1024, 16),
                        nn.ReLU(),
                        nn.Linear(16, output_dim),
                    )

        # Reward heads stay in FP32 while the backbone is trained in BF16.
        if self.rm_head is not None:
            self.rm_head.to(torch.float32)
        if self.rm_heads is not None:
            for h in self.rm_heads.values():
                h.to(torch.float32)

        if self.special_token_ids is not None:
            self.reward_token = "special"

    def _pool_logits(self, logits, input_ids, batch_size):
        """Turn token-level rewards into one vector per sequence.

        Parameters
        ----------
        logits : ``[B, L, D]``
            Output of the reward head for every token.
        input_ids : ``[B, L]``
            Token ids, used for padding mask and the ``<|Reward|>`` positions.
        batch_size : int
            ``B``.

        Returns
        -------
        ``[B, D]`` for ``reward_token`` in ``{"last", "mean", "special"}`` when
        each sequence contains exactly one special token.  With ``special`` and
        multiple ``<|Reward|>`` tokens the output is flattened to
        ``[B, k * D]``; the PixRM prompt always uses one token per sequence.
        """
        if self.reward_token == "last":
            if self.config.pad_token_id is None:
                sequence_lengths = -1
            else:
                sequence_lengths = (
                    torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                )
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
                sequence_lengths = sequence_lengths.to(logits.device)
            pooled = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]
            return pooled

        if self.reward_token == "mean":
            if self.config.pad_token_id is None:
                return logits.mean(dim=1)
            sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
            sequence_lengths = sequence_lengths % input_ids.shape[-1]
            sequence_lengths = sequence_lengths.to(logits.device)
            valid_lengths = torch.clamp(sequence_lengths, min=0, max=logits.size(1) - 1)
            pooled = torch.stack(
                [logits[i, : valid_lengths[i]].mean(dim=0) for i in range(batch_size)]
            )
            return pooled

        if self.reward_token == "special":
            # Select the projected logits at the dedicated readout token.
            special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for special_token_id in self.special_token_ids:
                special_token_mask = special_token_mask | (input_ids == special_token_id)
            pooled = logits[special_token_mask, ...]
            pooled = pooled.view(batch_size, -1)
            return pooled

        raise ValueError("Invalid reward_token")

    def _run_single_batch_through_model_and_head(self, batch_dict, head_module):
        """Run one pointwise candidate batch through the backbone and one head.

        ``batch_dict`` is a processor output (input_ids, attention_mask,
        pixel_values, image_grid_thw, ...).  Returns ``[B, D]`` pooled head
        outputs.  The head is executed under FP32 autocast while the backbone
        keeps the dtype selected by the training configuration.
        """
        input_ids = batch_dict.get("input_ids", None)
        attention_mask = batch_dict.get("attention_mask", None)
        position_ids = batch_dict.get("position_ids", None)
        past_key_values = batch_dict.get("past_key_values", None)
        inputs_embeds = batch_dict.get("inputs_embeds", None)
        pixel_values = batch_dict.get("pixel_values", None)
        pixel_values_videos = batch_dict.get("pixel_values_videos", None)
        image_grid_thw = batch_dict.get("image_grid_thw", None)
        video_grid_thw = batch_dict.get("video_grid_thw", None)
        return_dict = batch_dict.get("return_dict", True)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        batch_size = input_ids.shape[0]
        with torch.autocast(device_type="cuda", dtype=torch.float32):
            logits = head_module(hidden_states)
        pooled = self._pool_logits(logits, input_ids, batch_size)
        return pooled

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        batch_dim1: Optional[dict] = None,
        batch_dim2: Optional[dict] = None,
        **kwargs,
    ):
        """Return ``{"logits": scores}`` for a pointwise candidate batch.

        For the Pure-LoRA multi-head path the caller passes two processor
        batches, ``batch_dim1`` (Instruction Following prompt) and
        ``batch_dim2`` (Visual Quality prompt), for the *same* candidate.  Each
        batch is forwarded independently through the shared backbone and its
        dimension head; the per-dimension outputs are then fused.  The two
        batch arguments are reward dimensions, not candidate A/B.
        """
        if self.rm_head_type == "ranknet":
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                return_dict=return_dict if return_dict is not None else True,
            )
            hidden_states = outputs[0]
            batch_size = input_ids.shape[0]
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                logits = self.rm_head(hidden_states)
            pooled = self._pool_logits(logits, input_ids, batch_size)
            return {"logits": pooled}

        if self.rm_head_type == "ranknet_multi_head" or self.rm_head_type == "ranknet_multi_head_regression":
            num_heads = len(self.rm_heads)
            head_batches = [None] * num_heads

            provided_batches = {**kwargs}
            if batch_dim1 is not None:
                provided_batches["batch_dim1"] = batch_dim1
            if batch_dim2 is not None:
                provided_batches["batch_dim2"] = batch_dim2

            for i in range(num_heads):
                key = f"batch_dim{i+1}"
                if key in provided_batches:
                    head_batches[i] = provided_batches[key]

            if all(b is None for b in head_batches):
                raise ValueError(
                    f"No per-head batches found. Expected keys: {[f'batch_dim{j+1}' for j in range(num_heads)]}"
                )

            logits_per_head = []
            for i, b in enumerate(head_batches):
                if b is not None:
                    logits = self._run_single_batch_through_model_and_head(
                        b, self.rm_heads[f"head_{i}"]
                    )
                    logits_per_head.append(logits)

            if self.pooling_strategy is None:
                return logits_per_head

            # ``stacked`` is [num_heads, B, output_dim].
            stacked = torch.stack(logits_per_head, dim=0)
            if self.pooling_strategy == "min":
                final_logits = stacked.min(dim=0).values
            elif self.pooling_strategy == "mean":
                # Average both channels across dimensions.  This is the
                # pooling_strategy used by the released config; channel 0 is
                # the fused mean. Averaging log widths gives a geometric
                # mean of sigmas, not the variance of an averaged score.
                final_logits = stacked.mean(dim=0)
            elif self.pooling_strategy == "sum":
                # Combine independent dimension scores by adding means and
                # variances, then convert the summed variance back to log-sigma.
                means = stacked[:, :, 0]
                sigmas = torch.exp(stacked[:, :, 1])
                final_mean = means.sum(dim=0)
                final_var = (sigmas ** 2).sum(dim=0)
                final_sigma = torch.sqrt(final_var)
                final_logits = torch.stack([final_mean, torch.log(final_sigma)], dim=-1)
            else:
                final_logits = stacked.mean(dim=0)

            return {"logits": final_logits}

        if self.rm_head_type == "ranknet_share_head":
            num_heads = 2
            head_batches = [None] * num_heads

            provided_batches = {**kwargs}
            if batch_dim1 is not None:
                provided_batches["batch_dim1"] = batch_dim1
            if batch_dim2 is not None:
                provided_batches["batch_dim2"] = batch_dim2

            for i in range(num_heads):
                key = f"batch_dim{i+1}"
                if key in provided_batches:
                    head_batches[i] = provided_batches[key]

            if all(b is None for b in head_batches):
                raise ValueError(
                    f"No per-head batches found. Expected keys: {[f'batch_dim{j+1}' for j in range(num_heads)]}"
                )

            logits_per_head = []
            for i, b in enumerate(head_batches):
                if b is not None:
                    logits = self._run_single_batch_through_model_and_head(b, self.rm_head)
                    logits_per_head.append(logits)

            if self.pooling_strategy is None:
                return logits_per_head

            stacked = torch.stack(logits_per_head, dim=0)
            if self.pooling_strategy == "min":
                final_logits = stacked.min(dim=0).values
            elif self.pooling_strategy == "mean":
                final_logits = stacked.mean(dim=0)
            else:
                final_logits = stacked.mean(dim=0)

            return {"logits": final_logits}

        raise NotImplementedError(f"rm_head_type {self.rm_head_type} not supported")
