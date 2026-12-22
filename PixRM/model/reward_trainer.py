"""Uncertainty-aware Bradley-Terry trainer for PixRM.

The model is pointwise; pairwise supervision is formed only inside
:meth:`VLMRewardTrainer.compute_loss`:

* candidate A is the chosen / preferred edit and candidate B is the rejected one;
* each candidate has already been scored independently as
  ``[mu, log_sigma]`` for the Instruction Following and Visual Quality heads;
* the ``uncertainty`` loss treats the score difference as a Gaussian random
  variable and optimises the expected Bradley-Terry log-likelihood with Monte
  Carlo sampling (see the formula in ``compute_loss``).

``PartialEmbeddingUpdateCallback`` and the optimizer construction below implement
the special-token training scheme: the ``<|Reward|>`` embedding row and the
reward heads get their own learning rates, while all other input-embedding rows
are frozen.  The callback restores the non-special rows after every optimizer
step and the gradient hook masks non-special embedding gradients.
"""

import math
import os
from typing import Dict, Optional, Union

import datasets
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch
import torch
import torch.nn as nn
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer
from transformers.modeling_utils import PreTrainedModel
from transformers.trainer import (
    PREFIX_CHECKPOINT_DIR,
    SAFE_WEIGHTS_NAME,
    TRAINING_ARGS_NAME,
    WEIGHTS_NAME,
    TrainerCallback,
    is_datasets_available,
    is_peft_available,
    logger,
)
from transformers.trainer_pt_utils import nested_detach

from PixRM.utils.training_utils import get_peft_state_non_lora_maybe_zero_3

__all__ = [
    "VLMRewardTrainer",
    "PartialEmbeddingUpdateCallback",
    "compute_multi_attr_accuracy",
]

def _convert_A_B_to_chosen_rejected(
    rewards_A,
    rewards_B,
    tied_threshold=None,
    choice_dist=None,
):
    """Map the collator's A/B layout to chosen/rejected rewards.

    The data preparation writes the preferred side to ``path1`` (candidate A)
    and the other side to ``path2`` (candidate B), so A is always chosen here.
    This adapter keeps the loss code readable and leaves room for a future tie
    branch.

    Shapes: ``rewards_A`` and ``rewards_B`` are ``[B, output_dim]`` (for the
    Pure-LoRA recipe ``[B, 2]`` = ``[mu, log_sigma]``); the returned
    ``nontied_mask`` has the same leading shape and is all ones because the
    prepared training split excludes ties.  If ``tied_threshold`` is provided,
    the caller must also supply ``choice_dist`` (two preference probabilities
    per pair); the current Pure-LoRA config keeps it ``None`` and isolates ties
    in ``data/pairs4b/ties.json`` instead.
    """
    chosen_label = torch.ones_like(rewards_A, dtype=torch.int64).to(
        rewards_A.device
    )

    rewards_chosen = rewards_A
    rewards_rejected = rewards_B

    if tied_threshold is None:
        nontied_mask = torch.ones_like(chosen_label, dtype=torch.float32).to(
            rewards_A.device
        )
    else:
        nontied_mask = (
            torch.abs(
                (choice_dist[:, 0] - choice_dist[:, 1]) / torch.sum(choice_dist, dim=-1)
            )
            > tied_threshold
        )
    return (
        rewards_chosen,
        rewards_rejected,
        nontied_mask,
    )

class PartialEmbeddingUpdateCallback(TrainerCallback):
    """Keep all input-embedding rows fixed except the special token rows.

    The special token (``<|Reward|>``) must be trainable so that its embedding
    and readout representation can specialise, but the other ~151k vocabulary
    rows should not move during reward-head training.  A gradient hook in
    :meth:`VLMRewardTrainer.create_optimizer` zeros gradients for non-special
    rows and the optimizer gives the embedding its own parameter group; this
    callback additionally restores the frozen rows after every step, which
    protects against optimizer momentum / weight decay touching them.
    """

    def __init__(self, special_token_ids, tokenizer):
        super().__init__()
        self.special_token_ids = special_token_ids
        self.tokenizer = tokenizer
        self.orig_embeds_params = None

    def on_train_begin(self, args, state, control, **kwargs):
        """Snapshot all vocabulary rows on CPU before the first optimizer step."""
        model = kwargs.get("model")
        self.orig_embeds_params = model.get_input_embeddings().weight.detach().cpu().clone()

    def on_step_end(self, args, state, control, **kwargs):
        """Restore the snapshot while keeping the newly updated special rows."""
        model = kwargs.get("model")
        weight = model.get_input_embeddings().weight

        with torch.no_grad():
            saved_special = weight[self.special_token_ids].detach().clone()
            weight.copy_(self.orig_embeds_params)
            weight[self.special_token_ids] = saved_special

class VLMRewardTrainer(Trainer):
    """Train on ordered pairs while keeping each candidate forward independent.

    The collator supplies four batches (two candidates × two prompts). Each
    candidate yields a fused [B, 2] tensor. Only the loss sees both sides.
    """

    def __init__(self, loss_type="regular", loss_hyperparameters=None, tied_threshold=None,
                 visualization_steps=500, max_viz_samples=4, rm_head_type="single_head", peft_config=None, *args, **kwargs):
        super(VLMRewardTrainer, self).__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.tied_threshold = tied_threshold
        self.loss_hyperparameters = loss_hyperparameters or {}
        self.visualization_steps = visualization_steps
        self.max_viz_samples = max_viz_samples
        self.rm_head_type = rm_head_type

    def get_eval_dataloader(
        self, eval_dataset: Optional[Union[str, Dataset]] = None
    ) -> DataLoader:
        """
        Returns the evaluation [`~torch.utils.data.DataLoader`].

        Subclass and override this method if you want to inject some custom behavior.

        Args:
            eval_dataset (`str` or `torch.utils.data.Dataset`, *optional*):
                If a `str`, will use `self.eval_dataset[eval_dataset]` as the evaluation dataset. If a `Dataset`, will override `self.eval_dataset` and must implement `__len__`. If it is a [`~datasets.Dataset`], columns not accepted by the `model.forward()` method are automatically removed.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        # If we have persistent workers, don't do a fork bomb especially as eval datasets
        # don't change during training
        dataloader_key = eval_dataset if isinstance(eval_dataset, str) else "eval"
        if (
            hasattr(self, "_eval_dataloaders")
            and dataloader_key in self._eval_dataloaders
            and self.args.dataloader_persistent_workers
        ):
            return self.accelerator.prepare(self._eval_dataloaders[dataloader_key])

        eval_dataset = (
            self.eval_dataset[eval_dataset]
            if isinstance(eval_dataset, str)
            else eval_dataset if eval_dataset is not None else self.eval_dataset
        )

        data_collator = self.data_collator

        if is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            eval_dataset = self._remove_unused_columns(
                eval_dataset, description="evaluation"
            )
        else:
            data_collator = self._get_collator_with_removed_columns(
                data_collator, description="evaluation"
            )

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(eval_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_eval_sampler(eval_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        # accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version
        eval_dataloader = DataLoader(eval_dataset, **dataloader_params)
        if self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = eval_dataloader
            else:
                self._eval_dataloaders = {dataloader_key: eval_dataloader}

        return self.accelerator.prepare(eval_dataloader)

    def create_optimizer(self):
        """Build the optimizer with per-component learning rates.

        The base config uses three learning rates: the LoRA backbone at
        ``learning_rate``, the FP32 reward heads at ``rm_head_lr``, and the
        special-token embedding row at ``special_token_lr``.  Optional
        ``vision_lr`` / ``merger_lr`` groups are kept for ablations.

        The embedding matrix is removed from the decay/weight-decay groups,
        its non-special gradients are masked to zero, and it is re-added as a
        single parameter group with ``special_token_lr``.  This is the second
        half of the selective-update mechanism described in
        :class:`PartialEmbeddingUpdateCallback`.
        """
        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []
            rm_head_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [
                    name
                    for name, _ in opt_model.named_parameters()
                    if "visual" in name and "merger" not in name
                ]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [
                    name for name, _ in opt_model.named_parameters() if "merger" in name
                ]
                
            if self.args.rm_head_lr is not None:
                lr_mapper["rm_head"] = self.args.rm_head_lr
                rm_head_parameters = [
                    name for name, _ in opt_model.named_parameters() if "rm_head" in name
                ]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters + rm_head_parameters

                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n in decay_parameters
                                and n not in special_lr_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (
                                n not in decay_parameters
                                and n not in special_lr_parameters
                                and p.requires_grad
                            )
                        ],
                        "weight_decay": 0.0,
                    },
                ]

                if visual_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n in decay_parameters
                                        and n in visual_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                            },
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n not in decay_parameters
                                        and n in visual_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                            },
                        ]
                    )

                if merger_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n in decay_parameters
                                        and n in merger_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                            },
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n not in decay_parameters
                                        and n in merger_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                            },
                        ]
                    )
                
                if rm_head_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n in decay_parameters
                                        and n in rm_head_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.rm_head_lr,
                            },
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if (
                                        n not in decay_parameters
                                        and n in rm_head_parameters
                                        and p.requires_grad
                                    )
                                ],
                                "weight_decay": 0.0,
                                "lr": self.args.rm_head_lr,
                            },
                        ]
                    )

            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            # Locate the added special token ids on either the PEFT wrapper or
            # the underlying model.  When present, the embedding matrix becomes
            # a dedicated parameter group with its own learning rate.
            special_token_ids = getattr(self.model, "special_token_ids", None)
            if special_token_ids is None and hasattr(self.model, "model"):
                special_token_ids = getattr(self.model.model, "special_token_ids", None)

            if special_token_ids:
                special_token_embeddings = opt_model.get_input_embeddings().weight

                special_token_embeddings.requires_grad = True
                _sp_ids = list(special_token_ids)

                # Hooked gradient mask: only rows used by <|Reward|> receive
                # updates, even though the whole embedding matrix is a single
                # leaf parameter.
                def _mask_non_special_embed_grad(grad):
                    if grad is None:
                        return None
                    masked = torch.zeros_like(grad)
                    masked[_sp_ids] = grad[_sp_ids]
                    return masked

                special_token_embeddings.register_hook(_mask_non_special_embed_grad)
                for group in optimizer_grouped_parameters:
                    group["params"] = [
                        p for p in group["params"] if id(p) != id(special_token_embeddings)
                    ]

                optimizer_grouped_parameters.extend(
                    [
                        {
                            "params": [special_token_embeddings],
                            "lr": self.args.special_token_lr,
                            "weight_decay": 0.0,
                        },
                    ]
                )

            optimizer_grouped_parameters = [
                g for g in optimizer_grouped_parameters if len(g["params"]) > 0
            ]

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args, opt_model
            )

            self.optimizer = optimizer_cls(
                optimizer_grouped_parameters, **optimizer_kwargs
            )

        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        r"""Compute a pairwise loss from two independent pointwise scores.

        For each preferred/rejected pair the collator supplies two pointwise
        candidate batches.  The model returns ``rewards_A`` and ``rewards_B`` of
        shape ``[B, output_dim]``; for the released recipe each row is
        ``[mu, log_sigma]`` fused over the Instruction Following and Visual
        Quality heads.  A is the chosen side and B is the rejected side.

        The ``uncertainty`` loss (used by the Pure-LoRA config) is

        .. math::

            d = \mu_A - \mu_B, \quad
            s = \sqrt{\sigma_A^2 + \sigma_B^2}, \quad
            \epsilon \sim \mathcal{N}(0, s^2), \quad
            L = \mathbb{E}_{\epsilon}[-\log \operatorname{sigmoid}(d + \epsilon)]

        It is estimated with 1,000 Monte Carlo draws per pair.  The variance
        parameter therefore enters the training objective; it is not used as a
        standalone confidence filter in this repository.
        """
        if self.rm_head_type == "ranknet":
            rewards_A = model(return_dict=True, **inputs["batch_1"])["logits"]  ### [batch, 2]
            rewards_B = model(return_dict=True, **inputs["batch_2"])["logits"]  ### [batch, 2]
        elif self.rm_head_type == "ranknet_multi_head" or self.rm_head_type == "ranknet_share_head" or self.rm_head_type == "ranknet_multi_head_regression":
            # A-side (chosen) 
            rewards_A = model(return_dict=True,
                            batch_dim1=inputs["batch_1_dim1"],
                            batch_dim2=inputs["batch_1_dim2"])["logits"]  # fused [B, out_dim]

            # B-side (rejected)
            rewards_B = model(return_dict=True,
                            batch_dim1=inputs["batch_2_dim1"],
                            batch_dim2=inputs["batch_2_dim2"])["logits"]
        
        # Log to TensorBoard for visualization
        if (hasattr(self.state, 'global_step') and 
            self.state.global_step % self.visualization_steps == 0 and
            self.state.global_step > 0):
            # Pass the original inputs which should contain the text prompts
            self._log_training_visualization(inputs, rewards_A, rewards_B)
        
        # Calculate loss, optionally modulate with margin.  For the
        # multi-head path ``rewards_*`` are [B, 2] = [mu, log_sigma]; for the
        # ranknet single-head path they have shape [B, output_dim].
        (
            rewards_chosen,
            rewards_rejected,
            nontied_mask,
        ) = _convert_A_B_to_chosen_rejected(
            rewards_A,
            rewards_B,
            tied_threshold=self.tied_threshold,
        )

        if self.loss_type == "bt":
            # Standard Bradley-Terry: -log sigmoid(score_chosen - score_rejected).
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected)
            out_mask = nontied_mask
            loss = loss * out_mask
            loss = loss.mean()
        elif self.loss_type == "likelihood_displacement":
            # Bradley-Terry with a learned/scaled rejected score (tau).
            loss = -nn.functional.logsigmoid(rewards_chosen - self.loss_hyperparameters['tau'] * rewards_rejected)
            out_mask = nontied_mask
            loss = loss * out_mask
            loss = loss.mean()
        elif self.loss_type == "constant_margin":
            # Bradley-Terry with a fixed margin of 0.57.
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - 0.57)
            out_mask = nontied_mask
            loss = loss * out_mask
            loss = loss.mean()
        elif self.loss_type == "reg":
            # Regression alternative: fit the mean channels to the 1-8 human
            # overall scores after centring at 4.5.
            mean_chosen = rewards_A[:, 0]
            mean_rejected = rewards_B[:, 0]
            rewards = torch.stack([mean_chosen, mean_rejected], dim=1)  # [B, 2]

            scores = torch.stack([inputs["A_scores_overall"], inputs["B_scores_overall"]], dim=1)
            scores = scores - 4.5  # rescale 1..8 to -3.5..3.5
            loss = nn.functional.mse_loss(rewards, scores, reduction="none")
            out_mask = torch.ones_like(nontied_mask, dtype=torch.float32).to(
                rewards_A.device
            )
            loss = loss * out_mask
            loss = loss.mean()
        elif self.loss_type == "btt":
            # Bradley-Terry-With-Ties: separate likelihoods for strong
            # preferences and ties, with nuisance parameter k = 5.
            k = 5.0
            log_k = math.log(k)
            log_k2_sub_1 = math.log(k**2 - 1)
            bt_loss = -nn.functional.logsigmoid(
                rewards_chosen - rewards_rejected - log_k
            )
            same_loss = (
                -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - log_k)
                - nn.functional.logsigmoid(rewards_rejected - rewards_chosen - log_k)
                - log_k2_sub_1
            )
            loss = bt_loss * nontied_mask.float() + same_loss * (
                1 - nontied_mask.float()
            )
            out_mask = torch.ones_like(nontied_mask, dtype=torch.float32).to(
                rewards_A.device
            )  # [B, 1]
            loss = loss * out_mask

            loss = loss.mean()
        elif self.loss_type == "uncertainty":
            # Uncertainty-aware Bradley-Terry (the configured loss):
            #   d = mu_A - mu_B
            #   s = sqrt(sigma_A^2 + sigma_B^2)
            #   L = E_{eps ~ N(0, s^2)}[-log sigmoid(d + eps)]
            # The head stores log_sigma, so sigma = exp(channel 1).
            batch_size = rewards_A.shape[0]
            mean_chosen = rewards_A[:, 0]
            mean_rejected = rewards_B[:, 0]
            sigma_chosen = torch.exp(rewards_A[:, 1])
            sigma_rejected = torch.exp(rewards_B[:, 1])

            mean_z = mean_chosen - mean_rejected
            sigma_z = torch.sqrt(sigma_chosen**2 + sigma_rejected**2)

            # 1,000 Monte Carlo draws per pair.  logsigmoid below keeps the
            # objective numerically stable for large positive/negative z.
            z_samples = torch.randn(batch_size, 1000).to(sigma_z.device).to(
                torch.float16
            ) * sigma_z.unsqueeze(1).repeat(1, 1000) + mean_z.unsqueeze(1).repeat(
                1, 1000
            )
            loss = -torch.nn.functional.logsigmoid(z_samples).mean()
        elif self.loss_type == "uncertainty_with_margin":
            # Same estimator with a fixed margin: -log sigmoid(d + eps - 0.57).
            margin = 0.57
            batch_size = rewards_A.shape[0]
            mean_chosen = rewards_A[:, 0]
            mean_rejected = rewards_B[:, 0]
            sigma_chosen = torch.exp(rewards_A[:, 1])
            sigma_rejected = torch.exp(rewards_B[:, 1])
            mean_z = mean_chosen - mean_rejected
            sigma_z = torch.sqrt(sigma_chosen**2 + sigma_rejected**2)

            z_samples = torch.randn(batch_size, 1000).to(sigma_z.device).to(
                torch.float16
            ) * sigma_z.unsqueeze(1).repeat(1, 1000) + mean_z.unsqueeze(1).repeat(
                1, 1000
            )
            # The only change is here: subtract the margin from the samples
            loss = -torch.nn.functional.logsigmoid(z_samples - margin).mean()
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented.")


        if return_outputs:
            return loss, {
                "rewards_A": rewards_A,
                "rewards_B": rewards_B,
            }
        return loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys=None,
    ):
        """Run one eval batch and return (loss, logits, labels).

        The logged logits are ``[B, 2]`` containing the mean scores for the A
        and B candidates.  For the uncertainty loss only channel 0 is kept;
        the uncertainty channel is intentionally not part of the accuracy
        metric.
        """
        model.eval()
        inputs = self._prepare_inputs(inputs)
        if ignore_keys is None:
            if hasattr(self.model, "config"):
                ignore_keys = getattr(
                    self.model.config, "keys_to_ignore_at_inference", []
                )
            else:
                ignore_keys = []

        with torch.no_grad():
            loss, logits_dict = self.compute_loss(model, inputs, return_outputs=True)

        if prediction_loss_only:
            return (loss, None, None)
        loss = loss.detach()
        logits = tuple(v for k, v in logits_dict.items() if k not in ignore_keys)
        logits = nested_detach(logits)
        if self.loss_type != "uncertainty":
            logits = torch.cat(logits, dim=1)  # [B, 2]
        else:
            logits = torch.cat([p[:, [0]] for p in logits], dim=1)

        labels = torch.ones((logits.shape[0], 1)).to(logits.device)

        return loss, logits, labels

    def _log_training_visualization(self, inputs, rewards_A, rewards_B):
        """Log a few training candidates and aggregate score statistics.

        This is a debugging aid controlled by ``visualization_steps``; it is
        best-effort and never affects the optimisation objective.
        """
        try:
            # Get tensorboard writer from trainer
            writer = None
            if hasattr(self, 'log_metrics'):
                # Try to get the writer from the logger
                if hasattr(self.args, 'report_to') and 'tensorboard' in self.args.report_to:
                    from torch.utils.tensorboard import SummaryWriter
                    if not hasattr(self, '_tb_writer'):
                        self._tb_writer = SummaryWriter(log_dir=self.args.logging_dir)
                    writer = self._tb_writer
            
            if writer is None:
                return
            
            step = self.state.global_step
            batch_size = min(len(rewards_A), self.max_viz_samples)
            
            # Log scalar metrics
            for i in range(batch_size):
                score_A = rewards_A[i].float().detach().cpu().numpy()
                score_B = rewards_B[i].float().detach().cpu().numpy()
                
                # Convert to float for logging
                score_A_val = float(score_A.mean()) if score_A.ndim > 0 else float(score_A)
                score_B_val = float(score_B.mean()) if score_B.ndim > 0 else float(score_B)
                score_diff = score_A_val - score_B_val
                
                writer.add_scalar(f'train_viz/sample_{i}/score_A', score_A_val, step)
                writer.add_scalar(f'train_viz/sample_{i}/score_B', score_B_val, step)
                writer.add_scalar(f'train_viz/sample_{i}/score_diff', score_diff, step)
                
                try:
                    # Get image data from inputs
                    image_src = inputs['image_1'][i][0] if 'image_1' in inputs else None
                    image_A = inputs['image_1'][i][1] if 'image_1' in inputs else None
                    image_B = inputs['image_2'][i][1] if 'image_2' in inputs else None
                    
                    # Get prompt text from the original batch (now properly stored)
                    prompt_A = inputs.get('text_1', ['Unknown prompt'])[i] if 'text_1' in inputs else 'Unknown prompt'
                    
                    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 8))

                    fig.text(0.05, 0.05, f'Prompt:\n{prompt_A[:200]}{"..." if len(prompt_A) > 200 else ""}', 
                                 ha='left', va='bottom', fontsize=8, wrap=True,
                                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
                    
                    img_src_np = np.array(image_src)
                    if img_src_np.ndim == 3 and img_src_np.shape[0] == 3:  # CHW format
                        img_src_np = np.transpose(img_src_np, (1, 2, 0))
                    img_src_np = np.clip(img_src_np, 0, 1)  # Ensure values are in [0,1]
                    axes[0].imshow(img_src_np)

                    img_A_np = np.array(image_A)
                    if img_A_np.ndim == 3 and img_A_np.shape[0] == 3:  # CHW format
                        img_A_np = np.transpose(img_A_np, (1, 2, 0))
                    img_A_np = np.clip(img_A_np, 0, 1)  # Ensure values are in [0,1]
                    axes[1].imshow(img_A_np)
                    axes[1].set_title(f'Image A - Score: {score_A_val:.3f}')
                    axes[1].axis('off')
                    
                    img_B_np = np.array(image_B)
                    if img_B_np.ndim == 3 and img_B_np.shape[0] == 3:  # CHW format
                        img_B_np = np.transpose(img_B_np, (1, 2, 0))
                    img_B_np = np.clip(img_B_np, 0, 1)  # Ensure values are in [0,1]
                    axes[2].imshow(img_B_np)
                
                    axes[2].set_title(f'Image B - Score: {score_B_val:.3f}')
                    axes[2].axis('off')
                    
                    # Add prediction info
                    winner = "A" if score_diff > 0 else "B"
                    plt.suptitle(f'Step {step} - Sample {i} | Predicted Winner: Image {winner} | Diff: {score_diff:.3f}', fontsize=14)
                    plt.tight_layout()

                    # Log figure to tensorboard
                    writer.add_figure(f'train_viz/sample_{i}_comparison', fig, step)
                    plt.close(fig)
                except Exception as viz_error:
                    print(f"Warning: Could not extract images for visualization: {viz_error}")
                    continue

            # Log aggregate statistics
            all_scores_A = rewards_A.float().detach().cpu().numpy()
            all_scores_B = rewards_B.float().detach().cpu().numpy()
            
            writer.add_histogram('train_viz/all_scores_A', all_scores_A, step)
            writer.add_histogram('train_viz/all_scores_B', all_scores_B, step)
            writer.add_scalar('train_viz/mean_score_A', float(all_scores_A.mean()), step)
            writer.add_scalar('train_viz/mean_score_B', float(all_scores_B.mean()), step)
            writer.add_scalar('train_viz/mean_score_diff', float((all_scores_A - all_scores_B).mean()), step)
            
        except Exception as e:
            print(f"Error in training visualization: {e}")

    def _save_checkpoint(self, model, trial):
        """Save PEFT/LoRA checkpoints, optionally with non-LoRA trainables.

        The PixRM checkpoint has two parts: ``adapter_model.safetensors`` for
        LoRA and ``non_lora_state_dict.pth`` for reward heads / special-token
        parameters (when ``save_full_model`` is False).  ``save_full_model``
        switches to a single full ``model.pth`` for offline compression.
        """
        if isinstance(self.model, PeftModel):
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is None and trial is None:
                self.store_flos()

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)
            os.makedirs(output_dir, exist_ok=True)

            self.save_model(output_dir, _internal_call=True)

            if not self.args.save_full_model and self.args.should_save:
                non_lora_weights = get_peft_state_non_lora_maybe_zero_3(
                    self.model.named_parameters(), require_grad_only=True
                )
                torch.save(
                    non_lora_weights,
                    os.path.join(output_dir, "non_lora_state_dict.pth"),
                )

            if not self.args.save_only_model:
                # Save optimizer and scheduler
                self._save_optimizer_and_scheduler(output_dir)
                # Save RNG state
                self._save_rng_state(output_dir)

            if self.args.should_save:
                self._rotate_checkpoints(use_mtime=False, output_dir=run_dir)

        else:
            super()._save_checkpoint(model, trial)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """Persist the model, tokenizer, and training arguments.

        Kept as an override of the Trainer hook because PixRM checkpoints can
        hold a PEFT adapter, the FP32 reward heads, and the special-token
        embedding rows in addition to the backbone weights.
        """
        # If we are executing this function, we are the process zero, so we don't check for that.
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")

        supported_classes = (
            (PreTrainedModel,)
            if not is_peft_available()
            else (PreTrainedModel, PeftModel)
        )
        # Save a trained model and configuration using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        if not isinstance(self.model, supported_classes):
            if state_dict is None:
                state_dict = self.model.state_dict()

            if isinstance(self.accelerator.unwrap_model(self.model), supported_classes):
                self.accelerator.unwrap_model(self.model).save_pretrained(
                    output_dir,
                    state_dict=state_dict,
                    safe_serialization=self.args.save_safetensors,
                )
            else:
                logger.info(
                    "Trainer.model is not a `PreTrainedModel`, only saving its state dict."
                )
                if self.args.save_safetensors:
                    safetensors.torch.save_file(
                        state_dict,
                        os.path.join(output_dir, SAFE_WEIGHTS_NAME),
                        metadata={"format": "pt"},
                    )
                else:
                    torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        else:
            if state_dict is None:
                state_dict = self.model.state_dict()
            if not self.args.save_full_model:
                state_dict = {k: v for k, v in state_dict.items() if "wte" not in k}
                self.model.save_pretrained(
                    output_dir,
                    state_dict=state_dict,
                    safe_serialization=self.args.save_safetensors,
                )
            else:
                torch.save(state_dict, os.path.join(output_dir, "model.pth"))

        tok = getattr(self, "tokenizer", None) or getattr(self, "processing_class", None)
        if tok is not None:
            os.makedirs(os.path.join(output_dir, "tokenizer"), exist_ok=True)
            tok.save_pretrained(os.path.join(output_dir, "tokenizer"))

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))


def compute_multi_attr_accuracy(eval_pred, metainfo_idxs=None) -> Dict[str, float]:
    """Compute preference accuracy from evaluation predictions.

    ``predictions`` is ``[N, 2]`` with columns ``(score_A, score_B)`` and
    ``labels`` is ``[N, 1]`` (the prediction_step sentinel labels).  A pair is
    correct when the chosen/A score is strictly greater than the rejected/B
    score; ties are not counted as correct.  Keys are ``Acc``,
    ``R_chosen_avg`` and ``R_rejected_avg``.
    """
    predictions, labels = eval_pred
    metrics = {}

    pred_curr = predictions
    label_curr = labels.squeeze(1)
    total_count = np.sum(label_curr != 0)

    rewards_chosen = pred_curr[:, 0]
    rewards_rejected = pred_curr[:, 1]

    rewards_chosen_avg = np.sum(rewards_chosen) / total_count
    rewards_rejected_avg = np.sum(rewards_rejected) / total_count

    accuracy = np.sum(rewards_chosen > rewards_rejected) / total_count

    metrics.update(
        {
            f"Acc": accuracy,
            f"R_chosen_avg": rewards_chosen_avg,
            f"R_rejected_avg": rewards_rejected_avg,
        }
    )
    return metrics
