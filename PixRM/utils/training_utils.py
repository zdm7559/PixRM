"""Checkpoint loading, state-dict gathering, and LoRA target discovery."""

import glob
import os

import torch
import safetensors.torch

__all__ = [
    "get_peft_state_non_lora_maybe_zero_3",
    "load_model_from_checkpoint",
    "find_target_linear_names",
]


def maybe_zero_3(param, ignore_status=False, name=None):
    """Detach a parameter to CPU, gathering it first when ZeRO-3 partitions it.

    ZeRO-2 keeps full parameter shards, but the helper is a no-op on the normal
    path and keeps checkpoints compatible with a future ZeRO-3 run.
    """
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(
                    f"Parameter {name} is not available in ZeRO-3, please check the ZeRO-3 status."
                )
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    """Collect non-LoRA parameters (reward heads, special-token rows, etc.).

    ``named_params`` is the result of ``model.named_parameters()``.  The return
    value is a CPU state dict containing every parameter whose name does not
    contain ``"lora_"`` and (by default) that is trainable.
    """
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {
        k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()
    }
    return to_return


def _insert_adapter_name_into_state_dict(
    state_dict: dict[str, torch.Tensor], adapter_name: str, parameter_prefix: str
) -> dict[str, torch.Tensor]:
    """Remap PEFT state-dict keys by inserting the adapter name."""
    peft_model_state_dict = {}
    for key, val in state_dict.items():
        if parameter_prefix in key:
            suffix = key.split(parameter_prefix)[1]
            if "." in suffix:
                suffix_to_replace = ".".join(suffix.split(".")[1:])
                key = key.replace(
                    suffix_to_replace, f"{adapter_name}.{suffix_to_replace}"
                )
            else:
                key = f"{key}.{adapter_name}"
            peft_model_state_dict[key] = val
        else:
            peft_model_state_dict[key] = val
    return peft_model_state_dict


def load_model_from_checkpoint(model, checkpoint_dir, checkpoint_step):
    """Load the latest (or a specific) ``checkpoint-*`` into ``model``.

    Two on-disk layouts are supported:

    * full checkpoint: ``model.pth`` contains the whole state dict;
    * LoRA checkpoint: ``adapter_model.safetensors`` +
      ``non_lora_state_dict.pth`` (reward heads and special-token parameters).

    Returns the model and the loaded step as a string.
    """
    checkpoint_paths = glob.glob(os.path.join(checkpoint_dir, "checkpoint-*"))
    checkpoint_paths.sort(key=lambda x: int(x.split("-")[-1]), reverse=True)
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoint-* directory found under {checkpoint_dir}")

    if checkpoint_step is None or checkpoint_step == -1:
        # Get the latest checkpoint.
        checkpoint_path = checkpoint_paths[0]
        print(
            f"===> Checkpoint step is not provided, using the latest checkpoint: {checkpoint_path}"
        )
    else:
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint-{checkpoint_step}")
        if checkpoint_path not in checkpoint_paths:
            checkpoint_path = checkpoint_paths[0]
            print(
                f"===> Checkpoint step {checkpoint_step} not found, using the latest checkpoint: {checkpoint_path}"
            )
        else:
            print(
                f"===> Checkpoint step {checkpoint_step} found, using the specified checkpoint: {checkpoint_path}"
            )

    checkpoint_step = checkpoint_path.split("checkpoint-")[-1].split("/")[0]

    full_ckpt = os.path.join(checkpoint_path, "model.pth")
    lora_ckpt = os.path.join(checkpoint_path, "adapter_model.safetensors")
    non_lora_ckpt = os.path.join(checkpoint_path, "non_lora_state_dict.pth")
    if os.path.exists(full_ckpt):
        model_state_dict = torch.load(full_ckpt, map_location="cpu")
        model.load_state_dict(model_state_dict)
    else:
        lora_state_dict = safetensors.torch.load_file(lora_ckpt)
        non_lora_state_dict = torch.load(non_lora_ckpt, map_location="cpu")

        lora_state_dict = _insert_adapter_name_into_state_dict(
            lora_state_dict, adapter_name="default", parameter_prefix="lora_"
        )

        model_state_dict = model.state_dict()
        model_state_dict.update(non_lora_state_dict)
        model_state_dict.update(lora_state_dict)
        model.load_state_dict(model_state_dict)

    return model, checkpoint_step


def find_target_linear_names(
    model, num_lora_modules=-1, lora_namespan_exclude=None, verbose=False
):
    """Return names of Linear/Embedding modules that should receive LoRA adapters.

    ``lora_namespan_exclude`` is matched as a substring against the module name;
    for example the Pure-LoRA config excludes ``lm_head``, ``rm_head`` and
    ``embed_tokens`` so those parameters are handled outside the adapters.
    A positive ``num_lora_modules`` keeps the last N matches.
    """
    lora_namespan_exclude = lora_namespan_exclude or []
    linear_cls = torch.nn.Linear
    embedding_cls = torch.nn.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue

        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names
