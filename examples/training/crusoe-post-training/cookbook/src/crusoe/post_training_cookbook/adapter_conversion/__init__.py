"""A Crusoe adapter as standard PEFT (`write_peft_adapter`) or in-memory factors (`load_lora_factors`),
named against its base checkpoint; reads only the base's config.json and weight index, needs only numpy."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from crusoe.post_training_cookbook.adapter_conversion.checkpoint import (
    VERIFIED_MODEL_TYPES,
    BaseCheckpoint,
    BaseCheckpointError,
    UnsupportedModelError,
    base_config,
    base_weight_names,
    read_base,
    verified_base,
)
from crusoe.post_training_cookbook.adapter_conversion.config import (
    ADAPTER_CONFIG,
    peft_fields,
    read_adapter_config,
)
from crusoe.post_training_cookbook.adapter_conversion.errors import AdapterConversionError
from crusoe.post_training_cookbook.adapter_conversion.factors import (
    FACTOR_DTYPE,
    is_crusoe_post_training_adapter,
    load_lora_factors,
)
from crusoe.post_training_cookbook.adapter_conversion.layout import AdapterLayoutError, PeftPlan, plan_peft
from crusoe.post_training_cookbook.adapter_conversion.safetensors_io import (
    ADAPTER_WEIGHTS,
    SafetensorsFormatError,
    adapter_weight_files,
    read_tensors,
    write_tensors,
)

__all__ = [
    "AdapterConversionError",
    "AdapterLayoutError",
    "BaseCheckpoint",
    "BaseCheckpointError",
    "FACTOR_DTYPE",
    "SafetensorsFormatError",
    "UnsupportedModelError",
    "VERIFIED_MODEL_TYPES",
    "base_config",
    "base_weight_names",
    "is_crusoe_post_training_adapter",
    "load_lora_factors",
    "read_base",
    "verified_base",
    "write_peft_adapter",
]

_LOG = logging.getLogger(__name__)
#: Bases whose per-expert names transformers 5 + PEFT cannot map back after stacking the experts on load.
_EXPERTS_UNMAPPED_BY_HF_PEFT = frozenset({"nemotron_h"})
_EXPERTS_UNMAPPED_WARNING = (
    "This adapter names each routed expert as the base checkpoint does, which LoRA servers load. "
    "Hugging Face transformers 5 with PEFT stacks this model's experts on load and will not apply "
    "the routed-expert LoRA."
)


def write_peft_adapter(adapter_dir: Path, output_dir: Path, base: BaseCheckpoint) -> None:
    """`adapter_dir` as standard PEFT in a new `output_dir`: one weight file and a config of its targets."""
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; convert into a new directory")
    weight_files = adapter_weight_files(adapter_dir)
    plan = plan_peft(read_tensors(weight_files), base)
    config = {
        **peft_fields(read_adapter_config(adapter_dir), plan.rank_pattern, base.name),
        "target_modules": plan.target_modules,
    }
    if plan.target_parameters:
        config["target_parameters"] = plan.target_parameters
    partial = output_dir.with_name(f".{output_dir.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    try:
        write_tensors(plan.tensors, partial / ADAPTER_WEIGHTS)
        (partial / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2) + "\n")
        partial.rename(output_dir)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    _warn_if_experts_unmapped(plan, base)


def _warn_if_experts_unmapped(plan: PeftPlan, base: BaseCheckpoint) -> None:
    if plan.names_each_expert and base.model_type in _EXPERTS_UNMAPPED_BY_HF_PEFT:
        _LOG.warning(_EXPERTS_UNMAPPED_WARNING)
