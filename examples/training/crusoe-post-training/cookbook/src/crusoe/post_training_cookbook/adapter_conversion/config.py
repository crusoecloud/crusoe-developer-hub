"""An adapter's adapter_config.json: read from a download, and written as PEFT names it."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from crusoe.post_training_cookbook.adapter_conversion.layout import AdapterLayoutError

ADAPTER_CONFIG = "adapter_config.json"
_BASE_KEY = "base_model_name_or_path"
#: PEFT's own spelling of a plain LoRA adapter.
_PEFT_FIELDS = {"peft_type": "LORA", "use_dora": False, "modules_to_save": None}


def read_adapter_config(adapter_dir: Path) -> dict[str, Any]:
    """The download's adapter_config.json, refused without an integer rank and a numeric alpha."""
    path = adapter_dir / ADAPTER_CONFIG
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise AdapterLayoutError(f"cannot read the adapter's {path.name}: {error}") from error
    if not isinstance(config.get("r"), int) or not isinstance(config.get("lora_alpha"), int | float):
        raise AdapterLayoutError(f"the adapter's {path.name} has no integer r and numeric lora_alpha")
    return config


def peft_fields(source: dict[str, Any], rank_pattern: dict[str, int], base_name: str) -> dict[str, Any]:
    """The download's config with PEFT's fields, its patterns plus `rank_pattern` and alphas, and a base."""
    config = {
        **source,
        **_PEFT_FIELDS,
        "rank_pattern": {**(source.get("rank_pattern") or {}), **rank_pattern},
        "alpha_pattern": {**(source.get("alpha_pattern") or {}), **_alpha_pattern(source, rank_pattern)},
    }
    config[_BASE_KEY] = source.get(_BASE_KEY) or base_name
    config.pop("target_parameters", None)
    return config


def _alpha_pattern(source: dict[str, Any], rank_pattern: dict[str, int]) -> dict[str, int | float]:
    """Each re-ranked module's alpha, keeping its trained scale (alpha/r, or alpha/sqrt(r) under rsLoRA)."""
    pattern = {}
    for module, rank in rank_pattern.items():
        ratio = rank / source["r"]
        alpha = source["lora_alpha"] * (math.sqrt(ratio) if source.get("use_rslora") else ratio)
        pattern[module] = int(alpha) if float(alpha).is_integer() else alpha
    return pattern
