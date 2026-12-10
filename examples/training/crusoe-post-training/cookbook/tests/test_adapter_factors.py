"""load_lora_factors: every family's factors in memory under the base checkpoint's names, applying exactly
the ΔW the PEFT file applies, with shared factors referenced rather than copied."""

from __future__ import annotations

import json
import math
import re
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

import test_adapter_conversion as conversion
from crusoe.post_training_cookbook import adapter_conversion

PREFIX = "base_model.model."


def _floats(bits: np.ndarray) -> np.ndarray:
    """bf16 bits (as the loader returns them) widened to float64."""
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _pattern(patterns: dict, module: str, default: float) -> float:
    """PEFT's rank_pattern/alpha_pattern match, as SSD's fuser applies it."""
    return next((value for key, value in patterns.items() if re.match(rf"(.*\.)?({key})$", module)), default)


def _deltas(factors: dict, config: dict) -> dict[str, np.ndarray]:
    """Each base parameter's scaled ΔW, keyed as the PEFT file's targets (a stacked parameter per expert)."""
    deltas = {}
    for name, pair in factors.items():
        module = name.removesuffix(".weight")
        rank = _pattern(config["rank_pattern"], module, config["r"])
        alpha = _pattern(config["alpha_pattern"], module, config["lora_alpha"])
        scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
        lora_a, lora_b = _floats(pair["lora_A"]), _floats(pair["lora_B"])
        served = "model." + module.removeprefix("backbone.") if module.startswith("backbone.") else module
        if lora_a.ndim == 2:
            deltas[served] = scale * (lora_b @ lora_a)
            continue
        for expert in range(lora_a.shape[0]):
            deltas[f"{served}#{expert}"] = scale * (lora_b[expert] @ lora_a[expert])
    return deltas


def _download(tmp_path: Path, family: conversion.Family) -> tuple[str, str]:
    """(adapter, base) as load_lora_factors takes them."""
    base = conversion.write_base(tmp_path / "base", family.model_type, family.config, family.base_weights)
    adapter = conversion.write_adapter(tmp_path / "download", family.native, family.adapter_config)
    return str(adapter), str(base)


MERGEABLE = [row for row in conversion.FAMILIES if row.id != "qwen3.5-4b-tied-lm-head"]


@pytest.mark.parametrize("make_family", MERGEABLE)
def test_each_family_loads_the_delta_the_peft_file_applies(tmp_path, make_family):
    family = make_family()
    adapter, base = _download(tmp_path, family)
    adapter_conversion.write_peft_adapter(
        Path(adapter), tmp_path / "peft", adapter_conversion.verified_base(base)
    )

    factors, config = adapter_conversion.load_lora_factors(adapter, base)

    from_file, in_memory = conversion.scaled_deltas(tmp_path / "peft"), _deltas(factors, config)
    assert sorted(in_memory) == sorted(from_file)
    for target, delta in from_file.items():
        np.testing.assert_allclose(in_memory[target], delta, rtol=1e-12, atol=0, err_msg=target)
    assert config[adapter_conversion.FACTOR_DTYPE] == "BF16"
    assert config["rank_pattern"] == family.rank_pattern
    assert all(name.endswith(".weight") or name.endswith("_proj") for name in factors)
    assert not any(name.startswith(PREFIX) for name in factors)


def test_shared_factors_are_one_array_and_split_factors_are_views(tmp_path):
    deepseek, qwen = conversion._deepseek_v41(), conversion._qwen3_5_moe()
    deepseek_factors, _ = adapter_conversion.load_lora_factors(*_download(tmp_path / "deepseek", deepseek))
    qwen_factors, _ = adapter_conversion.load_lora_factors(*_download(tmp_path / "qwen", qwen))

    experts = [
        deepseek_factors[f"layers.0.ffn.experts.{e}.w1.weight"]["lora_A"] for e in range(conversion.EXPERTS)
    ]
    assert all(lora_a is experts[0] for lora_a in experts)
    gdn = "model.language_model.layers.1.linear_attn.in_proj_"
    qkv, z = qwen_factors[gdn + "qkv.weight"], qwen_factors[gdn + "z.weight"]
    assert qkv["lora_A"] is z["lora_A"]
    assert qkv["lora_B"].base is not None and qkv["lora_B"].base is z["lora_B"].base
    down = qwen_factors["model.language_model.layers.0.mlp.experts.down_proj"]["lora_B"]
    assert down.strides[0] == 0


def test_peak_memory_is_the_downloads_not_the_expanded_adapters(tmp_path):
    experts, rank, hidden, inter = 64, 8, 256, 128
    native = {}
    parent = f"{PREFIX}model.layers.0.mlp.experts"
    for projection, (rows, columns) in (
        ("w1", (inter, hidden)),
        ("w3", (inter, hidden)),
        ("w2", (hidden, inter)),
    ):
        shared_a = projection != "w2"
        native[f"{parent}.{projection}.lora_A.weight"] = conversion._factor(
            1 if shared_a else experts, rank, columns
        )
        native[f"{parent}.{projection}.lora_B.weight"] = conversion._factor(
            experts if shared_a else 1, rows, rank
        )
    weights = [
        f"model.layers.0.mlp.experts.{e}.{p}.weight"
        for e in range(experts)
        for p in ("gate_proj", "up_proj", "down_proj")
    ]
    base = conversion.write_base(tmp_path / "base", "glm4_moe", {}, weights)
    adapter = conversion.write_adapter(tmp_path / "download", native)
    native_bytes = sum(array.size * 2 for array in native.values())
    expanded_bytes = 3 * experts * (rank * hidden + inter * rank) * 2

    tracemalloc.start()
    adapter_conversion.load_lora_factors(str(adapter), str(base))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 1.5 * native_bytes
    assert expanded_bytes > 2.5 * native_bytes


@pytest.mark.parametrize(
    ("make_family", "record", "expected"),
    [
        pytest.param(conversion._deepseek_v41, False, True, id="unprefixed-keys"),
        pytest.param(conversion._nemotron_h, False, True, id="split-mamba-in-proj"),
        pytest.param(conversion._qwen3_5(tied=False), False, True, id="fused-gdn"),
        pytest.param(conversion.kimi_k25, False, False, id="already-standard-peft"),
        pytest.param(conversion.kimi_k25, True, True, id="export-record"),
    ],
)
def test_a_crusoe_adapter_is_recognized_from_its_headers(tmp_path, make_family, record, expected):
    adapter, _ = _download(tmp_path, make_family())
    if record:
        record = Path(adapter) / adapter_conversion.factors.EXPORT_RECORD
        record.write_text(json.dumps({"base_model": "org/base-model"}))

    assert adapter_conversion.is_crusoe_post_training_adapter(adapter) is expected


def test_a_converted_adapter_is_not_one_to_convert(tmp_path):
    adapter, base = _download(tmp_path, conversion._nemotron_h())
    adapter_conversion.write_peft_adapter(
        Path(adapter), tmp_path / "peft", adapter_conversion.verified_base(base)
    )

    assert not adapter_conversion.is_crusoe_post_training_adapter(str(tmp_path / "peft"))


def test_an_lm_head_lora_on_a_tied_base_is_refused_before_anything_is_merged(tmp_path):
    adapter, base = _download(tmp_path, conversion._qwen3_5(tied=True)())

    with pytest.raises(adapter_conversion.AdapterConversionError, match="ties lm_head"):
        adapter_conversion.load_lora_factors(adapter, base)


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        pytest.param("qwen3_5", True, id="verified-family"),
        pytest.param("qwen3_next", False, id="look-alike-family"),
    ],
)
def test_a_look_alike_layout_is_not_ours_on_an_unverified_base(tmp_path, model_type, expected):
    family = conversion._qwen3_5(tied=False)()
    family.model_type = model_type
    adapter, base = _download(tmp_path, family)

    assert adapter_conversion.is_crusoe_post_training_adapter(adapter, base) is expected
