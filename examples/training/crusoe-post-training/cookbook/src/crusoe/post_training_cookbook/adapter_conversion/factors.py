"""A Crusoe adapter's LoRA factors in memory, keyed by the base checkpoint's parameter names, for a
loader that merges them into the base as it loads; nothing is written, and shared factors are never copied."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from crusoe.post_training_cookbook.adapter_conversion.checkpoint import (
    VERIFIED_MODEL_TYPES,
    BaseCheckpoint,
    base_config,
    verified_base,
)
from crusoe.post_training_cookbook.adapter_conversion.config import peft_fields, read_adapter_config
from crusoe.post_training_cookbook.adapter_conversion.errors import AdapterConversionError
from crusoe.post_training_cookbook.adapter_conversion.layout import (
    _DOWN_SIDE,
    _GATE_SIDE,
    _GDN_FUSED,
    _GDN_QKV,
    _GDN_Z,
    _MAMBA_IN,
    _MAMBA_X,
    _MAMBA_Z,
    _STACKED_PARAMETERS,
    _UP_SIDE,
    PEFT_PREFIX,
    AdapterLayoutError,
    _base_experts,
    _checkpoint_projection,
    _ExpertFactor,
    _pair,
    _side,
    _sort,
    gdn_qkv_rows,
    mamba_block_b,
    mamba_halves,
)
from crusoe.post_training_cookbook.adapter_conversion.safetensors_io import (
    StoredTensor,
    adapter_weight_files,
    read_tensors,
)

#: The config key naming the factors' stored dtype (e.g. "BF16"); arrays hold its bits as unsigned integers.
FACTOR_DTYPE = "factor_dtype"
#: A Crusoe export's own record, beside its weights (a gateway download does not carry it).
EXPORT_RECORD = "tinker_meta.json"
_WEIGHT = ".weight"
#: Key fragments only the service's sampler layout writes: a fused GDN projection and a split Mamba in_proj.
_NATIVE_MODULES = (".linear_attn.in_proj_qkvz.", ".mixer.x_proj.")

Factors = dict[str, dict[str, np.ndarray]]


def load_lora_factors(adapter_path: str, base_model: str) -> tuple[Factors, dict[str, Any]]:
    """({base parameter name: {"lora_A", "lora_B"}}, config) of the adapter at `adapter_path`; config holds r,
    lora_alpha, rank_pattern/alpha_pattern and FACTOR_DTYPE. Refuses a family outside VERIFIED_MODEL_TYPES."""
    adapter_dir = Path(adapter_path)
    base = verified_base(base_model)
    source = read_adapter_config(adapter_dir)
    loader = _Loader(base, read_tensors(adapter_weight_files(adapter_dir)))
    loader.load_all()
    config = {**peft_fields(source, loader.rank_pattern, base.name), FACTOR_DTYPE: loader.dtype}
    return loader.factors, config


def is_crusoe_post_training_adapter(adapter_path: str, base_model: str | None = None) -> bool:
    """Whether the adapter is a Crusoe export to convert (its record, or a layout only we write);
    with `base_model`, also that its family is verified, since look-alike layouts exist elsewhere."""
    if base_model is not None and base_config(base_model).get("model_type") not in VERIFIED_MODEL_TYPES:
        return False
    directory = Path(adapter_path)
    if (directory / EXPORT_RECORD).is_file():
        return True
    try:
        tensors = read_tensors(adapter_weight_files(directory))
    except (AdapterConversionError, OSError):
        return False  # no readable adapter weights here, so not an adapter of ours to convert
    return any(_native_only(name, tensor) for name, tensor in tensors.items())


def _native_only(name: str, tensor: StoredTensor) -> bool:
    return (
        not name.startswith(PEFT_PREFIX) or len(tensor.shape) == 3 or any(f in name for f in _NATIVE_MODULES)
    )


class _Loader:
    """Reads each adapter tensor once and lays its factors out under the base checkpoint's names."""

    def __init__(self, base: BaseCheckpoint, tensors: Mapping[str, StoredTensor]):
        dtypes = {tensor.dtype for tensor in tensors.values()}
        if len(dtypes) != 1:
            raise AdapterLayoutError(f"the adapter mixes factor dtypes {sorted(dtypes)}")
        self.dtype = dtypes.pop()
        self.base = base
        self.sorted = _sort(tensors)
        self.factors: Factors = {}
        self.rank_pattern: dict[str, int] = {}
        self._arrays: dict[tuple[Path, int], np.ndarray] = {}

    def load_all(self) -> None:
        for module in self.sorted.plain:
            self._plain(module)
        for parent in dict.fromkeys(parent for parent, _ in self.sorted.experts):
            projections = {
                projection: factors
                for (owner, projection), factors in self.sorted.experts.items()
                if owner == parent
            }
            if self.base.has_parameter(f"{parent}.{_STACKED_PARAMETERS[0]}"):
                self._stacked(parent, projections)
            else:
                self._per_expert(parent, projections)

    def _array(self, tensor: StoredTensor) -> np.ndarray:
        key = (tensor.path, tensor.start)
        if key not in self._arrays:
            self._arrays[key] = tensor.load()
        return self._arrays[key]

    def _add(self, name: str, lora_a: np.ndarray, lora_b: np.ndarray) -> None:
        if name in self.factors:
            raise AdapterLayoutError(f"two adapter modules map to one base parameter: {name}")
        self.factors[name] = {"lora_A": lora_a, "lora_B": lora_b}

    def _plain(self, module: str) -> None:
        if not self.base.has_module(module) and module.endswith((_MAMBA_Z, _MAMBA_X)):
            self._mamba(module)
            return
        lora_a, lora_b = _pair(module, self.sorted.plain[module])
        if module.endswith(_GDN_FUSED) and not self.base.has_module(module):
            qkv_rows, stem = gdn_qkv_rows(module, lora_b.shape, self.base), module[: -len(_GDN_FUSED)]
            shared_a, fused_b = self._array(lora_a), self._array(lora_b)
            self._add(stem + _GDN_QKV + _WEIGHT, shared_a, fused_b[:qkv_rows])
            self._add(stem + _GDN_Z + _WEIGHT, shared_a, fused_b[qkv_rows:])
            return
        if module == "lm_head" and self.base.tied_embeddings:
            # Merged into a tied head, the delta would change the input embeddings too.
            raise AdapterLayoutError("the base ties lm_head to its embeddings; its LoRA cannot be merged in")
        if not self.base.has_module(module):
            raise AdapterLayoutError(f"{module} is not a module of the base checkpoint")
        self._add(module + _WEIGHT, self._array(lora_a), self._array(lora_b))

    def _mamba(self, module: str) -> None:
        """gate_proj (z) and x_proj (x) as in_proj at their summed rank, as the PEFT file writes it."""
        stem = module[: -len(_MAMBA_Z)] if module.endswith(_MAMBA_Z) else module[: -len(_MAMBA_X)]
        plain = self.sorted.plain
        if stem + _MAMBA_Z not in plain or stem + _MAMBA_X not in plain:
            raise AdapterLayoutError(f"{module}: a Mamba in_proj LoRA needs both gate_proj and x_proj")
        if module.endswith(_MAMBA_X):
            return
        z_a, z_b, x_a, x_b = mamba_halves(stem, (plain[stem + _MAMBA_Z], plain[stem + _MAMBA_X]), self.base)
        rows = 2 * self.base.mamba.inner + self.base.mamba.tail
        lora_a = np.concatenate([self._array(z_a), self._array(x_a)])
        self._add(stem + _MAMBA_IN + _WEIGHT, lora_a, mamba_block_b(self._array(z_b), self._array(x_b), rows))
        self.rank_pattern[_MAMBA_IN.rsplit(".", 1)[-1]] = lora_a.shape[0]

    def _per_expert(self, parent: str, projections: Mapping[str, Mapping[str, _ExpertFactor]]) -> None:
        """Each expert's 2-D factors under the checkpoint's names; a shared factor is one array for all."""
        experts = _base_experts(parent, projections, self.base)
        for projection, factors in projections.items():
            name = _checkpoint_projection(parent, projection, self.base)
            lora_a, lora_b = (self._expert_views(factors[factor], experts) for factor in ("lora_A", "lora_B"))
            for expert in range(experts):
                if not self.base.has_module(f"{parent}.{expert}.{name}"):
                    raise AdapterLayoutError(
                        f"{parent}.{expert}.{name} is not a module of the base checkpoint"
                    )
                self._add(f"{parent}.{expert}.{name}{_WEIGHT}", lora_a[expert], lora_b[expert])

    def _expert_views(self, factor: _ExpertFactor, experts: int) -> list[np.ndarray]:
        if factor.numbered:
            return [self._array(factor.numbered[expert]) for expert in range(experts)]
        stacked = self._array(factor.stacked)
        if stacked.shape[0] == 1:
            return [stacked[0]] * experts
        return list(stacked)

    def _stacked(self, parent: str, projections: Mapping[str, Mapping[str, _ExpertFactor]]) -> None:
        """Experts the checkpoint stores stacked: [E, r, in] and [E, out, r] factors keyed by the stacked
        parameter, gate_up's B rows [gate; up]; a shared factor is a broadcast view, not a copy."""
        unknown = set(projections) - set(_GATE_SIDE + _UP_SIDE + _DOWN_SIDE)
        if unknown:
            raise AdapterLayoutError(
                f"{parent}: routed projections {sorted(unknown)} have no stacked parameter"
            )
        experts = _base_experts(parent, projections, self.base)
        gate, up, down = (_side(projections, names) for names in (_GATE_SIDE, _UP_SIDE, _DOWN_SIDE))
        if (gate is None) != (up is None):
            raise AdapterLayoutError(f"{parent}: a stacked gate_up_proj needs both gate and up factors")
        if gate is not None:
            lora_a = self._expert_stack(gate["lora_A"], experts)
            if not np.array_equal(lora_a, self._expert_stack(up["lora_A"], experts)):
                raise AdapterLayoutError(
                    f"{parent}: gate and up carry different lora_A, which one gate_up_proj cannot hold"
                )
            sides = [self._expert_stack(side["lora_B"], experts) for side in (gate, up)]
            self._add(f"{parent}.{_STACKED_PARAMETERS[0]}", lora_a, np.concatenate(sides, axis=1))
            self._forget(side["lora_B"] for side in (gate, up))
        if down is not None:
            self._add(
                f"{parent}.{_STACKED_PARAMETERS[1]}",
                self._expert_stack(down["lora_A"], experts),
                self._expert_stack(down["lora_B"], experts),
            )

    def _forget(self, factors: Iterable[_ExpertFactor]) -> None:
        """Drop cached reads of factors already copied out, so peak memory stays at the download's size."""
        for factor in factors:
            for tensor in [factor.stacked, *factor.numbered.values()]:
                if tensor is not None:
                    self._arrays.pop((tensor.path, tensor.start), None)

    def _expert_stack(self, factor: _ExpertFactor, experts: int) -> np.ndarray:
        if factor.numbered:
            return np.stack([self._array(factor.numbered[expert]) for expert in range(experts)])
        stacked = self._array(factor.stacked)
        return np.broadcast_to(stacked, (experts, *stacked.shape[1:])) if stacked.shape[0] == 1 else stacked
