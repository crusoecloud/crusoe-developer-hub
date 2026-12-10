"""A Crusoe adapter's tensors under the base checkpoint's PEFT names. Every move is exact: tensors are
sliced, copied or laid out anew, never recomputed."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from crusoe.post_training_cookbook.adapter_conversion.checkpoint import BaseCheckpoint
from crusoe.post_training_cookbook.adapter_conversion.errors import AdapterConversionError
from crusoe.post_training_cookbook.adapter_conversion.safetensors_io import (
    OutputTensor,
    StoredTensor,
    read_range,
)

PEFT_PREFIX = "base_model.model."
_KEY = re.compile(r"^(?:base_model\.model\.)?(?P<module>.+)\.(?P<factor>lora_A|lora_B)\.weight$")
_NUMBERED = re.compile(r"^(?P<parent>.+\.experts)\.(?P<expert>\d+)\.(?P<projection>\w+)$")
_STACKED = re.compile(r"^(?P<parent>.+\.experts)\.(?P<projection>\w+)$")
#: A projection's names, most specific first: the checkpoint keeps one of them.
_PROJECTION_NAMES = {
    "w1": ("w1", "gate_proj", "up_proj"),
    "w3": ("w3", "up_proj"),
    "w2": ("w2", "down_proj"),
    "gate_proj": ("gate_proj", "w1"),
    "up_proj": ("up_proj", "w3"),
    "down_proj": ("down_proj", "w2"),
}
_GATE_SIDE, _UP_SIDE, _DOWN_SIDE = ("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")
#: A stacked expert module's parameters in PEFT's target_parameters order; the last is the outer wrapper.
_STACKED_PARAMETERS = ("gate_up_proj", "down_proj")
_GDN_FUSED, _GDN_QKV, _GDN_Z = "linear_attn.in_proj_qkvz", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z"
_MAMBA_Z, _MAMBA_X, _MAMBA_IN = "mixer.gate_proj", "mixer.x_proj", "mixer.in_proj"
_FACTORS = ("lora_A", "lora_B")
#: Checkpoint roots servers rename on load, so the adapter carries the served name (model_type: old, new).
_SERVED_ROOTS = {"nemotron_h": ("backbone.", "model.")}


class AdapterLayoutError(AdapterConversionError):
    """The adapter cannot be written as standard PEFT for its base checkpoint."""


@dataclass(frozen=True)
class PeftPlan:
    """The PEFT tensors to write, and what adapter_config.json says of them."""

    tensors: list[OutputTensor]
    target_modules: list[str]
    target_parameters: list[str]
    #: Modules whose rank differs from the adapter's, as PEFT's `rank_pattern` keys them.
    rank_pattern: dict[str, int]
    #: Whether routed experts are written one module per expert, under the checkpoint's numbered names.
    names_each_expert: bool


@dataclass
class _ExpertFactor:
    """One factor of one routed projection: per expert, stacked [experts, ...], or shared [1, ...]."""

    numbered: dict[int, StoredTensor] = field(default_factory=dict)
    stacked: StoredTensor | None = None

    def add_numbered(self, expert: int, tensor: StoredTensor) -> None:
        if self.stacked is not None or expert in self.numbered:
            raise AdapterLayoutError(f"expert {expert} has two tensors for one factor")
        self.numbered[expert] = tensor

    def add_stacked(self, tensor: StoredTensor) -> None:
        if self.stacked is not None or self.numbered:
            raise AdapterLayoutError("a routed factor is both stacked and per expert")
        self.stacked = tensor


@dataclass
class _Sorted:
    """The adapter's tensors by kind, in first-seen order."""

    plain: dict[str, dict[str, StoredTensor]] = field(default_factory=dict)
    experts: dict[tuple[str, str], dict[str, _ExpertFactor]] = field(default_factory=dict)


def plan_peft(tensors: Mapping[str, StoredTensor], base: BaseCheckpoint) -> PeftPlan:
    """The PEFT layout of `tensors`, every target a module (or stacked parameter) of `base`."""
    sorted_tensors = _sort(tensors)
    planned: list[OutputTensor] = []
    rank_pattern: dict[str, int] = {}
    for module in sorted_tensors.plain:
        written = _plain_or_mamba(module, sorted_tensors.plain, base)
        if module.endswith(_MAMBA_Z) and written:
            rank_pattern[_MAMBA_IN.rsplit(".", 1)[-1]] = written[0].shape[0]
        planned += written
    parameters = []
    names_each_expert = False
    for parent in dict.fromkeys(parent for parent, _ in sorted_tensors.experts):
        projections = {
            projection: factors
            for (owner, projection), factors in sorted_tensors.experts.items()
            if owner == parent
        }
        if base.has_parameter(f"{parent}.{_STACKED_PARAMETERS[0]}"):
            written, wrapped = _stacked_experts(parent, projections, _base_experts(parent, projections, base))
            parameters += wrapped
        else:
            written = _per_expert(parent, projections, base)
            names_each_expert = True
        planned += written
    planned = _served_names(planned, base)
    _refuse_repeats(planned)
    targets = {_leaf(tensor.name) for tensor in planned if not tensor.name.endswith(_WRAPPER_SUFFIXES)}
    return PeftPlan(
        tensors=planned,
        target_modules=sorted(targets),
        target_parameters=list(dict.fromkeys(parameters)),
        rank_pattern=rank_pattern,
        names_each_expert=names_each_expert,
    )


_WRAPPER_SUFFIXES = tuple(
    f".experts{wrap}.{factor}.weight" for wrap in ("", ".base_layer") for factor in _FACTORS
)


def _refuse_repeats(planned: list[OutputTensor]) -> None:
    names = [tensor.name for tensor in planned]
    if len(set(names)) != len(names):
        repeated = sorted({name for name in names if names.count(name) > 1})
        raise AdapterLayoutError(f"two adapter modules map to one PEFT target: {repeated[:3]}")


def _served_names(planned: list[OutputTensor], base: BaseCheckpoint) -> list[OutputTensor]:
    if base.model_type not in _SERVED_ROOTS:
        return planned
    old, new = (PEFT_PREFIX + root for root in _SERVED_ROOTS[base.model_type])
    return [
        OutputTensor(new + tensor.name[len(old) :], tensor.dtype, tensor.shape, tensor.produce)
        if tensor.name.startswith(old)
        else tensor
        for tensor in planned
    ]


def _plain_or_mamba(
    module: str, plain: Mapping[str, Mapping[str, StoredTensor]], base: BaseCheckpoint
) -> list[OutputTensor]:
    """A module as it is, or a Mamba gate_proj written with its x_proj as in_proj (x_proj writes nothing)."""
    if base.has_module(module) or not module.endswith((_MAMBA_Z, _MAMBA_X)):
        return _plain_module(module, plain[module], base)
    stem = module[: -len(_MAMBA_Z)] if module.endswith(_MAMBA_Z) else module[: -len(_MAMBA_X)]
    if stem + _MAMBA_Z not in plain or stem + _MAMBA_X not in plain:
        raise AdapterLayoutError(f"{module}: a Mamba in_proj LoRA needs both gate_proj and x_proj")
    if module.endswith(_MAMBA_X):
        return []
    return _mamba_fused(stem, (plain[stem + _MAMBA_Z], plain[stem + _MAMBA_X]), base)


def _sort(tensors: Mapping[str, StoredTensor]) -> _Sorted:
    result = _Sorted()
    for name, tensor in tensors.items():
        match = _KEY.match(name)
        if match is None:
            raise AdapterLayoutError(f"{name} is not a LoRA factor (<module>.lora_A/lora_B.weight)")
        module, factor = match["module"], match["factor"]
        numbered, stacked = _NUMBERED.match(module), _STACKED.match(module)
        if numbered and len(tensor.shape) == 2:
            key = (numbered["parent"], numbered["projection"])
            result.experts.setdefault(key, {}).setdefault(factor, _ExpertFactor()).add_numbered(
                int(numbered["expert"]), tensor
            )
        elif stacked and len(tensor.shape) == 3:
            key = (stacked["parent"], stacked["projection"])
            result.experts.setdefault(key, {}).setdefault(factor, _ExpertFactor()).add_stacked(tensor)
        else:
            factors = result.plain.setdefault(module, {})
            if factor in factors:
                raise AdapterLayoutError(
                    f"{module}.{factor} is in the adapter twice (with and without the PEFT prefix?)"
                )
            factors[factor] = tensor
    return result


def _leaf(name: str) -> str:
    return _KEY.match(name)["module"].rsplit(".", 1)[-1]


def _peft_name(module: str, factor: str) -> str:
    return f"{PEFT_PREFIX}{module}.{factor}.weight"


def _pair(module: str, factors: Mapping[str, object]) -> tuple:
    if set(factors) != set(_FACTORS):
        raise AdapterLayoutError(f"{module} has {sorted(factors)}, not one lora_A and one lora_B")
    return factors["lora_A"], factors["lora_B"]


def _copied(name: str, tensor: StoredTensor) -> OutputTensor:
    return OutputTensor(name, tensor.dtype, tensor.shape, tensor.read)


def _plain_module(
    module: str, factors: Mapping[str, StoredTensor], base: BaseCheckpoint
) -> list[OutputTensor]:
    """A module trained as the checkpoint names it, or a fused GDN projection split back into its own."""
    if module.endswith(_GDN_FUSED) and not base.has_module(module):
        return _gdn_split(module, factors, base)
    lora_a, lora_b = _pair(module, factors)
    if not (base.has_module(module) or (module == "lm_head" and base.tied_embeddings)):
        raise AdapterLayoutError(f"{module} is not a module of the base checkpoint")
    return [_copied(_peft_name(module, "lora_A"), lora_a), _copied(_peft_name(module, "lora_B"), lora_b)]


def _rows(tensor: StoredTensor, start: int, stop: int) -> Callable[[], bytes]:
    """A 2-D tensor's rows [start, stop), which are contiguous."""
    row_bytes = tensor.size // tensor.shape[0]
    return lambda: read_range(tensor, start * row_bytes, (stop - start) * row_bytes)


def _gdn_split(module: str, factors: Mapping[str, StoredTensor], base: BaseCheckpoint) -> list[OutputTensor]:
    """`in_proj_qkvz` (one A, B rows [q; k; v; z]) as `in_proj_qkv` and `in_proj_z`, both with A."""
    lora_a, lora_b = _pair(module, factors)
    stem = module[: -len(_GDN_FUSED)]
    qkv_rows = gdn_qkv_rows(module, lora_b.shape, base)
    rows, rank = lora_b.shape
    return [
        _copied(_peft_name(stem + _GDN_QKV, "lora_A"), lora_a),
        OutputTensor(
            _peft_name(stem + _GDN_QKV, "lora_B"), lora_b.dtype, (qkv_rows, rank), _rows(lora_b, 0, qkv_rows)
        ),
        _copied(_peft_name(stem + _GDN_Z, "lora_A"), lora_a),
        OutputTensor(
            _peft_name(stem + _GDN_Z, "lora_B"),
            lora_b.dtype,
            (rows - qkv_rows, rank),
            _rows(lora_b, qkv_rows, rows),
        ),
    ]


def gdn_qkv_rows(module: str, lora_b_shape: tuple[int, ...], base: BaseCheckpoint) -> int:
    """Where `in_proj_qkvz`'s lora_B splits into qkv and z rows, refused unless the base has both halves."""
    stem = module[: -len(_GDN_FUSED)]
    if base.gdn is None or not (base.has_module(stem + _GDN_QKV) and base.has_module(stem + _GDN_Z)):
        raise AdapterLayoutError(
            f"{module}: the base checkpoint has no in_proj_qkv + in_proj_z to split it into"
        )
    qkv_rows = 2 * base.gdn.key_dim + base.gdn.value_dim
    if lora_b_shape[0] != qkv_rows + base.gdn.value_dim:
        raise AdapterLayoutError(
            f"{module}: lora_B has {lora_b_shape[0]} rows, not q+k+v+z = {qkv_rows + base.gdn.value_dim}"
        )
    return qkv_rows


def mamba_halves(stem: str, halves: tuple, base: BaseCheckpoint) -> tuple[StoredTensor, ...]:
    """z (`gate_proj`) and x (`x_proj`) factors (A_z, B_z, A_x, B_x), refused unless they fit in_proj."""
    (z_a, z_b), (x_a, x_b) = (
        _pair(stem + name, half) for name, half in zip((_MAMBA_Z, _MAMBA_X), halves, strict=True)
    )
    if base.mamba is None or not base.has_module(stem + _MAMBA_IN):
        raise AdapterLayoutError(
            f"{stem}: the base checkpoint has no Mamba in_proj to fuse gate_proj and x_proj into"
        )
    inner = base.mamba.inner
    if len({z_a.dtype, z_b.dtype, x_a.dtype, x_b.dtype}) != 1 or z_a.shape[1] != x_a.shape[1]:
        raise AdapterLayoutError(f"{stem}: gate_proj and x_proj factors disagree in dtype or input width")
    if (
        (z_b.shape[0], x_b.shape[0]) != (inner, inner)
        or z_b.shape[1] != z_a.shape[0]
        or x_b.shape[1] != x_a.shape[0]
    ):
        raise AdapterLayoutError(
            f"{stem}: z and x lora_B are {z_b.shape} and {x_b.shape}, not {inner} rows each"
        )
    return z_a, z_b, x_a, x_b


def mamba_block_b(z_b: np.ndarray, x_b: np.ndarray, rows: int) -> np.ndarray:
    """in_proj's lora_B: [[B_z, 0], [0, B_x], [0, 0]], `rows` in all."""
    inner, z_rank = z_b.shape
    fused = np.zeros((rows, z_rank + x_b.shape[1]), dtype=z_b.dtype)
    fused[:inner, :z_rank] = z_b
    fused[inner : 2 * inner, z_rank:] = x_b
    return fused


def _mamba_fused(
    stem: str, halves: tuple[Mapping[str, StoredTensor], Mapping[str, StoredTensor]], base: BaseCheckpoint
) -> list[OutputTensor]:
    """z (`gate_proj`) and x (`x_proj`) as one `in_proj`: A = [A_z; A_x], B = [[B_z, 0], [0, B_x], [0, 0]],
    the B/C/dt rows zero as trained."""
    z_a, z_b, x_a, x_b = mamba_halves(stem, halves, base)
    rows, rank = 2 * base.mamba.inner + base.mamba.tail, z_a.shape[0] + x_a.shape[0]

    def lora_b() -> bytes:
        return mamba_block_b(z_b.array(), x_b.array(), rows).tobytes()

    return [
        OutputTensor(
            _peft_name(stem + _MAMBA_IN, "lora_A"),
            z_a.dtype,
            (rank, z_a.shape[1]),
            lambda: z_a.read() + x_a.read(),
        ),
        OutputTensor(_peft_name(stem + _MAMBA_IN, "lora_B"), z_b.dtype, (rows, rank), lora_b),
    ]


def _expanded(factor: _ExpertFactor, experts: int) -> np.ndarray:
    """The factor as [experts, ...], a shared [1, ...] one repeated; only stacked experts hold it in RAM."""
    if factor.stacked is not None:
        array = factor.stacked.array()
        if array.shape[0] not in (1, experts):
            raise AdapterLayoutError(f"a stacked factor has {array.shape[0]} experts, not 1 or {experts}")
        return np.broadcast_to(array, (experts, *array.shape[1:]))
    if sorted(factor.numbered) != list(range(experts)):
        raise AdapterLayoutError(
            f"per-expert factors cover experts {sorted(factor.numbered)[:4]}..., not 0..{experts - 1}"
        )
    return np.stack([factor.numbered[expert].array() for expert in range(experts)])


def _base_experts(
    parent: str, projections: Mapping[str, Mapping[str, _ExpertFactor]], base: BaseCheckpoint
) -> int:
    """The base's experts under `parent`; each factor is per expert over exactly them, or shared [1, ...]."""
    experts = base.expert_count(parent)
    if experts is None:
        raise AdapterLayoutError(f"{parent}: the base checkpoint has no routed experts there")
    for projection, factors in projections.items():
        _pair(f"{parent}.{projection}", factors)
        for factor in factors.values():
            covered = sorted(factor.numbered) if factor.numbered else None
            if covered is not None and covered != list(range(experts)):
                raise AdapterLayoutError(
                    f"{parent}.{projection}: per-expert factors cover {len(covered)} of the "
                    f"base's {experts} experts"
                )
            if covered is None and factor.stacked.shape[0] not in (1, experts):
                raise AdapterLayoutError(
                    f"{parent}.{projection}: a stacked factor holds {factor.stacked.shape[0]} "
                    f"experts, not 1 or the base's {experts}"
                )
    return experts


def _expert_slice(factor: _ExpertFactor, expert: int) -> tuple[StoredTensor, Callable[[], bytes]]:
    """Expert `expert`'s 2-D factor: its own tensor, its slice of a stacked one, or the shared one."""
    if factor.numbered:
        tensor = factor.numbered[expert]
        return tensor, tensor.read
    stacked = factor.stacked
    if stacked.shape[0] == 1:
        return stacked, stacked.read
    size = stacked.size // stacked.shape[0]
    return stacked, lambda: read_range(stacked, expert * size, size)


def _checkpoint_projection(parent: str, projection: str, base: BaseCheckpoint) -> str:
    for name in _PROJECTION_NAMES.get(projection, (projection,)):
        if base.has_module(f"{parent}.0.{name}"):
            return name
    raise AdapterLayoutError(f"{parent}.{projection}: the base checkpoint has no per-expert module for it")


def _per_expert(
    parent: str, projections: Mapping[str, Mapping[str, _ExpertFactor]], base: BaseCheckpoint
) -> list[OutputTensor]:
    """Each expert's A and B under the checkpoint's projection name; a shared factor goes to every expert."""
    experts = _base_experts(parent, projections, base)
    planned = []
    for projection, factors in projections.items():
        name = _checkpoint_projection(parent, projection, base)
        for expert in range(experts):
            if not base.has_module(f"{parent}.{expert}.{name}"):
                raise AdapterLayoutError(f"{parent}.{expert}.{name} is not a module of the base checkpoint")
            for factor_name in _FACTORS:
                source, produce = _expert_slice(factors[factor_name], expert)
                planned.append(
                    OutputTensor(
                        _peft_name(f"{parent}.{expert}.{name}", factor_name),
                        source.dtype,
                        source.shape[-2:],
                        produce,
                    )
                )
    return planned


def _side(
    projections: Mapping[str, Mapping[str, _ExpertFactor]], names: tuple[str, ...]
) -> Mapping[str, _ExpertFactor] | None:
    found = [projections[name] for name in names if name in projections]
    if len(found) > 1:
        raise AdapterLayoutError(f"routed projection named twice: {names}")
    return found[0] if found else None


def _stacked_experts(
    parent: str, projections: Mapping[str, Mapping[str, _ExpertFactor]], experts: int
) -> tuple[list[OutputTensor], list[str]]:
    """ParamWrapper factors for experts stored stacked: A [E*r, in] expert-major, B [out, E*r] with column
    k*E + e for expert e's rank k, as PEFT's ParamWrapper.get_delta_weight reads them."""
    unknown = set(projections) - set(_GATE_SIDE + _UP_SIDE + _DOWN_SIDE)
    if unknown:
        raise AdapterLayoutError(f"{parent}: routed projections {sorted(unknown)} have no stacked parameter")
    gate, up, down = (_side(projections, names) for names in (_GATE_SIDE, _UP_SIDE, _DOWN_SIDE))
    wrapped: list[tuple[str, _Packed]] = []
    if gate is not None or up is not None:
        if gate is None or up is None:
            raise AdapterLayoutError(f"{parent}: a stacked gate_up_proj needs both gate and up factors")
        wrapped.append((_STACKED_PARAMETERS[0], _Packed(parent, experts, (gate, up))))
    if down is not None:
        wrapped.append((_STACKED_PARAMETERS[1], _Packed(parent, experts, (down,))))
    planned, parameters = [], []
    for depth, (parameter, packed) in enumerate(wrapped):
        wrapper = parent + ".base_layer" * (len(wrapped) - 1 - depth)
        planned += [
            OutputTensor(
                _peft_name(wrapper, "lora_A"), packed.dtype("lora_A"), packed.a_shape, packed.lora_a
            ),
            OutputTensor(
                _peft_name(wrapper, "lora_B"), packed.dtype("lora_B"), packed.b_shape, packed.lora_b
            ),
        ]
        parameters.append(f"{'.'.join(parent.split('.')[-2:])}.{parameter}")
    return planned, parameters


@dataclass(frozen=True)
class _Packed:
    """One stacked parameter's ParamWrapper factors, laid out when written; B rows are `sides` stacked."""

    parent: str
    experts: int
    sides: tuple[Mapping[str, _ExpertFactor], ...]

    def dtype(self, factor: str) -> str:
        return _any_tensor(self.sides[0][factor]).dtype

    @property
    def a_shape(self) -> tuple[int, int]:
        rank, columns = _expert_shape(self.sides[0]["lora_A"])
        return self.experts * rank, columns

    @property
    def b_shape(self) -> tuple[int, int]:
        rows = sum(_expert_shape(side["lora_B"])[0] for side in self.sides)
        return rows, self.experts * _expert_shape(self.sides[0]["lora_B"])[1]

    def lora_a(self) -> bytes:
        inputs = [_expanded(side["lora_A"], self.experts) for side in self.sides]
        if any(not np.array_equal(inputs[0], other) for other in inputs[1:]):
            raise AdapterLayoutError(
                f"{self.parent}: gate and up carry different lora_A, which one ParamWrapper cannot hold"
            )
        return np.ascontiguousarray(inputs[0]).reshape(self.a_shape).tobytes()

    def lora_b(self) -> bytes:
        stacked = np.concatenate([_expanded(side["lora_B"], self.experts) for side in self.sides], axis=1)
        return np.ascontiguousarray(np.transpose(stacked, (1, 2, 0))).reshape(self.b_shape).tobytes()


def _any_tensor(factor: _ExpertFactor) -> StoredTensor:
    return factor.stacked if factor.stacked is not None else next(iter(factor.numbered.values()))


def _expert_shape(factor: _ExpertFactor) -> tuple[int, int]:
    """One expert's 2-D factor shape."""
    return tuple(_any_tensor(factor).shape[-2:])
