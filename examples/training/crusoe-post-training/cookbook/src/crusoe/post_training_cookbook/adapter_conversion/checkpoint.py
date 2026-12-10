"""A base model's weight names and fused-projection dims, from its config.json and weight index alone."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crusoe.post_training_cookbook.adapter_conversion.errors import AdapterConversionError
from crusoe.post_training_cookbook.adapter_conversion.safetensors_io import header_names

#: A linear weight (`.weight`) or a compressed-tensors INT4 one (`.weight_packed`, Kimi K2.6 experts).
_WEIGHT_SUFFIX = re.compile(r"\.(weight|weight_packed)$")
CONFIG = "config.json"
_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"
#: A routed expert's module path in a checkpoint that stores experts one by one: `<parent>.<N>.<projection>`.
_EXPERT_MODULE = re.compile(r"^(?P<parent>.+\.experts)\.(?P<expert>\d+)\.")
#: Where a config counts its routed experts, for a checkpoint that stores them stacked.
_EXPERT_COUNT_KEYS = ("num_experts", "n_routed_experts", "num_local_experts")
#: Arguments that can only mean a local directory, never a Hugging Face id.
_PATH_PREFIXES = ("/", "./", "../", "~", ".\\")


#: Base `model_type`s converted exactly on trained adapters (synthetic for GLM-4.5-Air and Kimi K2.6):
#: DeepSeek-V4.1, GLM-5.2/5.3/5.3-Flash, GLM-4.5-Air, Kimi K2.6, Nemotron-3.5, Qwen3.5/3.6/3.8.
VERIFIED_MODEL_TYPES = frozenset(
    {
        "deepseek_v41",
        "glm_moe_dsa",
        "glm5_next",
        "glm4_moe",
        "kimi_k25",
        "nemotron_h",
        "qwen3_5",
        "qwen3_5_moe",
    }
)


class BaseCheckpointError(AdapterConversionError):
    """The base model's config or weight index cannot be read, or lacks a dim the conversion needs."""


class UnsupportedModelError(AdapterConversionError):
    """The base model's family has no verified conversion to a servable adapter."""


@dataclass(frozen=True)
class GdnDims:
    """A GDN layer's input projection rows: q and k at `key_dim` each, v and z at `value_dim` each."""

    key_dim: int
    value_dim: int


@dataclass(frozen=True)
class MambaDims:
    """A Mamba-2 layer's input projection rows: z and x at `inner` each, then B, C and dt in `tail` rows."""

    inner: int
    tail: int


@dataclass(frozen=True)
class BaseCheckpoint:
    """A base model as its checkpoint names it: each weight's module path, and its fused projections' dims."""

    name: str
    model_type: str | None
    modules: frozenset[str]
    parameters: frozenset[str]
    tied_embeddings: bool
    #: Routed experts per parent module, counted from the weight names, or the config's count when stacked.
    experts: Mapping[str, int]
    routed_experts: int | None = None
    gdn: GdnDims | None = None
    mamba: MambaDims | None = None

    def has_module(self, module: str) -> bool:
        return module in self.modules

    def expert_count(self, parent: str) -> int | None:
        """How many routed experts `parent` (`...mlp.experts`) holds in the checkpoint."""
        return self.experts.get(parent, self.routed_experts)

    def has_parameter(self, name: str) -> bool:
        """A raw parameter, as a stacked expert tensor is stored: `...mlp.experts.gate_up_proj`."""
        return name in self.parameters

    @classmethod
    def from_files(cls, name: str, config: Mapping[str, Any], weight_names: Iterable[str]) -> BaseCheckpoint:
        """`name` as the adapter names its base, `config` its config.json, `weight_names` its index keys."""
        names = frozenset(weight_names)
        text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        modules = frozenset(
            _WEIGHT_SUFFIX.sub("", weight) for weight in names if _WEIGHT_SUFFIX.search(weight)
        )
        return cls(
            name=name,
            model_type=config.get("model_type"),
            modules=modules,
            parameters=names,
            tied_embeddings=bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
            experts=_expert_counts(modules),
            routed_experts=next(
                (text[key] for key in _EXPERT_COUNT_KEYS if isinstance(text.get(key), int)), None
            ),
            gdn=_gdn_dims(text),
            mamba=_mamba_dims(text),
        )


def base_config(base_model: str) -> dict[str, Any]:
    """The base model's config.json, from a local copy or the Hugging Face Hub (that one file only)."""
    local = _local_directory(base_model)
    if local is not None:
        return _read_json(local / CONFIG)
    return _read_json(_hub_file(base_model, CONFIG))


def base_weight_names(base_model: str) -> list[str]:
    """Every weight name of the base model, from its index or a single file's header; never the weights."""
    local = _local_directory(base_model)
    if local is None:
        return _hub_weight_names(base_model)
    if (local / _INDEX).is_file():
        return list(_read_json(local / _INDEX)["weight_map"])
    if (local / _SINGLE).is_file():
        return header_names(local / _SINGLE)
    raise BaseCheckpointError(f"{base_model} has neither {_INDEX} nor {_SINGLE}")


def verified_base(base_model: str) -> BaseCheckpoint:
    """The base's names and dims, refused (before its index is read) unless its family is verified."""
    config = base_config(base_model)
    model_type = config.get("model_type")
    if model_type not in VERIFIED_MODEL_TYPES:
        raise UnsupportedModelError(
            f"{base_model} is a {model_type!r} model; adapters convert for {sorted(VERIFIED_MODEL_TYPES)}"
        )
    return BaseCheckpoint.from_files(base_model, config, base_weight_names(base_model))


def read_base(base_model: str) -> BaseCheckpoint:
    """The base model's checkpoint names and dims, from a local copy or a Hugging Face id."""
    return BaseCheckpoint.from_files(base_model, base_config(base_model), base_weight_names(base_model))


def _local_directory(base_model: str) -> Path | None:
    """The base as a local directory, None for a Hugging Face id; a path that is no directory is refused."""
    local = Path(base_model).expanduser()
    if local.is_dir():
        return local
    if base_model.startswith(_PATH_PREFIXES) or local.exists():
        raise BaseCheckpointError(f"{base_model} is not a directory holding the base model's config.json")
    return None


def _hub_file(repo_id: str, filename: str) -> Path:
    """One file of a Hugging Face repo, from the local cache when present (so offline mode works)."""
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id, filename))
    except _hub_errors() as error:
        raise BaseCheckpointError(
            f"cannot fetch {filename} of {repo_id} from the Hugging Face Hub: {error}"
        ) from error


def _hub_weight_names(repo_id: str) -> list[str]:
    """A Hub base's weight names: its index, else a single-file model's header (a range request)."""
    from huggingface_hub import get_safetensors_metadata
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return list(_read_json(_hub_file(repo_id, _INDEX))["weight_map"])
    except BaseCheckpointError as error:
        if not isinstance(error.__cause__, EntryNotFoundError):
            raise
    try:
        return list(get_safetensors_metadata(repo_id).weight_map)
    except _hub_errors() as error:
        raise BaseCheckpointError(
            f"cannot read the weight names of {repo_id} from the Hugging Face Hub: {error}"
        ) from error


def _hub_errors() -> tuple[type[Exception], ...]:
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, HFValidationError

    return (HfHubHTTPError, HFValidationError, EntryNotFoundError, OSError)


def _expert_counts(modules: frozenset[str]) -> dict[str, int]:
    experts: dict[str, set[str]] = {}
    for module in modules:
        match = _EXPERT_MODULE.match(module)
        if match:
            experts.setdefault(match["parent"], set()).add(match["expert"])
    return {parent: len(numbers) for parent, numbers in experts.items()}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise BaseCheckpointError(f"cannot read the base model's {path.name}: {error}") from error


def _gdn_dims(config: Mapping[str, Any]) -> GdnDims | None:
    fields = (
        "linear_num_key_heads",
        "linear_key_head_dim",
        "linear_num_value_heads",
        "linear_value_head_dim",
    )
    if not all(isinstance(config.get(field), int) for field in fields):
        return None
    return GdnDims(
        key_dim=config["linear_num_key_heads"] * config["linear_key_head_dim"],
        value_dim=config["linear_num_value_heads"] * config["linear_value_head_dim"],
    )


def _mamba_dims(config: Mapping[str, Any]) -> MambaDims | None:
    fields = ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size")
    if not all(isinstance(config.get(field), int) for field in fields):
        return None
    heads = config["mamba_num_heads"]
    return MambaDims(
        inner=heads * config["mamba_head_dim"], tail=2 * config["n_groups"] * config["ssm_state_size"] + heads
    )
