"""convert_lora_adapter on each family's native layout (real exports' keys, tiny dims): the PEFT output names
exactly the expected targets and applies exactly the trained ΔW = scale * B @ A."""

from __future__ import annotations

import json
import logging
import math
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from crusoe.post_training_cookbook import weights

PREFIX = "base_model.model."
RANK, ALPHA, HIDDEN, INTER, EXPERTS, VOCAB = 2, 4, 6, 4, 3, 7
#: GDN rows: q and k at KEY_DIM, v and z at VALUE_DIM. Mamba rows: z and x at MAMBA_INNER, then MAMBA_TAIL.
KEY_DIM, VALUE_DIM = 2, 3
MAMBA_CONFIG = {"mamba_num_heads": 2, "mamba_head_dim": 2, "n_groups": 1, "ssm_state_size": 2}
MAMBA_INNER, MAMBA_TAIL = 4, 6
GDN_CONFIG = {
    "linear_num_key_heads": 1,
    "linear_key_head_dim": KEY_DIM,
    "linear_num_value_heads": 1,
    "linear_value_head_dim": VALUE_DIM,
}
#: Small integers are exact in bf16, and so is every sum of their products here.
_RNG = np.random.default_rng(0)


def _factor(*shape: int) -> np.ndarray:
    return _RNG.integers(-3, 4, size=shape).astype(np.float32)


@dataclass
class Family:
    """A family's native adapter, its base checkpoint's names, and the PEFT targets it must convert to."""

    model_type: str
    native_prefix: str
    config: dict = field(default_factory=dict)
    base_weights: list[str] = field(default_factory=list)
    native: dict[str, np.ndarray] = field(default_factory=dict)
    #: Each PEFT target's trained ΔW (B @ A, unscaled); a ParamWrapper's per expert, as <module>#<expert>.
    expected: dict[str, np.ndarray] = field(default_factory=dict)
    target_modules: list[str] = field(default_factory=list)
    target_parameters: list[str] = field(default_factory=list)
    rank_pattern: dict[str, int] = field(default_factory=dict)
    #: Fields the download's adapter_config.json sets beyond r, lora_alpha and the base's name.
    adapter_config: dict = field(default_factory=dict)
    #: Whether conversion warns that transformers 5 + PEFT drops this family's routed-expert LoRA.
    warns_experts_unmapped: bool = False

    def scale(self, target: str) -> float:
        """The trained scale of `target`, the download's own alpha_pattern matched as PEFT matches it."""
        module = target.split("#")[0]
        patterns = self.adapter_config.get("alpha_pattern") or {}
        alpha = next((a for key, a in patterns.items() if re.match(rf"(.*\.)?({key})$", module)), ALPHA)
        return alpha / (math.sqrt(RANK) if self.adapter_config.get("use_rslora") else RANK)

    def plain(self, module: str, rows: int, columns: int, served: str | None = None) -> None:
        """A module trained as the checkpoint names it (`served`, if servers load it under another name)."""
        lora_a, lora_b = _factor(RANK, columns), _factor(rows, RANK)
        self.native[f"{self.native_prefix}{module}.lora_A.weight"] = lora_a
        self.native[f"{self.native_prefix}{module}.lora_B.weight"] = lora_b
        self.base_weights.append(f"{module}.weight")
        self.expected[served or module] = lora_b @ lora_a

    def shared_outer(
        self, parent: str, names: tuple[str, str, str], base_names: tuple[str, str, str], numbered: bool
    ) -> dict[str, list[np.ndarray]]:
        """Routed experts trained shared-outer (gate and up share one A, down one B); `numbered` writes each
        expert's own factor 2-D, else stacked [experts, ...]. Returns each base projection's ΔW per expert."""
        gate, up, down = names
        shared_a, down_b = _factor(1, RANK, HIDDEN), _factor(1, HIDDEN, RANK)
        own = {
            gate: _factor(EXPERTS, INTER, RANK),
            up: _factor(EXPERTS, INTER, RANK),
            down: _factor(EXPERTS, RANK, INTER),
        }
        stem = f"{self.native_prefix}{parent}"
        for projection, (shared_name, shared) in (
            (gate, ("lora_A", shared_a)),
            (up, ("lora_A", shared_a.copy())),
            (down, ("lora_B", down_b)),
        ):
            own_name = "lora_B" if shared_name == "lora_A" else "lora_A"
            self.native[f"{stem}.{projection}.{shared_name}.weight"] = shared
            if numbered:
                for expert in range(EXPERTS):
                    self.native[f"{stem}.{expert}.{projection}.{own_name}.weight"] = own[projection][expert]
            else:
                self.native[f"{stem}.{projection}.{own_name}.weight"] = own[projection]
        deltas = {
            gate: [own[gate][e] @ shared_a[0] for e in range(EXPERTS)],
            up: [own[up][e] @ shared_a[0] for e in range(EXPERTS)],
            down: [down_b[0] @ own[down][e] for e in range(EXPERTS)],
        }
        return {base: deltas[name] for name, base in zip(names, base_names, strict=True)}

    def per_expert(
        self, parent: str, deltas: dict[str, list[np.ndarray]], served_parent: str | None = None
    ) -> None:
        for projection, per_expert in deltas.items():
            for expert, delta in enumerate(per_expert):
                self.base_weights.append(f"{parent}.{expert}.{projection}.weight")
                self.expected[f"{served_parent or parent}.{expert}.{projection}"] = delta

    def gdn(self, stem: str) -> None:
        """A GDN layer exported as one in_proj_qkvz, which the checkpoint keeps as in_proj_qkv + in_proj_z."""
        qkv = 2 * KEY_DIM + VALUE_DIM
        lora_a, lora_b = _factor(RANK, HIDDEN), _factor(qkv + VALUE_DIM, RANK)
        self.native[f"{self.native_prefix}{stem}.in_proj_qkvz.lora_A.weight"] = lora_a
        self.native[f"{self.native_prefix}{stem}.in_proj_qkvz.lora_B.weight"] = lora_b
        self.base_weights += [f"{stem}.in_proj_qkv.weight", f"{stem}.in_proj_z.weight"]
        self.expected[f"{stem}.in_proj_qkv"] = lora_b[:qkv] @ lora_a
        self.expected[f"{stem}.in_proj_z"] = lora_b[qkv:] @ lora_a


def _deepseek_v41() -> Family:
    """DeepSeek-V4.1: no prefix, own factors 2-D beside the shared [1, ...] one; w1/w2/w3 kept."""
    family = Family("deepseek_v41", "", target_modules=["head", "w1", "w2", "w3", "wq_a"])
    family.plain("layers.0.attn.wq_a", 5, HIDDEN)
    family.plain("layers.0.ffn.shared_experts.w1", INTER, HIDDEN)
    family.plain("head", VOCAB, HIDDEN)
    names = ("w1", "w3", "w2")
    family.per_expert("layers.0.ffn.experts", family.shared_outer("layers.0.ffn.experts", names, names, True))
    return family


def _glm_moe_dsa_numbered() -> Family:
    """GLM-5.3: no prefix, per-expert 2-D factors beside shared [1, ...] ones; an FP8 base."""
    family = Family(
        "glm_moe_dsa", "", target_modules=["down_proj", "gate_proj", "lm_head", "q_a_proj", "up_proj"]
    )
    family.plain("model.layers.0.self_attn.q_a_proj", 5, HIDDEN)
    family.plain("model.layers.0.mlp.gate_proj", INTER, HIDDEN)
    family.plain("model.layers.1.mlp.shared_experts.down_proj", HIDDEN, INTER)
    family.plain("lm_head", VOCAB, HIDDEN)
    names = ("gate_proj", "up_proj", "down_proj")
    family.per_expert(
        "model.layers.1.mlp.experts", family.shared_outer("model.layers.1.mlp.experts", names, names, True)
    )
    family.base_weights.append("model.layers.0.self_attn.q_a_proj.weight_scale_inv")
    return family


def _glm_stacked(model_type: str) -> Callable[[], Family]:
    """GLM-5.2 and GLM-4.5-Air: prefixed, stacked w1/w3/w2 the checkpoint calls gate/up/down_proj."""

    def build() -> Family:
        family = Family(model_type, PREFIX, target_modules=["down_proj", "gate_proj", "k_proj", "up_proj"])
        family.plain("model.layers.0.self_attn.k_proj", 5, HIDDEN)
        family.plain("model.layers.1.mlp.shared_experts.gate_proj", INTER, HIDDEN)
        deltas = family.shared_outer(
            "model.layers.1.mlp.experts", ("w1", "w3", "w2"), ("gate_proj", "up_proj", "down_proj"), False
        )
        family.per_expert("model.layers.1.mlp.experts", deltas)
        return family

    return build


def _glm5_next() -> Family:
    """GLM-5.3-Flash: prefixed, under model.language_model, stacked gate/up/down_proj; its own attention."""
    family = Family("glm5_next", PREFIX, target_modules=["down_proj", "f_a_proj", "gate_proj", "up_proj"])
    family.plain("model.language_model.layers.0.self_attn.f_a_proj", 5, HIDDEN)
    names = ("gate_proj", "up_proj", "down_proj")
    parent = "model.language_model.layers.0.mlp.experts"
    family.per_expert(parent, family.shared_outer(parent, names, names, False))
    return family


def kimi_k25() -> Family:
    """Kimi K2.6: attention only, under language_model.model; its routed experts are INT4 `weight_packed`."""
    family = Family("kimi_k25", PREFIX, target_modules=["kv_b_proj", "q_a_proj"])
    family.plain("language_model.model.layers.0.self_attn.q_a_proj", 5, HIDDEN)
    family.plain("language_model.model.layers.0.self_attn.kv_b_proj", 5, HIDDEN)
    family.base_weights += [
        f"language_model.model.layers.1.mlp.experts.{e}.up_proj.weight_packed" for e in range(EXPERTS)
    ]
    return family


def _nemotron_h() -> Family:
    """Nemotron-H: Mamba in_proj exported as gate_proj (z) + x_proj (x), non-gated experts (w1 is up_proj),
    and the `backbone.` root that servers load as `model.`."""
    family = Family(
        "nemotron_h",
        PREFIX,
        config=dict(MAMBA_CONFIG),
        rank_pattern={"in_proj": 2 * RANK},
        target_modules=["down_proj", "in_proj", "lm_head", "out_proj", "q_proj", "up_proj"],
        warns_experts_unmapped=True,
    )
    mixer = "backbone.layers.0.mixer"
    halves = {name: (_factor(RANK, HIDDEN), _factor(MAMBA_INNER, RANK)) for name in ("gate_proj", "x_proj")}
    for name, (lora_a, lora_b) in halves.items():
        family.native[f"{PREFIX}{mixer}.{name}.lora_A.weight"] = lora_a
        family.native[f"{PREFIX}{mixer}.{name}.lora_B.weight"] = lora_b
    family.base_weights.append(f"{mixer}.in_proj.weight")
    # in_proj is written at twice the rank; alpha_pattern / rank_pattern keep its trained scale.
    family.expected["model.layers.0.mixer.in_proj"] = np.concatenate(
        [
            halves["gate_proj"][1] @ halves["gate_proj"][0],
            halves["x_proj"][1] @ halves["x_proj"][0],
            np.zeros((MAMBA_TAIL, HIDDEN), np.float32),
        ]
    )
    family.plain(f"{mixer}.out_proj", HIDDEN, MAMBA_INNER, served="model.layers.0.mixer.out_proj")
    family.plain(
        "backbone.layers.1.mixer.shared_experts.up_proj",
        INTER,
        HIDDEN,
        served="model.layers.1.mixer.shared_experts.up_proj",
    )
    parent = "backbone.layers.1.mixer.experts"
    lora_a, up_b = _factor(1, RANK, HIDDEN), _factor(EXPERTS, INTER, RANK)
    down_a, down_b = _factor(EXPERTS, RANK, INTER), _factor(1, HIDDEN, RANK)
    family.native.update(
        {
            f"{PREFIX}{parent}.w1.lora_A.weight": lora_a,
            f"{PREFIX}{parent}.w1.lora_B.weight": up_b,
            f"{PREFIX}{parent}.w2.lora_A.weight": down_a,
            f"{PREFIX}{parent}.w2.lora_B.weight": down_b,
        }
    )
    family.per_expert(
        parent,
        {
            "up_proj": [up_b[e] @ lora_a[0] for e in range(EXPERTS)],
            "down_proj": [down_b[0] @ down_a[e] for e in range(EXPERTS)],
        },
        served_parent="model.layers.1.mixer.experts",
    )
    family.plain("backbone.layers.2.mixer.q_proj", 5, HIDDEN, served="model.layers.2.mixer.q_proj")
    family.plain("lm_head", VOCAB, HIDDEN)
    return family


def _qwen3_5(tied: bool) -> Callable[[], Family]:
    """Qwen3.5/3.8 dense: GDN in_proj_qkvz split into the checkpoint's in_proj_qkv + in_proj_z. A tied base
    (Qwen3.5-4B) has no lm_head weight, and still takes an lm_head LoRA."""

    def build() -> Family:
        config = {"text_config": {**GDN_CONFIG, "tie_word_embeddings": tied}}
        family = Family(
            "qwen3_5",
            PREFIX,
            config=config,
            target_modules=["down_proj", "in_proj_qkv", "in_proj_z", "lm_head", "out_proj", "q_proj"],
        )
        family.gdn("model.language_model.layers.0.linear_attn")
        family.plain("model.language_model.layers.0.linear_attn.out_proj", HIDDEN, 5)
        family.plain("model.language_model.layers.1.self_attn.q_proj", 5, HIDDEN)
        family.plain("model.language_model.layers.1.mlp.down_proj", HIDDEN, INTER)
        family.plain("lm_head", VOCAB, HIDDEN)
        if tied:
            family.base_weights.remove("lm_head.weight")
        return family

    return build


def _qwen3_5_moe() -> Family:
    """Qwen3.6: routed experts the checkpoint stores stacked (gate_up_proj, down_proj), as ParamWrapper."""
    family = Family(
        "qwen3_5_moe",
        PREFIX,
        config={"text_config": {**GDN_CONFIG, "num_experts": EXPERTS}},
        target_modules=["gate_proj", "in_proj_qkv", "in_proj_z"],
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    parent = "model.language_model.layers.0.mlp.experts"
    deltas = family.shared_outer(parent, ("w1", "w3", "w2"), ("gate", "up", "down"), False)
    family.base_weights += [f"{parent}.gate_up_proj", f"{parent}.down_proj"]
    for expert in range(EXPERTS):
        family.expected[f"{parent}.gate_up_proj#{expert}"] = np.concatenate(
            [deltas["gate"][expert], deltas["up"][expert]]
        )
        family.expected[f"{parent}.down_proj#{expert}"] = deltas["down"][expert]
    family.plain("model.language_model.layers.0.mlp.shared_expert.gate_proj", INTER, HIDDEN)
    family.gdn("model.language_model.layers.1.linear_attn")
    return family


def _shared_ab() -> Family:
    """Every routed factor shared by all experts ([1, ...] A and B): each base expert gets the same ΔW."""
    family = Family("glm_moe_dsa", PREFIX, target_modules=["down_proj", "gate_proj"])
    parent = "model.layers.1.mlp.experts"
    for projection, (rows, columns) in (("w1", (INTER, HIDDEN)), ("w2", (HIDDEN, INTER))):
        lora_a, lora_b = _factor(1, RANK, columns), _factor(1, rows, RANK)
        family.native[f"{PREFIX}{parent}.{projection}.lora_A.weight"] = lora_a
        family.native[f"{PREFIX}{parent}.{projection}.lora_B.weight"] = lora_b
        name = {"w1": "gate_proj", "w2": "down_proj"}[projection]
        family.per_expert(parent, {name: [lora_b[0] @ lora_a[0]] * EXPERTS})
    return family


def _nemotron_rslora() -> Family:
    family = _nemotron_h()
    family.adapter_config = {"use_rslora": True}
    return family


def _own_alpha_pattern() -> Family:
    family = _qwen3_5(tied=False)()
    family.adapter_config = {"alpha_pattern": {"q_proj": 8 * ALPHA}}
    return family


FAMILIES = [
    pytest.param(_deepseek_v41, id="deepseek-v4.1-per-expert-beside-shared"),
    pytest.param(_glm_moe_dsa_numbered, id="glm-5.3-per-expert-beside-shared"),
    pytest.param(_glm_stacked("glm_moe_dsa"), id="glm-5.2-stacked-w1-w3-w2"),
    pytest.param(_glm_stacked("glm4_moe"), id="glm-4.5-air-stacked-w1-w3-w2"),
    pytest.param(_shared_ab, id="every-routed-factor-shared"),
    pytest.param(_glm5_next, id="glm-5.3-flash-stacked-under-language-model"),
    pytest.param(kimi_k25, id="kimi-k2.6-attention"),
    pytest.param(_nemotron_rslora, id="nemotron-rslora-keeps-its-scale"),
    pytest.param(_own_alpha_pattern, id="the-downloads-own-alpha-pattern-kept"),
    pytest.param(_nemotron_h, id="nemotron-mamba-in-proj-and-non-gated-experts"),
    pytest.param(_qwen3_5(tied=False), id="qwen3.5-qwen3.8-gdn-split"),
    pytest.param(_qwen3_5(tied=True), id="qwen3.5-4b-tied-lm-head"),
    pytest.param(_qwen3_5_moe, id="qwen3.6-stacked-experts-as-param-wrapper"),
]


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """`tensors` (bf16-exact float32) as a bf16 safetensors file."""
    header, chunks, offset = {}, [], 0
    for name, array in tensors.items():
        data = (np.ascontiguousarray(array, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(chunks))


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + length])
    header.pop("__metadata__", None)
    tensors = {}
    for name, entry in header.items():
        assert entry["dtype"] == "BF16", name
        begin, end = (8 + length + offset for offset in entry["data_offsets"])
        bits = np.frombuffer(raw[begin:end], np.uint16).astype(np.uint32) << 16
        tensors[name] = bits.view(np.float32).reshape(entry["shape"]).astype(np.float64)
    return tensors


def write_base(directory: Path, model_type: str, config: dict, weight_names: list[str]) -> Path:
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps({"model_type": model_type, **config}))
    index = {"weight_map": {name: "model-00001-of-00001.safetensors" for name in weight_names}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return directory


def write_adapter(directory: Path, tensors: dict[str, np.ndarray], overrides: dict | None = None) -> Path:
    """A download: `tensors` and its config; the base is org/base-model unless `overrides` (None drops it)."""
    directory.mkdir(parents=True)
    config = {
        "peft_type": "LORA",
        "r": RANK,
        "lora_alpha": ALPHA,
        "target_modules": ["sampler-names"],
        "rank_pattern": {},
        "alpha_pattern": {},
        "base_model_name_or_path": "org/base-model",
        **(overrides or {}),
    }
    config = {key: value for key, value in config.items() if value is not None}
    (directory / "adapter_config.json").write_text(json.dumps(config))
    write_safetensors(directory / "adapter_model.safetensors", tensors)
    return directory


def scaled_deltas(peft_dir: Path) -> dict[str, np.ndarray]:
    """Each target's ΔW as PEFT applies it (scale * B @ A, patterns by leaf); every tensor is read."""
    config = json.loads((peft_dir / "adapter_config.json").read_text())
    tensors = read_safetensors(peft_dir / "adapter_model.safetensors")
    deltas = {}
    for name in [name for name in tensors if name.endswith(".lora_A.weight")]:
        assert name.startswith(PREFIX), name
        module = name[len(PREFIX) : -len(".lora_A.weight")]
        lora_a, lora_b = tensors.pop(name), tensors.pop(name.replace(".lora_A.", ".lora_B."))
        leaf = module.rsplit(".", 1)[-1]
        alpha = config["alpha_pattern"].get(leaf, config["lora_alpha"])
        rank = config["rank_pattern"].get(leaf, config["r"])
        scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
        if not module.endswith((".experts", ".experts.base_layer")):
            deltas[module] = scale * (lora_b @ lora_a)
            continue
        # PEFT nests in target_parameters order: gate_up_proj under base_layer, down_proj the outer wrapper.
        parameter = "gate_up_proj" if module.endswith(".base_layer") else "down_proj"
        experts = lora_a.shape[0] // config["r"]
        inputs, outputs = (
            lora_a.reshape(experts, config["r"], -1),
            lora_b.reshape(lora_b.shape[0], config["r"], experts),
        )
        for expert in range(experts):
            deltas[f"{module.removesuffix('.base_layer')}.{parameter}#{expert}"] = scale * (
                outputs[:, :, expert] @ inputs[expert]
            )
    assert not tensors, f"tensors outside any lora_A/lora_B pair: {sorted(tensors)[:3]}"
    return deltas


def convert(tmp_path: Path, family: Family) -> Path:
    base = write_base(tmp_path / "base", family.model_type, family.config, family.base_weights)
    adapter = write_adapter(tmp_path / "download", family.native, family.adapter_config)
    output = tmp_path / "peft"
    weights.convert_lora_adapter(str(base), str(adapter), str(output))
    return output


@pytest.mark.parametrize("make_family", FAMILIES)
def test_each_family_converts_to_peft_with_its_trained_delta_exactly(tmp_path, caplog, make_family):
    family = make_family()

    output = convert(tmp_path, family)

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == family.warns_experts_unmapped
    assert all("will not apply the routed-expert LoRA" in record.getMessage() for record in warnings)

    got = scaled_deltas(output)
    assert sorted(got) == sorted(family.expected)
    for target, delta in family.expected.items():
        # Exact but for rsLoRA's irrational scale, which a float carries only to its last bit.
        np.testing.assert_allclose(
            got[target], family.scale(target) * delta.astype(np.float64), rtol=1e-12, atol=0, err_msg=target
        )
    config = json.loads((output / "adapter_config.json").read_text())
    assert config["target_modules"] == family.target_modules
    assert config.get("target_parameters", []) == family.target_parameters
    assert config["rank_pattern"] == family.rank_pattern
    assert (config["peft_type"], config["r"], config["lora_alpha"]) == ("LORA", RANK, ALPHA)
    assert config["base_model_name_or_path"] == "org/base-model"
    assert sorted(path.name for path in output.iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]


def test_a_sharded_download_converts_like_one_file(tmp_path):
    family = _qwen3_5_moe()
    names = sorted(family.native)
    one = convert(tmp_path / "one", family)
    shards = tmp_path / "shards" / "download"
    write_adapter(shards, {})
    (shards / "adapter_model.safetensors").unlink()
    for index in range(3):
        write_safetensors(
            shards / f"adapter_model-{index + 1:05d}-of-00003.safetensors",
            {name: family.native[name] for name in names[index::3]},
        )
    base = write_base(tmp_path / "shards" / "base", family.model_type, family.config, family.base_weights)

    weights.convert_lora_adapter(str(base), str(shards), str(tmp_path / "shards" / "peft"))

    assert (tmp_path / "shards" / "peft" / "adapter_model.safetensors").read_bytes() == (
        one / "adapter_model.safetensors"
    ).read_bytes()


def _drop(name: str) -> Callable[[Family], None]:
    return lambda family: family.native.pop(name)


def _different_up_a(family: Family) -> None:
    family.native[f"{PREFIX}model.language_model.layers.0.mlp.experts.w3.lora_A.weight"] = _factor(
        1, RANK, HIDDEN
    )


def _duplicate_without_prefix(family: Family) -> None:
    name = "model.language_model.layers.1.self_attn.q_proj.lora_A.weight"
    family.native[name] = family.native[PREFIX + name]


@pytest.mark.parametrize(
    ("make_family", "mutate", "message"),
    [
        pytest.param(
            _qwen3_5(tied=False),
            lambda family: family.base_weights.remove("model.language_model.layers.1.mlp.down_proj.weight"),
            "not a module of the base checkpoint",
            id="module-missing-from-base",
        ),
        pytest.param(
            _qwen3_5(tied=False),
            lambda family: family.config["text_config"].update(linear_value_head_dim=VALUE_DIM + 1),
            "lora_B has",
            id="gdn-rows-disagree-with-base",
        ),
        pytest.param(
            _qwen3_5(tied=False),
            _drop(f"{PREFIX}model.language_model.layers.1.self_attn.q_proj.lora_B.weight"),
            "not one lora_A and one lora_B",
            id="half-a-pair",
        ),
        pytest.param(
            _qwen3_5(tied=False), _duplicate_without_prefix, "in the adapter twice", id="module-twice"
        ),
        pytest.param(
            _glm_moe_dsa_numbered,
            _drop("model.layers.1.mlp.experts.2.gate_proj.lora_B.weight"),
            "cover 2 of the base's 3 experts",
            id="per-expert-factors-short-of-the-base",
        ),
        pytest.param(
            _glm_stacked("glm4_moe"),
            lambda family: family.base_weights.append("model.layers.1.mlp.experts.3.gate_proj.weight"),
            "holds 3 experts, not 1 or the base's 4",
            id="stacked-factor-short-of-the-base",
        ),
        pytest.param(
            _qwen3_5_moe, _different_up_a, "different lora_A", id="param-wrapper-gate-and-up-differ"
        ),
        pytest.param(
            _qwen3_5_moe,
            _drop(f"{PREFIX}model.language_model.layers.0.mlp.experts.w2.lora_B.weight"),
            "not one lora_A and one lora_B",
            id="param-wrapper-half-a-pair",
        ),
    ],
)
def test_refuses_an_adapter_it_cannot_convert_exactly_and_writes_nothing(
    tmp_path, make_family, mutate, message
):
    family = make_family()
    mutate(family)

    with pytest.raises(weights.adapter_conversion.AdapterConversionError, match=message):
        convert(tmp_path, family)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["base", "download"]


def test_refuses_an_existing_output_directory(tmp_path):
    family = kimi_k25()
    (tmp_path / "peft").mkdir()

    with pytest.raises(FileExistsError):
        convert(tmp_path, family)


def test_the_command_line_converts_and_reports_a_refusal(tmp_path, capsys):
    family = kimi_k25()
    base = write_base(tmp_path / "base", family.model_type, family.config, family.base_weights)
    adapter = write_adapter(tmp_path / "download", family.native)
    args = ["convert", str(base), str(adapter), str(tmp_path / "peft")]

    assert weights.main(args) == 0
    assert weights.main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert sorted(scaled_deltas(tmp_path / "peft")) == sorted(family.expected)
