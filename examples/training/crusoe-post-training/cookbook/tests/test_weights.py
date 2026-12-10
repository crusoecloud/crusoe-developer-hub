"""weights: download a checkpoint through the gateway, and the convert_lora_adapter entry points."""
from __future__ import annotations

import io
import json
import pathlib
import re
import types
import zipfile

import httpx
import huggingface_hub
import huggingface_hub.errors
import pytest

import test_adapter_conversion as conversion
from crusoe.post_training_cookbook import weights

HF_BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SESSION = "msess_51c9141338a34928ba48504ccdd87c58"
MILL_PATH = f"mill://{SESSION}/sampler_weights/step-10"
OTHER_PATH = f"mill://{SESSION}/sampler_weights/step-20"
MODEL_ID = "ftmodel-76a45579-e9b0-4700-b51b-fb6576a62114"
ADAPTER_FILES = {"adapter_config.json": b'{"r": 16}', "adapter_model.safetensors": b"tensors"}


def _read_config(directory):
    return json.loads((directory / "adapter_config.json").read_text())


def _zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _gateway(checkpoints):
    """A client over a stand-in gateway that lists `checkpoints` and serves MODEL_ID's archive."""
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/mill/training_runs/{SESSION}/checkpoints":
            return httpx.Response(200, json={"checkpoints": checkpoints})
        if request.url.path == f"/v1/models/{MODEL_ID}/download":
            return httpx.Response(200, content=_zipped(ADAPTER_FILES))
        return httpx.Response(404)

    return httpx.Client(base_url="https://gateway.test", transport=httpx.MockTransport(respond))


def test_download_writes_the_checkpoints_archive(tmp_path):
    listed = [{"mill_path": OTHER_PATH, "fine_tuned_model_id": "ftmodel-other"},
              {"mill_path": MILL_PATH, "fine_tuned_model_id": MODEL_ID}]

    weights.download(MILL_PATH, str(tmp_path / "raw"), _gateway(listed))

    assert {path.name: path.read_bytes() for path in (tmp_path / "raw").iterdir()} == ADAPTER_FILES


@pytest.mark.parametrize(
    "listed",
    [
        pytest.param([{"mill_path": OTHER_PATH, "fine_tuned_model_id": MODEL_ID}], id="other-path-only"),
        pytest.param([{"mill_path": MILL_PATH, "fine_tuned_model_id": None}], id="not-downloadable"),
    ],
)
def test_download_refuses_a_path_with_no_downloadable_checkpoint(tmp_path, listed):
    with pytest.raises(weights.CheckpointNotFoundError, match=MILL_PATH):
        weights.download(MILL_PATH, str(tmp_path / "raw"), _gateway(listed))


def test_gateway_client_authorizes_with_the_api_key_for_the_configured_service(monkeypatch):
    monkeypatch.setenv("CRUSOE_API_KEY", "key-123")
    monkeypatch.setenv("CRUSOE_BASE_URL", "https://gateway.test")

    client = weights.gateway_client()

    assert client.headers["Authorization"] == "Bearer key-123"
    assert str(client.base_url).rstrip("/") == "https://gateway.test"


def _kimi(tmp_path, download_base):
    """A tiny Kimi K2.6 base and attention adapter, as convert_lora_adapter reads them."""
    family = conversion.kimi_k25()
    base = conversion.write_base(tmp_path / "base", family.model_type, family.config, family.base_weights)
    adapter = conversion.write_adapter(tmp_path / "download", family.native,
                                       {"base_model_name_or_path": download_base})
    return str(base), str(adapter)


@pytest.mark.parametrize(
    ("download_base", "names_local_base"),
    [
        pytest.param(HF_BASE, False, id="download-names-hf-base"),
        pytest.param(None, True, id="download-names-no-base"),
    ],
)
def test_the_output_names_the_downloaded_base_else_the_given_one(tmp_path, download_base, names_local_base):
    base, adapter = _kimi(tmp_path, download_base)

    weights.convert_lora_adapter(base_model=base, adapter_path=adapter, output_path=str(tmp_path / "peft"))

    expected = base if names_local_base else HF_BASE
    assert _read_config(tmp_path / "peft")["base_model_name_or_path"] == expected


@pytest.mark.parametrize(
    ("model_type", "conversion_format", "error"),
    [
        pytest.param("nemotron_h_omni", "peft", weights.UnsupportedModelError, id="unverified-family"),
        pytest.param("kimi_k25", "gguf", ValueError, id="unknown-format"),
    ],
)
def test_refuses_before_converting(tmp_path, model_type, conversion_format, error):
    base, adapter = _kimi(tmp_path, HF_BASE)
    config_path = pathlib.Path(base) / "config.json"
    config_path.write_text(json.dumps({**json.loads(config_path.read_text()), "model_type": model_type}))

    refused = model_type if error is weights.UnsupportedModelError else conversion_format
    with pytest.raises(error, match=repr(refused)):
        weights.convert_lora_adapter(base, adapter, str(tmp_path / "peft"), format=conversion_format)
    assert not (tmp_path / "peft").exists()


@pytest.mark.parametrize(
    ("has_index", "reads"),
    [
        pytest.param(True, ["config.json", "model.safetensors.index.json"], id="sharded-base"),
        pytest.param(False, ["config.json", "model.safetensors.index.json", "single-file header"],
                     id="single-file-base"),
    ],
)
def test_a_hugging_face_base_is_read_from_its_config_and_index_only(tmp_path, monkeypatch, has_index, reads):
    family = conversion.kimi_k25()
    hub = conversion.write_base(tmp_path / "hub", family.model_type, family.config, family.base_weights)
    fetched = []

    def hf_hub_download(repo_id, filename):
        fetched.append(filename)
        if filename.endswith("index.json") and not has_index:
            raise huggingface_hub.errors.EntryNotFoundError(filename)
        return str(hub / filename)

    def get_safetensors_metadata(repo_id):
        fetched.append("single-file header")
        index = json.loads((hub / "model.safetensors.index.json").read_text())
        return types.SimpleNamespace(weight_map=index["weight_map"])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", get_safetensors_metadata)
    adapter = conversion.write_adapter(tmp_path / "download", family.native)

    weights.convert_lora_adapter("moonshotai/Kimi-K2.6", str(adapter), str(tmp_path / "peft"))

    assert fetched == reads


@pytest.mark.parametrize(
    "base_model",
    [
        pytest.param("./no-such-base", id="missing-local-directory"),
        pytest.param("not a valid repo id!", id="invalid-hub-id"),
    ],
)
def test_a_base_that_cannot_be_read_is_refused_by_name(tmp_path, base_model):
    family = conversion.kimi_k25()
    adapter = conversion.write_adapter(tmp_path / "download", family.native)

    with pytest.raises(weights.adapter_conversion.BaseCheckpointError, match=re.escape(base_model)):
        weights.convert_lora_adapter(base_model, str(adapter), str(tmp_path / "peft"))


def test_build_lora_adapter_is_the_peft_conversion(tmp_path):
    base, adapter = _kimi(tmp_path, HF_BASE)

    weights.build_lora_adapter(base, adapter, str(tmp_path / "built"))
    weights.convert_lora_adapter(base, adapter, str(tmp_path / "converted"), format="peft")

    for name in ("adapter_config.json", "adapter_model.safetensors"):
        assert (tmp_path / "built" / name).read_bytes() == (tmp_path / "converted" / name).read_bytes()
