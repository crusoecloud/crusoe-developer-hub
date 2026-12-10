"""The cookbook's client declares the recipe's adapter on its ServiceConfig, so the session builds
the model while it provisions and the training client the driver asks for is ready at once."""
from __future__ import annotations

import types

import pytest

post_training = pytest.importorskip("crusoe.post_training")
from crusoe.post_training import LoraSampling, LoraTraining  # noqa: E402

from crusoe.post_training_cookbook.client import ServiceClient  # noqa: E402

BASE = "Qwen/Qwen3.8-27B"
CHECKPOINT = "mill://msess_earlier/weights/step-100"


class _Rest:
    """Answers weights_info for CHECKPOINT: rank 64, train_mlp unrecorded, the unembedding off."""

    def get_weights_info_by_checkpoint_path(self, path):
        if path != CHECKPOINT:
            raise post_training.NotFoundError.__new__(post_training.NotFoundError)
        info = types.SimpleNamespace(lora_rank=64, train_attn=True, train_mlp=None, train_unembed=False)
        return types.SimpleNamespace(result=lambda: info)


class _RecordingClient:
    def __init__(self, service_config=None, **_kwargs):
        self.service_config = service_config
        self.starts = []

    def create_rest_client(self):
        return _Rest()

    def close(self):
        self.closed = True

    def create_training_client(self, checkpoint=None):
        self.starts.append(checkpoint)
        return object()


@pytest.mark.parametrize("cfg, lora", [
    pytest.param({"service": {"base_model": BASE}, "lora": {"rank": 16}},
                 LoraTraining(rank=16, train_attn=True, train_mlp=False, train_unembed=False),
                 id="the-recipes-rank-attention-only"),
    pytest.param({"service": {"base_model": BASE, "rank": 32, "train_mlp": True}, "lora": {"rank": 16}},
                 LoraTraining(rank=32, train_attn=True, train_mlp=True, train_unembed=False),
                 id="service-overrides-the-rank-and-the-mlp"),
    pytest.param({"service": {"base_model": BASE, "train_attn": False, "train_unembed": True},
                  "lora": {"rank": 16}},
                 LoraTraining(rank=16, train_attn=False, train_mlp=False, train_unembed=True),
                 id="every-switch-is-the-recipes"),
])
def test_the_session_declares_the_recipes_adapter(monkeypatch, cfg, lora):
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setattr(post_training, "ServiceClient", _RecordingClient)
    service_config = ServiceClient(config=cfg)._sc.service_config
    (row,) = service_config.training_client_base_models
    assert (row.base_model, row.config) == (BASE, lora)
    (sampler,) = service_config.sampling_client_base_models
    assert (sampler.base_model, sampler.config) == (BASE, LoraSampling(max_rank=lora.rank))


def test_a_recipe_without_a_rank_is_refused_before_a_session_opens(monkeypatch):
    """The sampler must be served at a declared rank, so there is nothing to default to."""
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setattr(post_training, "ServiceClient", _RecordingClient)
    with pytest.raises(ValueError, match="LoRA rank is required"):
        ServiceClient(config={"service": {"base_model": BASE}})



@pytest.mark.parametrize("call, started", [
    pytest.param(lambda client: client.create_training_client(), None, id="fresh"),
    pytest.param(lambda client: client.create_training_client(checkpoint=CHECKPOINT), CHECKPOINT,
                 id="from-a-checkpoint"),
])
def test_the_training_client_names_only_where_it_starts(monkeypatch, call, started):
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setattr(post_training, "ServiceClient", _RecordingClient)
    client = ServiceClient(config={"service": {"base_model": BASE}, "lora": {"rank": 16}})
    call(client)
    assert client._sc.starts == [started]


@pytest.mark.parametrize("cfg", [
    pytest.param({"service": {"base_model": BASE}}, id="a-recipe-without-a-rank"),
    pytest.param({"service": {"base_model": BASE}, "lora": {"rank": 16}}, id="a-recipe-of-another-rank"),
])
def test_a_resume_declares_the_checkpoints_adapter_not_the_recipes(monkeypatch, cfg):
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setattr(post_training, "ServiceClient", _RecordingClient)
    service_config = ServiceClient(config=cfg, checkpoint=CHECKPOINT)._sc.service_config
    (row,) = service_config.training_client_base_models
    assert row.config == LoraTraining(rank=64, train_attn=True, train_mlp=True, train_unembed=False)
    (sampler,) = service_config.sampling_client_base_models
    assert sampler.config == LoraSampling(max_rank=64)


def test_a_resume_of_a_checkpoint_recording_no_shape_declares_the_recipes_adapter(monkeypatch):
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    lookups = []
    monkeypatch.setattr(post_training, "ServiceClient",
                        lambda **kw: lookups.append(_RecordingClient(**kw)) or lookups[-1])
    cfg = {"service": {"base_model": BASE}, "lora": {"rank": 16}}
    client = ServiceClient(config=cfg, checkpoint="mill://old/weights/s")
    (row,) = client._sc.service_config.training_client_base_models
    assert row.config.rank == 16 and lookups[0].closed
