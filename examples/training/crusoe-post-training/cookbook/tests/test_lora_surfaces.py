"""The three LoRA surfaces are recipe keys; unset, the client trains attention only. Driven through the
deprecated create_lora_training_client on purpose: it still passes them as arguments."""

import pytest

from crusoe.post_training_cookbook.client import ServiceClient


class _FakeSDK:
    def create_lora_training_client(self, **kw):
        self.kw = kw
        return object()


def _create(section: dict) -> dict:
    client = ServiceClient.__new__(ServiceClient)        # skip the SDK connection
    client.cfg = {"service": {"base_model": "Qwen/Qwen3.6-35B-A3B", **section}, "lora": {"rank": 16}}
    client._sc = _FakeSDK()
    with pytest.warns(DeprecationWarning, match="create_training_client"):
        client.create_lora_training_client()
    return {k: client._sc.kw[k] for k in ("train_attn", "train_mlp", "train_unembed")}


def test_unset_surfaces_default_to_attention_only():
    """The SDK defaults all three to True; a sampler serves only what its spec's lora_targets
    wraps, so the client must not inherit that."""
    assert _create({}) == {"train_attn": True, "train_mlp": False, "train_unembed": False}


def test_each_surface_is_read_from_the_recipe():
    got = _create({"train_attn": False, "train_mlp": True, "train_unembed": True})
    assert got == {"train_attn": False, "train_mlp": True, "train_unembed": True}
