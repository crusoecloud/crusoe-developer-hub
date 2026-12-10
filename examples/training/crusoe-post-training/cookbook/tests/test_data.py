"""Prompt rendering: one implementation (data.Renderer) behind the sampling client's
render_prompt, and it survives transformers 5.x's BatchEncoding return shape."""
import pytest

from crusoe.post_training_cookbook import client, data


class _Tok:
    """apply_chat_template stand-in: returns whatever shape the test asks for."""

    def __init__(self, shape):
        self.shape = shape
        self.calls = []

    def apply_chat_template(self, messages, **kw):
        self.calls.append(kw)
        ids = list(range(10))
        if self.shape == "dict":
            return {"input_ids": ids, "attention_mask": [1] * 10}
        if self.shape == "nested":
            return [ids]
        return ids


_CFG = {"rollout": {"max_prompt_len": 6}, "data": {"chat_template_kwargs": {"enable_thinking": False}}}


@pytest.mark.parametrize("shape", ["flat", "dict", "nested"])
def test_renderer_normalizes_every_return_shape_and_truncates_right(shape):
    tok = _Tok(shape)
    ids = data.Renderer(tok, _CFG).prompt_ids([{"role": "user", "content": "x"}])
    assert ids == [0, 1, 2, 3, 4, 5]
    assert tok.calls[0]["enable_thinking"] is False and tok.calls[0]["add_generation_prompt"]


def test_sampling_client_renders_through_the_same_renderer():
    tok = _Tok("dict")
    sc = client._SamplingClient(inner=None, cfg=_CFG, tokenizer=tok)
    mi = sc.render_prompt([{"role": "user", "content": "x"}])
    assert list(mi.to_ints()) == [0, 1, 2, 3, 4, 5]
    assert isinstance(sc._renderer, data.Renderer)
