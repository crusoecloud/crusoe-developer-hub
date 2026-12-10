"""The packaged GLM-5.3 chat template's thinking switch, which the hub template lacks."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from crusoe.post_training_cookbook.data import chat_template_text

TEMPLATE = chat_template_text("glm_5_3")
GENERATION_PROMPT = "<|assistant|><think>"


def _render(**kwargs):
    rendered, _ = render_jinja_template([[{"role": "user", "content": "hi"}]], chat_template=TEMPLATE,
                                        add_generation_prompt=True, **kwargs)
    return rendered[0]


@pytest.mark.parametrize("kwargs, ending", [
    pytest.param({}, GENERATION_PROMPT, id="unset-thinks-as-the-hub-template"),
    pytest.param({"enable_thinking": True}, GENERATION_PROMPT, id="true-thinks"),
    pytest.param({"enable_thinking": False}, GENERATION_PROMPT + "</think>", id="false-closes-think"),
])
def test_the_generation_prompt_follows_enable_thinking(kwargs, ending):
    assert _render(**kwargs).endswith(ending)
