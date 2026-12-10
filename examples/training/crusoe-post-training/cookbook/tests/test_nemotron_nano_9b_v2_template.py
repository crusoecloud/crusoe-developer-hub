"""The packaged Nemotron-Nano-9B-v2 chat template's thinking switch: the hub template reads only /think and /no_think
from the turns and ignores `enable_thinking`, which the apps/TACO recipe relies on to keep reasoning off."""

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from crusoe.post_training_cookbook.data import chat_template_text

TEMPLATE = chat_template_text("nemotron_nano_9b_v2")
USER = {"role": "user", "content": "hi"}
ASSISTANT_HEADER = "<SPECIAL_11>Assistant\n"


def _render(messages, **kwargs):
    rendered, _ = render_jinja_template([messages], chat_template=TEMPLATE, add_generation_prompt=True, **kwargs)
    return rendered[0]


@pytest.mark.parametrize("kwargs, ending", [
    pytest.param({}, ASSISTANT_HEADER + "<think>\n", id="unset-thinks-as-the-hub-template"),
    pytest.param({"enable_thinking": True}, ASSISTANT_HEADER + "<think>\n", id="true-thinks"),
    pytest.param({"enable_thinking": False}, ASSISTANT_HEADER + "<think></think>", id="false-closes-think"),
])
def test_the_generation_prompt_follows_enable_thinking(kwargs, ending):
    assert _render([USER], **kwargs).endswith(ending)


def test_false_renders_exactly_what_a_no_think_system_turn_renders():
    assert _render([USER], enable_thinking=False) == _render([{"role": "system", "content": "/no_think"}, USER])


def test_a_think_turn_still_overrides_the_kwarg():
    """The hub template's own switch keeps working: an explicit /think in the turns wins over enable_thinking=False."""
    assert _render([{"role": "user", "content": "hi /think"}], enable_thinking=False).endswith(
        ASSISTANT_HEADER + "<think>\n")
