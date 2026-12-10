"""The packaged DeepSeek-V4.1 chat template where it must agree with the model repo's encoding.py."""

import pytest
from jinja2 import TemplateError
from transformers.utils.chat_template_utils import render_jinja_template

from crusoe.post_training_cookbook.data import chat_template_text

TEMPLATE = chat_template_text("deepseek_v4_1_flash")


def _tool_turn(arguments):
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}
    return [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "reasoning_content": "t", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]


def _render(messages):
    rendered, _ = render_jinja_template([messages], chat_template=TEMPLATE, add_generation_prompt=True,
                                        thinking_mode="thinking")
    return rendered[0]


def test_a_tool_result_turn_keeps_the_in_flight_reasoning():
    text = _render(_tool_turn({"city": "SF"}))
    assert "<｜Assistant｜><think>t</think>" in text
    assert text.endswith("<tool_result>sunny</tool_result><｜Assistant｜><think>")


def test_json_string_arguments_are_refused_not_rendered_as_one_parameter():
    with pytest.raises(TemplateError, match="arguments is a JSON string"):
        _render(_tool_turn('{"city": "SF"}'))
