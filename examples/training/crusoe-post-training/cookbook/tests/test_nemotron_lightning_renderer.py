"""Lightning renderers match Lightning's chat template token for token and train the reasoning.

Needs the upstream trainer (requirements-games.txt) and the Lightning tokenizer fixture from
applications/tokenization (git-lfs). The package suite skips them; the crusoe-post-training-cookbook:renderers
CI job sets CRUSOE_RENDERER_TESTS_REQUIRED=1, where a missing dependency or fixture fails instead.
"""

import importlib
import json
import os
import pathlib

import pytest

from crusoe.post_training_cookbook._upstream import TRAINER_PACKAGE

REQUIRED = os.environ.get("CRUSOE_RENDERER_TESTS_REQUIRED") == "1"


def _module(name):
    return importlib.import_module(name) if REQUIRED else pytest.importorskip(name)


renderers = _module(TRAINER_PACKAGE + ".renderers")
exceptions = _module(TRAINER_PACKAGE + ".exceptions")
transformers = _module("transformers")

from crusoe.post_training_cookbook import renderers as lightning  # noqa: E402

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[4] / "applications" / "tokenization" / "tests" / "fixtures"
    / "nemotron_h_3_5_lightning_30b_a3b" / "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
)
LFS_POINTER_BYTES = 200  # an un-pulled git-lfs file is a pointer of about 130 bytes
TOKENIZER = FIXTURE / "tokenizer.json"
FIXTURE_PULLED = TOKENIZER.is_file() and TOKENIZER.stat().st_size > LFS_POINTER_BYTES
if REQUIRED:
    assert FIXTURE_PULLED, f"{TOKENIZER} is missing or an un-pulled git-lfs pointer"
pytestmark = pytest.mark.skipif(not FIXTURE_PULLED, reason="the Lightning tokenizer fixture is absent")

PADDED_SYSTEM = {"role": "system", "content": "You summarize filings.\n"}
PADDED_USER = {"role": "user", "content": "  Summarize the 10-K.\n\n"}
REASONED = {"role": "assistant", "reasoning_content": "Read item 7.", "content": "Revenue rose."}
LOOKUP = renderers.ToolCall(
    id="c1", function=renderers.ToolCall.FunctionBody(name="lookup", arguments=json.dumps({"q": "ACME"}))
)
CONVERSATIONS = {
    "padded system and user": [
        PADDED_SYSTEM, PADDED_USER, {"role": "assistant", "content": "Revenue rose.\n"}
    ],
    "reasoning": [PADDED_USER, REASONED],
    "reasoning ending in a newline": [
        {"role": "user", "content": "Rate it."},
        {"role": "assistant", "reasoning_content": "Margins fell.\n", "content": "\nSell. "},
    ],
    "blank reasoning": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "reasoning_content": " \n", "content": "Hello"},
    ],
    "reasoning in history": [
        PADDED_USER,
        REASONED,
        {"role": "user", "content": "And margins? "},
        {"role": "assistant", "reasoning_content": "Item 8.", "content": "Down 2 points."},
    ],
    "assistant text with leading whitespace": [
        {"role": "user", "content": "Rate it."},
        {"role": "assistant", "content": "\n Sell.\n"},
    ],
    "padded tool call in history": [
        {"role": "user", "content": "Rate it."},
        {"role": "assistant", "content": " Checking. ", "tool_calls": [LOOKUP]},
        {"role": "tool", "content": "  Margins fell.\n"},
        {"role": "assistant", "content": "Sell."},
        {"role": "user", "content": "And now? "},
        {"role": "assistant", "content": "Hold."},
    ],
}


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(str(FIXTURE))


@pytest.fixture(scope="module", autouse=True)
def _registered():
    lightning.register()


def hf_message(message):
    """The template takes tool calls as OpenAI-style dicts with parsed arguments."""
    if "tool_calls" not in message:
        return message
    calls = [
        {
            "type": "function",
            "function": {"name": call.function.name, "arguments": json.loads(call.function.arguments)},
        }
        for call in message["tool_calls"]
    ]
    return {**message, "tool_calls": calls}


def template_tokens(tokenizer, messages, generation_prompt, thinking=True):
    text = tokenizer.apply_chat_template(
        [hf_message(m) for m in messages],
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=thinking,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def supervised(tokenizer, messages):
    renderer = renderers.get_renderer(lightning.LIGHTNING, tokenizer)
    model_input, weights = renderer.build_supervised_example(messages)
    return model_input.to_ints(), weights.tolist()


@pytest.mark.parametrize("name", CONVERSATIONS)
def test_a_supervised_example_is_the_template_render(tokenizer, name):
    tokens, _ = supervised(tokenizer, CONVERSATIONS[name])
    expected = template_tokens(tokenizer, CONVERSATIONS[name], generation_prompt=False)
    # The template closes the last turn with a newline the trained span does not include.
    newline = len(tokenizer.encode("\n", add_special_tokens=False))
    assert tokens in (expected, expected[:-newline]), (tokenizer.decode(tokens), tokenizer.decode(expected))


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(lightning.LIGHTNING, id="thinking"),
        pytest.param(lightning.LIGHTNING_DISABLE_THINKING, id="disable-thinking"),
    ],
)
def test_a_generation_prompt_keeps_system_and_user_whitespace(tokenizer, name):
    prompt = renderers.get_renderer(name, tokenizer).build_generation_prompt([PADDED_SYSTEM, PADDED_USER])
    thinking = name == lightning.LIGHTNING
    messages = [PADDED_SYSTEM, PADDED_USER]
    expected = template_tokens(tokenizer, messages, generation_prompt=True, thinking=thinking)
    assert prompt.to_ints() == expected


def test_the_reasoning_is_trained(tokenizer):
    tokens, weights = supervised(tokenizer, CONVERSATIONS["reasoning"])
    trained = [token for token, weight in zip(tokens, weights, strict=True) if weight]
    # The generation prompt ends in "<think>\n", so the trained span starts at the reasoning itself.
    assert tokenizer.decode(trained) == "Read item 7.</think>Revenue rose.<|im_end|>"


def test_the_disable_thinking_renderer_refuses_reasoning_rather_than_dropping_it(tokenizer):
    renderer = renderers.get_renderer(lightning.LIGHTNING_DISABLE_THINKING, tokenizer)
    with pytest.raises(exceptions.RendererError):
        renderer.build_supervised_example(CONVERSATIONS["reasoning"])
