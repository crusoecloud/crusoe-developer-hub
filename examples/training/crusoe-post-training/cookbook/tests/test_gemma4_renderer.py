"""Gemma-4 renderers match Gemma-4's chat template token for token and train what sampling produces.

Needs the upstream trainer (requirements-games.txt) and the gemma_4_26b_a4b_it tokenizer fixture from
applications/tokenization (git-lfs); skipped without them unless CRUSOE_RENDERER_TESTS_REQUIRED=1.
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

from crusoe.post_training_cookbook import gemma4_renderer  # noqa: E402
from crusoe.post_training_cookbook import renderers as ours  # noqa: E402

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[4]
    / "applications"
    / "tokenization"
    / "tests"
    / "fixtures"
    / "gemma_4_26b_a4b_it"
    / "gemma-4-26B-A4B-it"
)
LFS_POINTER_BYTES = 200  # an un-pulled git-lfs file is a pointer of about 130 bytes
TOKENIZER = FIXTURE / "tokenizer.json"
FIXTURE_PULLED = TOKENIZER.is_file() and TOKENIZER.stat().st_size > LFS_POINTER_BYTES
if REQUIRED:
    assert FIXTURE_PULLED, f"{TOKENIZER} is missing or an un-pulled git-lfs pointer"
pytestmark = pytest.mark.skipif(not FIXTURE_PULLED, reason="the Gemma-4 tokenizer fixture is absent")

THINKING = pytest.param(ours.GEMMA4, id="thinking")
DISABLE_THINKING = pytest.param(ours.GEMMA4_DISABLE_THINKING, id="disable-thinking")
WEATHER = renderers.ToolCall(
    id="c1",
    function=renderers.ToolCall.FunctionBody(
        name="get_weather", arguments=json.dumps({"city": "Paris", "Units": "C", "days": 2, "hourly": False})
    ),
)
TIME = renderers.ToolCall(
    id="c2", function=renderers.ToolCall.FunctionBody(name="get_time", arguments=json.dumps({"zone": None}))
)
TOOLS = [
    {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
]
CONVERSATIONS = {
    "system and user": [
        {"role": "system", "content": " You classify banking queries.\n"},
        {"role": "user", "content": "  My card was declined.\n\n"},
        {"role": "assistant", "content": "declined_card_payment"},
    ],
    "no system": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "\nHello!  "}],
    "developer and text parts": [
        {
            "role": "developer",
            "content": [{"type": "text", "text": " Rule one. "}, {"type": "text", "text": "Two"}],
        },
        {"role": "user", "content": [{"type": "text", "text": " Go "}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
    ],
    "multi-turn": [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "And now?"},
        {"role": "assistant", "content": "Still here."},
    ],
    "reasoning in history": [
        {"role": "user", "content": "Rate it."},
        {"role": "assistant", "reasoning_content": "Margins fell.", "content": "Sell."},
        {"role": "user", "content": "Why?"},
        {"role": "assistant", "reasoning_content": "Item 7.\n", "content": "Margins."},
    ],
    "thought channel in past content": [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "<|channel>thought\nold<channel|>A"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "B"},
    ],
    "tool call then answer": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [WEATHER]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'},
        {"role": "assistant", "content": "21 C."},
    ],
    "tool call then a reasoned answer": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [WEATHER]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'},
        {"role": "assistant", "reasoning_content": "21 is mild.", "content": "Mild, 21 C."},
    ],
    "parallel tool calls then a user turn": [
        {"role": "user", "content": "Weather and time?"},
        {"role": "assistant", "content": "", "tool_calls": [WEATHER, TIME]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "noon"}]},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": "You're welcome."},
    ],
    "tool call being trained": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [WEATHER]},
    ],
}
# Data a renderer cannot train as sampled: its generation prompt rules the turn out.
REFUSED = {
    (ours.GEMMA4_DISABLE_THINKING, "reasoning in history"): "thinking off",
    (ours.GEMMA4, "tool call then answer"): "no reasoning",
}


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(str(FIXTURE))


@pytest.fixture(scope="module", autouse=True)
def _registered():
    ours.register()


def hf_message(message):
    """The template takes tool calls as OpenAI-style dicts with parsed arguments."""
    if "tool_calls" not in message:
        return message
    calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": json.loads(call.function.arguments)},
        }
        for call in message["tool_calls"]
    ]
    return {**message, "tool_calls": calls}


def template_text(tokenizer, messages, generation_prompt, name, tools=None):
    return tokenizer.apply_chat_template(
        [hf_message(m) for m in messages],
        tokenize=False,
        add_generation_prompt=generation_prompt,
        enable_thinking=name == ours.GEMMA4,
        tools=tools,
    )


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def expected_example(tokenizer, messages, name):
    """The template's generation prompt for the history, then its render of the answer cut at the first stop
    token; with thinking off that render lacks the prompt's prefilled empty thought channel."""
    prompt = template_text(tokenizer, messages[:-1], True, name)
    full = template_text(tokenizer, messages, False, name)
    prefill = gemma4_renderer.EMPTY_THOUGHT if name == ours.GEMMA4_DISABLE_THINKING else ""
    if prompt.endswith(gemma4_renderer.EMPTY_THOUGHT) and prefill:
        assert full.startswith(prompt.removesuffix(prefill))
        answer = full[len(prompt) - len(prefill) :]
    else:
        assert full.startswith(prompt)
        answer = full[len(prompt) :]
    prompt_ids, answer_ids = encode(tokenizer, prompt), encode(tokenizer, answer)
    stops = set(renderers.get_renderer(name, tokenizer).get_stop_sequences())
    end = next(index for index, token in enumerate(answer_ids) if token in stops)
    return prompt_ids + answer_ids[: end + 1], len(prompt_ids)


def prompt_prefixes():
    """Every history a generation prompt is built from: each conversation cut before each of its messages."""
    for key, messages in CONVERSATIONS.items():
        for cut in range(1, len(messages) + 1):
            yield pytest.param(key, cut, id=f"{key}[:{cut}]")


@pytest.mark.parametrize("name", [THINKING, DISABLE_THINKING])
@pytest.mark.parametrize(("key", "cut"), list(prompt_prefixes()))
def test_a_generation_prompt_is_the_template_render(tokenizer, name, key, cut):
    messages = CONVERSATIONS[key][:cut]
    prompt = renderers.get_renderer(name, tokenizer).build_generation_prompt(messages).to_ints()
    assert prompt == encode(tokenizer, template_text(tokenizer, messages, True, name))


@pytest.mark.parametrize(
    ("name", "key"),
    [
        pytest.param(name, key, id=f"{key}-{name.removeprefix(ours.PREFIX)}")
        for name in (ours.GEMMA4, ours.GEMMA4_DISABLE_THINKING)
        for key in CONVERSATIONS
        if (name, key) not in REFUSED
    ],
)
def test_a_supervised_example_is_the_generation_prompt_then_the_answer(tokenizer, name, key):
    model_input, weights = renderers.get_renderer(name, tokenizer).build_supervised_example(
        CONVERSATIONS[key]
    )
    tokens, prompt_length = expected_example(tokenizer, CONVERSATIONS[key], name)
    assert model_input.to_ints() == tokens, tokenizer.decode(model_input.to_ints())
    assert weights.tolist() == [0.0] * prompt_length + [1.0] * (len(tokens) - prompt_length)


@pytest.mark.parametrize(
    ("name", "key", "trained"),
    [
        pytest.param(
            ours.GEMMA4_DISABLE_THINKING, "system and user", "declined_card_payment<turn|>", id="answer"
        ),
        pytest.param(
            ours.GEMMA4,
            "reasoning in history",
            "<|channel>thought\nItem 7.\n\n<channel|>Margins.<turn|>",
            id="reasoning",
        ),
        pytest.param(
            ours.GEMMA4_DISABLE_THINKING,
            "tool call being trained",
            '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:2,hourly:false,Units:<|"|>C<|"|>}'
            "<tool_call|><|tool_response>",
            id="tool-call",
        ),
    ],
)
def test_the_trained_span_is_the_answer_through_its_stop_token(tokenizer, name, key, trained):
    model_input, weights = renderers.get_renderer(name, tokenizer).build_supervised_example(
        CONVERSATIONS[key]
    )
    span = [token for token, weight in zip(model_input.to_ints(), weights.tolist(), strict=True) if weight]
    assert tokenizer.decode(span) == trained


@pytest.mark.parametrize(("name", "key"), [pytest.param(*case, id=case[1]) for case in REFUSED])
def test_a_turn_the_generation_prompt_rules_out_is_refused(tokenizer, name, key):
    renderer = renderers.get_renderer(name, tokenizer)
    with pytest.raises(exceptions.RendererError, match=REFUSED[name, key]):
        renderer.build_supervised_example(CONVERSATIONS[key])


def test_tool_declarations_render_as_the_template_renders_them(tokenizer):
    renderer = renderers.get_renderer(ours.GEMMA4, tokenizer)
    conversation = CONVERSATIONS["tool call then answer"]
    messages = renderer.create_conversation_prefix_with_tools(TOOLS, " Use tools. ") + conversation[:-1]
    tools = [{"type": "function", "function": tool} for tool in TOOLS]
    history = [{"role": "system", "content": " Use tools. "}, *conversation[:-1]]
    expected = encode(tokenizer, template_text(tokenizer, history, True, ours.GEMMA4, tools=tools))
    assert renderer.build_generation_prompt(messages).to_ints() == expected


@pytest.mark.parametrize("name", [THINKING, DISABLE_THINKING])
def test_the_stop_tokens_are_the_generation_config_eos_ids(tokenizer, name):
    eos = json.loads((FIXTURE / "generation_config.json").read_text())["eos_token_id"]
    assert sorted(renderers.get_renderer(name, tokenizer).get_stop_sequences()) == sorted(eos)


@pytest.mark.parametrize(
    ("name", "key", "expected"),
    [
        pytest.param(
            ours.GEMMA4,
            "reasoning in history",
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Item 7.\n"},
                    {"type": "text", "text": "Margins."},
                ],
            },
            id="reasoning",
        ),
        pytest.param(
            ours.GEMMA4_DISABLE_THINKING,
            "tool call being trained",
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [("get_weather", {"city": "Paris", "Units": "C", "days": 2, "hourly": False})],
            },
            id="tool-call",
        ),
    ],
)
def test_a_trained_answer_parses_back_to_its_message(tokenizer, name, key, expected):
    renderer = renderers.get_renderer(name, tokenizer)
    model_input, weights = renderer.build_supervised_example(CONVERSATIONS[key])
    span = [token for token, weight in zip(model_input.to_ints(), weights.tolist(), strict=True) if weight]
    message, termination = renderer.parse_response(span)
    assert termination == renderers.ParseTermination.STOP_SEQUENCE
    calls = [
        (call.function.name, json.loads(call.function.arguments)) for call in message.get("tool_calls", [])
    ]
    assert {**message, **({"tool_calls": calls} if calls else {})} == expected


def test_a_truncated_answer_parses_as_malformed(tokenizer):
    renderer = renderers.get_renderer(ours.GEMMA4_DISABLE_THINKING, tokenizer)
    _, termination = renderer.parse_response(encode(tokenizer, "Still thinking"))
    assert termination == renderers.ParseTermination.MALFORMED


@pytest.mark.parametrize(
    ("name", "sampled", "answer"),
    [
        pytest.param(ours.GEMMA4, "<|channel>thought\nPlan it.\n<channel|>Final.<turn|>", "Final.", id="closed"),
        pytest.param(ours.GEMMA4, "<|channel>thought\nStill planning", "", id="unclosed"),
        pytest.param(ours.GEMMA4_DISABLE_THINKING, "Final.<turn|>", "Final.", id="thinking-off"),
    ],
)
def test_the_parsed_answer_is_what_ifeval_scoring_grades(tokenizer, name, sampled, answer):
    """parse_response's answer text and scoring.ifeval.answer_text agree: the reward grades what the renderer
    reads back, and an unclosed thought channel has no answer in either."""
    from crusoe.post_training_cookbook.scoring.ifeval import answer_text

    tokens = encode(tokenizer, sampled)
    message, _ = renderers.get_renderer(name, tokenizer).parse_response(tokens)
    content = message["content"]
    parsed = content if isinstance(content, str) else "".join(p.get("text", "") for p in content)
    assert parsed == answer_text(tokenizer, tokens) == answer
