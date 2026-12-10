"""`data.prompt_style` — chat (the model's own template) vs completion (plain text).

The reason this switch exists is a silent failure, not a preference. A base repo ships the
same `chat_template` as its instruct sibling — it is a tokenizer artifact — so
`apply_chat_template` succeeds on a checkpoint that was never trained to END a chat turn.
Nothing raises; the model just runs on, and the grader reads an answer to a question the
model invented. These tests pin the switch and, more importantly, the stop sequence that
comes with it.
"""

import pytest

from crusoe.post_training_cookbook.data import DEFAULT_COMPLETION_TEMPLATE, Renderer


class FakeTokenizer:
    """Records what it was asked to encode, so a test can assert on the TEXT."""

    def __init__(self):
        self.last_text = None
        self.chat_calls = 0

    def __call__(self, text, add_special_tokens=False):
        self.last_text = text
        return {"input_ids": list(range(len(text.split())))}

    def apply_chat_template(self, messages, **kwargs):
        self.chat_calls += 1
        return [1, 2, 3, 4]


def make(style=None, **data):
    tok = FakeTokenizer()
    cfg = {"rollout": {"max_prompt_len": 64}, "data": dict(data)}
    if style:
        cfg["data"]["prompt_style"] = style
    return tok, Renderer(tok, cfg)


MESSAGES = [{"role": "user", "content": "How many apples?"}]


class TestChatIsStillTheDefault:
    def test_no_prompt_style_means_the_chat_template(self):
        tok, r = make()
        r.prompt_ids(MESSAGES)
        assert tok.chat_calls == 1, "a recipe that says nothing must behave exactly as before"

    def test_chat_style_sends_no_stop_strings(self):
        """The chat template's own end-of-turn token ends the turn."""
        assert make("chat")[1].stop_sequences() == []


class TestCompletionStyle:
    def test_it_never_touches_the_chat_template(self):
        tok, r = make("completion")
        r.prompt_ids(MESSAGES)
        assert tok.chat_calls == 0

    def test_the_row_is_rendered_through_the_template(self):
        tok, r = make("completion")
        r.prompt_ids(MESSAGES)
        assert tok.last_text == "User: How many apples?\n\nAssistant:"

    def test_the_prefix_leads_and_the_question_follows(self):
        """Few-shot examples ride in `prompt_prefix`, ahead of the rendered row."""
        tok, r = make("completion", prompt_prefix="User: demo?\n\nAssistant: yes\n\n")
        r.prompt_ids(MESSAGES)
        assert tok.last_text.startswith("User: demo?\n\nAssistant: yes\n\n")
        assert tok.last_text.endswith("User: How many apples?\n\nAssistant:")

    def test_the_stop_is_the_templates_own_turn_opener(self):
        """Derived, not configured: two settings that must agree are one setting."""
        assert make("completion")[1].stop_sequences() == ["\nUser:"]

    def test_the_stop_carries_no_trailing_space(self):
        """The template opens with 'User: ' — a stop keeping that space would miss the
        model's own '\\nUser:' by one character, and the base model would run on."""
        assert all(not s.endswith(" ") for s in make("completion")[1].stop_sequences())

    def test_a_custom_template_moves_the_stop_with_it(self):
        _, r = make("completion", completion_template="Q: {content}\nA:")
        assert r.stop_sequences() == ["\nQ:"]

    def test_several_messages_are_joined_rather_than_dropped(self):
        tok, r = make("completion")
        r.prompt_ids([{"role": "user", "content": "one"}, {"role": "user", "content": "two"}])
        assert "one" in tok.last_text and "two" in tok.last_text

    def test_an_overlong_prompt_is_truncated_not_dropped(self):
        """Same contract as the chat path: batch sizes stay equal."""
        tok = FakeTokenizer()
        r = Renderer(tok, {"rollout": {"max_prompt_len": 3},
                           "data": {"prompt_style": "completion"}})
        assert len(r.prompt_ids([{"role": "user", "content": "a b c d e f g"}])) == 3


class TestRefusals:
    def test_an_unknown_style_is_refused_by_name(self):
        with pytest.raises(ValueError, match="prompt_style"):
            make("role_colon")

    def test_a_template_without_the_placeholder_is_refused(self):
        """Otherwise the row's question silently vanishes and every prompt is the same."""
        with pytest.raises(ValueError, match="content"):
            make("completion", completion_template="User: ask something\n\nAssistant:")

    def test_the_default_template_is_the_documented_one(self):
        assert DEFAULT_COMPLETION_TEMPLATE == "User: {content}\n\nAssistant:"


class TestChatTemplateOverride:
    def test_a_packaged_template_replaces_the_tokenizer_s(self):
        tok, _ = make(chat_template="deepseek_v4_1_flash")
        assert "thinking_mode" in tok.chat_template

    def test_an_unknown_template_is_refused(self):
        with pytest.raises(ValueError, match="neither a file nor a packaged template"):
            make(chat_template="no_such_template")
