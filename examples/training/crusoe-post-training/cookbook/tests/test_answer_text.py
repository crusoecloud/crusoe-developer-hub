from crusoe.post_training_cookbook.scoring.ifeval import answer_text


class _Tok:
    """Gemma-like tokenizer: ids 100/101 are the special reasoning open/close tokens."""
    unk_token_id = 3
    _vocab = {"<|channel>": 100, "<channel|>": 101}

    def __init__(self, has_channel=True):
        self.has_channel = has_channel

    def convert_tokens_to_ids(self, t):
        return self._vocab[t] if self.has_channel else self.unk_token_id

    def decode(self, toks, skip_special_tokens=True):
        special = (100, 101) if self.has_channel else ()
        return " ".join(str(t) for t in toks if not (skip_special_tokens and t in special))


def test_reasoning_channel_is_removed_before_grading():
    assert answer_text(_Tok(), [100, 7, 8, 101, 9, 10]) == "9 10"


def test_unclosed_channel_has_no_answer():
    assert answer_text(_Tok(), [5, 100, 7, 8]) == ""


def test_plain_answer_is_unchanged():
    assert answer_text(_Tok(), [5, 6]) == "5 6"


def test_tokenizer_without_channel_tokens_decodes_everything():
    assert answer_text(_Tok(has_channel=False), [100, 7, 101, 9]) == "100 7 101 9"


class _BareTok:
    def decode(self, toks, skip_special_tokens=True):
        return " ".join(str(t) for t in toks)


def test_tokenizer_without_token_lookup_decodes_everything():
    assert answer_text(_BareTok(), [5, 6]) == "5 6"
