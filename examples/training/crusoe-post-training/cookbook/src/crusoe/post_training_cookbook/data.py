"""Data: streaming jsonl rows, fixed-size batches, and chat-template rendering.

`iter_rows` streams — apps_taco_train.jsonl is 4.5 GB and must never be loaded whole.
`Renderer` is the prompt path; note it normalizes transformers 5.x's BatchEncoding return
(see the comment inside — getting that wrong silently produces 2-token string prompts).
"""
from __future__ import annotations

import importlib.resources
import json
import pathlib
import random
from collections.abc import Iterator


def iter_rows(path: str, shuffle: bool, seed: int = 0, buf_size: int = 8192,
              limit: int | None = None,
              difficulty_weights: dict | None = None) -> Iterator[dict]:
    """Stream jsonl rows: {"input": [messages], "label": "<input_output json>"}.

    apps_taco_train.jsonl is 4.5 GB — never load it. `shuffle` uses a bounded reservoir
    buffer (seeded → reproducible across drivers) instead of a global permutation.

    difficulty_weights re-shapes the mix by REJECTION on the stream (e.g.
    {"easy": 0.3, "mid": 1.0, "hard": 1.5}): a row survives with probability
    w/max(w). The corpus is easy 11441 / mid 9998 / hard 6225, so uniform sampling
    spends 41% of every batch on the band that saturates first — measured, easy pass@1 starts
    near 0.67 and does not gain, while hard climbs from ~0.02 and is still improving when a run
    ends. Rejection (not duplication) keeps every
    prompt distinct; the cost is reading more lines per accepted row, which is free
    next to generation.
    """
    rng = random.Random(seed)
    _wmax = max(difficulty_weights.values()) if difficulty_weights else 1.0

    def _keep(row: dict) -> bool:
        if not difficulty_weights:
            return True
        w = difficulty_weights.get(str(row.get("difficulty", "")).lower())
        if w is None:                      # unlabelled rows are never silently dropped
            return True
        return rng.random() < (float(w) / _wmax)
    buf: list[dict] = []
    n = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not _keep(row):
                continue
            if not shuffle:
                yield row
                n += 1
                if limit and n >= limit:
                    return
                continue
            buf.append(row)
            if len(buf) >= buf_size:
                i = rng.randrange(len(buf))
                buf[i], buf[-1] = buf[-1], buf[i]
                yield buf.pop()
                n += 1
                if limit and n >= limit:
                    return
    rng.shuffle(buf)
    for row in buf:
        yield row
        n += 1
        if limit and n >= limit:
            return


def batches(path: str, batch_size: int, shuffle: bool, seed: int = 0,
            difficulty_weights: dict | None = None) -> Iterator[list[dict]]:
    """Infinite epochs of fixed-size prompt batches (drop_last)."""
    for epoch in range(10 ** 9):
        cur: list[dict] = []
        for row in iter_rows(path, shuffle, seed=seed + epoch,
                             difficulty_weights=difficulty_weights):
            cur.append(row)
            if len(cur) == batch_size:
                yield cur
                cur = []


#: `data.completion_template` default. `{content}` is the row's user turn; the trailing
#: "Assistant:" is the generation cue. The `\nUser:` that opens a turn is also what ENDS the
#: model's turn, which is why the stop sequence is derived from this string rather than
#: configured separately — two settings that must agree are one setting.
DEFAULT_COMPLETION_TEMPLATE = "User: {content}\n\nAssistant:"


def chat_template_text(name: str) -> str:
    """`data.chat_template`: a file path, or the stem of a template shipped in this package's templates/."""
    path = pathlib.Path(name)
    if path.is_file():
        return path.read_text()
    packaged = importlib.resources.files(__package__).joinpath("templates", f"{name}.jinja")
    if not packaged.is_file():
        raise ValueError(f"data.chat_template={name!r} is neither a file nor a packaged template")
    return packaged.read_text()


class Renderer:
    """messages -> prompt token ids, in one of two styles.

    ``chat`` (the default) applies the model's own chat template with the config's
    ``data.chat_template_kwargs`` (e.g. ``enable_thinking: false``). ``data.chat_template``
    replaces that template, for a base whose tokenizer ships none (DeepSeek-V4.1).

    ``completion`` renders plain text through ``data.completion_template`` instead, with an
    optional ``data.prompt_prefix`` in front (few-shot examples). THIS IS FOR BASE
    CHECKPOINTS, and it is not a style preference. A base repo ships the same
    ``chat_template`` as its instruct sibling — it is a tokenizer artifact, byte-identical in
    both, so ``apply_chat_template`` "works" on a base model and silently prompts it in a
    format it was never trained to END: Qwen3.5-9B-Base sets ``eos_token`` to
    ``<|endoftext|>`` where the instruct sibling sets ``<|im_end|>``. Measured on
    Qwen3.5-9B-Base x GSM8K, the chat template scores .875 to completion-style's .750 — the
    template is borrowing instruct behaviour the checkpoint does not really have.
    """

    def __init__(self, tokenizer, cfg: dict) -> None:
        self.tok = tokenizer
        data = (cfg.get("data", {}) or {})
        self.kwargs = data.get("chat_template_kwargs", {}) or {}
        if data.get("chat_template"):
            self.tok.chat_template = chat_template_text(data["chat_template"])
        self.style = str(data.get("prompt_style", "chat")).lower()
        if self.style not in ("chat", "completion"):
            raise ValueError(
                f"data.prompt_style={self.style!r}: expected 'chat' (the model's own chat "
                "template) or 'completion' (plain text, for a base checkpoint)")
        self.prefix = data.get("prompt_prefix", "") or ""
        self.template = data.get("completion_template") or DEFAULT_COMPLETION_TEMPLATE
        if self.style == "completion" and "{content}" not in self.template:
            raise ValueError("data.completion_template must contain {content} — it is where "
                             "the row's user turn goes")
        self.max_prompt_len = cfg["rollout"].get("max_prompt_len", 2048)

    def stop_sequences(self) -> list[str]:
        """What ends the model's turn. Empty under `chat`, where the template's own end-of-turn
        token does the job; under `completion` it is the template's turn opener, so a base
        model cannot run on into a fabricated next turn — which it will, and the grader would
        then read the answer to a question the model invented."""
        if self.style != "completion":
            return []
        # `.strip()`, not `.strip("\n")`: "User: {content}" opens with "User: " and a stop
        # carrying that trailing space would miss the model's own "\nUser:" by one character.
        opener = self.template.split("{content}")[0].strip()
        return [f"\n{opener}"] if opener else []

    def prompt_ids(self, messages: list[dict]) -> list[int] | None:
        """Over-long prompts are truncated on the right rather than dropped, so batch sizes
        stay equal."""
        if self.style == "completion":
            content = "\n\n".join(m.get("content", "") for m in messages)
            text = self.prefix + self.template.format(content=content)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            return ids[: self.max_prompt_len]
        out = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                          return_dict=False, **self.kwargs)
        # transformers 5.x returns a BatchEncoding (keys input_ids/attention_mask) unless
        # return_dict=False, and may nest a batch dim. Taking len()/list() of that yields
        # ['input_ids','attention_mask'] — i.e. a 2-"token" prompt of strings, which sails
        # past every type check and silently destroys the run. Normalize defensively.
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], (list, tuple)):
            out = out[0]
        ids = [int(t) for t in out]                # also asserts these really are token ids
        if len(ids) > self.max_prompt_len:
            ids = ids[: self.max_prompt_len]
        return ids
