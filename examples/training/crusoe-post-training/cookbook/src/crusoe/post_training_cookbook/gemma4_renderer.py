"""Gemma-4 renderers: history renders as the chat template renders it; a supervised example is the
generation prompt (thinking off: its prefilled empty thought channel) then the answer through its stop."""

from __future__ import annotations

import json
import re

from ._upstream import sdk_module, trainer_module

BOS = "<bos>"
TURN_OPEN = "<|turn>"
TURN_CLOSE = "<turn|>"
THINK = "<|think|>"
CHANNEL_OPEN = "<|channel>"
CHANNEL_CLOSE = "<channel|>"
THOUGHT_OPEN = CHANNEL_OPEN + "thought\n"
EMPTY_THOUGHT = THOUGHT_OPEN + CHANNEL_CLOSE
TOOL_OPEN = "<|tool>"
TOOL_CLOSE = "<tool|>"
TOOL_CALL_OPEN = "<|tool_call>"
TOOL_CALL_CLOSE = "<tool_call|>"
TOOL_RESPONSE_OPEN = "<|tool_response>"
TOOL_RESPONSE_CLOSE = "<tool_response|>"
STRING_DELIMITER = '<|"|>'
EOS = "<eos>"
SYSTEM_ROLES = ("system", "developer")
REASONING_KEYS = ("reasoning", "reasoning_content")
TOOL_CALL_PATTERN = re.compile(re.escape(TOOL_CALL_OPEN) + r"call:(\w+)")


def format_argument(argument, escape_keys: bool = True) -> str:
    """The template's ``format_argument`` macro: Gemma-4's own literal syntax for tool arguments."""
    if argument is None:
        return "null"
    if isinstance(argument, str):
        return STRING_DELIMITER + argument + STRING_DELIMITER
    if isinstance(argument, bool):
        return "true" if argument else "false"
    if isinstance(argument, dict):
        items = (
            (STRING_DELIMITER + key + STRING_DELIMITER if escape_keys else key)
            + ":"
            + format_argument(value, escape_keys)
            for key, value in dict_sorted(argument)
        )
        return "{" + ",".join(items) + "}"
    if isinstance(argument, (list, tuple)):
        return "[" + ",".join(format_argument(item, escape_keys) for item in argument) + "]"
    return str(argument)


def dict_sorted(mapping: dict) -> list:
    """Jinja's ``dictsort``: by key, case-insensitively."""
    return sorted(mapping.items(), key=lambda item: item[0].lower() if isinstance(item[0], str) else item[0])


def strip_thinking(text: str) -> str:
    """The template's ``strip_thinking`` macro: drop every ``<|channel>...<channel|>`` span, then trim."""
    kept = [
        part.split(CHANNEL_OPEN)[0] if CHANNEL_OPEN in part else part for part in text.split(CHANNEL_CLOSE)
    ]
    return "".join(kept).strip()


def tool_response_body(name: str, response) -> str:
    """The template's ``format_tool_response_block`` without its opening ``<|tool_response>``."""
    if isinstance(response, dict):
        fields = ",".join(
            f"{key}:{format_argument(value, escape_keys=False)}" for key, value in dict_sorted(response)
        )
        return f"response:{name}{{{fields}}}{TOOL_RESPONSE_CLOSE}"
    return f"response:{name}{{value:{format_argument(response, escape_keys=False)}}}{TOOL_RESPONSE_CLOSE}"


class _LiteralParser:
    """Reads Gemma-4's argument literal (the template's ``format_argument``) back into Python values."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0

    def value(self):
        if self.text.startswith(STRING_DELIMITER, self.at):
            end = self.text.index(STRING_DELIMITER, self.at + len(STRING_DELIMITER))
            start, self.at = self.at + len(STRING_DELIMITER), end + len(STRING_DELIMITER)
            return self.text[start:end]
        if self.text.startswith("{", self.at):
            return self._mapping()
        if self.text.startswith("[", self.at):
            return self._sequence()
        match = re.compile(r"[^,}\]]+").match(self.text, self.at)
        if match is None:
            raise ValueError(f"no value at {self.at} in {self.text!r}")
        self.at = match.end()
        word = match.group()
        return {"null": None, "true": True, "false": False}.get(
            word, json.loads(word) if _is_number(word) else word
        )

    def _mapping(self) -> dict:
        self.at += 1
        out = {}
        while not self.text.startswith("}", self.at):
            colon = self.text.index(":", self.at)
            key = self.text[self.at : colon]
            if key.startswith(STRING_DELIMITER) and key.endswith(STRING_DELIMITER):
                key = key[len(STRING_DELIMITER) : -len(STRING_DELIMITER)]
            self.at = colon + 1
            out[key] = self.value()
            if self.text.startswith(",", self.at):
                self.at += 1
        self.at += 1
        return out

    def _sequence(self) -> list:
        self.at += 1
        out = []
        while not self.text.startswith("]", self.at):
            out.append(self.value())
            if self.text.startswith(",", self.at):
                self.at += 1
        self.at += 1
        return out


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


def parse_arguments(literal: str) -> dict:
    """A tool call's ``{key:value,...}`` literal as a dict; raises ValueError when it is not one."""
    parser = _LiteralParser(literal)
    value = parser.value()
    if not isinstance(value, dict) or parser.at != len(literal):
        raise ValueError(f"not a Gemma-4 argument mapping: {literal!r}")
    return value


def renderer_classes() -> tuple[type, type]:
    """The thinking and disable-thinking Gemma-4 renderer classes, built on the installed upstream trainer."""
    from . import renderers

    renderers.check_trainer_release(renderers.installed_trainer_release())
    base = trainer_module("renderers.base")
    sdk = sdk_module()
    torch = __import__("torch")
    RendererError = trainer_module("exceptions").RendererError
    TrainOnWhat = base.TrainOnWhat

    class Gemma4Renderer(base.Renderer):
        """Gemma-4 with thinking on: ``<|think|>`` in the system turn, the generation prompt left open."""

        thinking = True

        def __init__(self, tokenizer) -> None:
            super().__init__(tokenizer)
            self._ids = {text: self._single_id(text) for text in (BOS, EOS, TURN_CLOSE, TOOL_RESPONSE_OPEN)}

        def _single_id(self, text: str) -> int:
            ids = self._encode(text)
            if len(ids) != 1:
                raise RendererError(
                    f"{text!r} is not one token in this tokenizer ({ids}); not a Gemma-4 tokenizer"
                )
            return ids[0]

        def _encode(self, text: str) -> list[int]:
            return list(self.tokenizer.encode(text, add_special_tokens=False))

        def _chunk(self, text: str):
            return sdk.types.EncodedTextChunk(tokens=self._encode(text)) if text else None

        @property
        def _bos_tokens(self) -> list[int]:
            return [self._ids[BOS]]

        def get_stop_sequences(self) -> list[int]:
            # generation_config.json eos_token_id [1, 106, 50]: <eos>, <turn|>, and <|tool_response>, which a
            # tool call ends on (the caller appends the response after it).
            return [self._ids[TURN_CLOSE], self._ids[TOOL_RESPONSE_OPEN], self._ids[EOS]]

        # ── normalization ────────────────────────────────────────────────────────────────────
        def _normalized(self, messages: list) -> list:
            """Thinking needs a system turn to carry ``<|think|>``; tool messages get their printed name."""
            out = list(messages)
            if self.thinking and not (out and out[0]["role"] in SYSTEM_ROLES):
                out.insert(0, {"role": "system", "content": ""})
            owner = None
            for index, message in enumerate(out):
                if message["role"] == "assistant":
                    owner = message if message.get("tool_calls") else None
                    continue
                if message["role"] != "tool":
                    owner = None
                    continue
                if owner is None:
                    raise RendererError(
                        f"message {index} is a tool response with no assistant tool call before it; "
                        "Gemma-4's "
                        "template folds a response into the turn that called it and drops it otherwise"
                    )
                out[index] = {**message, "name": tool_name(message, owner)}
            return out

        # ── per-message rendering: the template's render of a conversation, used for every prompt ──
        def render_message(self, message, ctx):
            role = message["role"]
            if role == "tool":
                return self._render_tool(message, ctx)
            if role == "assistant":
                return self._render_assistant(message, ctx)
            opening = "\n" if closes_turn(ctx.prev_message) else ""
            if ctx.idx == 0 and role in SYSTEM_ROLES:
                header = TURN_OPEN + "system\n" + (THINK + "\n" if self.thinking else "")
                body = system_text(message["content"])
            else:
                header = TURN_OPEN + role + "\n"
                body = text_of(message["content"], RendererError).strip()
            return base.RenderedMessage(
                header=self._chunk(opening + header), output=[self._chunk(body + TURN_CLOSE + "\n")]
            )

        def _render_assistant(self, message, ctx):
            continues_turn = ctx.prev_message is not None and ctx.prev_message["role"] in (
                "assistant",
                "tool",
            )
            header = "" if continues_turn else TURN_OPEN + "model\n"
            reasoning = reasoning_of(message) if ctx.idx > ctx.last_user_index else ""
            calls = self._tool_calls(message)
            content = content_of(message, RendererError)
            followed_by_tools = ctx.next_message is not None and ctx.next_message["role"] == "tool"
            if calls and followed_by_tools and content:
                raise RendererError(
                    "an assistant tool-call message with text, followed by its tool responses: "
                    "Gemma-4's template "
                    "moves that text after the responses. Put the text in the next assistant message instead"
                )
            if calls:
                close = (content if not followed_by_tools else "") + TOOL_RESPONSE_OPEN
            elif ctx.next_message is not None and ctx.next_message["role"] == "assistant":
                close = content
            else:
                close = content + TURN_CLOSE
            text = (THOUGHT_OPEN + reasoning + "\n" + CHANNEL_CLOSE if reasoning else "") + calls + close
            return base.RenderedMessage(header=self._chunk(header), output=[self._chunk(text)])

        def _render_tool(self, message, ctx):
            # The first response follows the <|tool_response> the call ended on; later ones open their own.
            opening = TOOL_RESPONSE_OPEN if ctx.prev_message["role"] == "tool" else ""
            body = tool_response_body(message["name"], tool_text(message["content"], RendererError))
            follower = ctx.next_message
            close = (
                TURN_CLOSE if follower is not None and follower["role"] not in ("assistant", "tool") else ""
            )
            return base.RenderedMessage(header=None, output=[self._chunk(opening + body + close)])

        def _tool_calls(self, message) -> str:
            rendered = []
            for call in message.get("tool_calls") or []:
                function = call.function if hasattr(call, "function") else call["function"]
                name = function.name if hasattr(function, "name") else function["name"]
                arguments = function.arguments if hasattr(function, "arguments") else function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments) if arguments.strip() else None
                if arguments is not None and not isinstance(arguments, dict):
                    raise RendererError(
                        f"tool call {name!r}: arguments must be a JSON object, got {arguments!r}"
                    )
                fields = ",".join(
                    f"{key}:{format_argument(value, escape_keys=False)}"
                    for key, value in dict_sorted(arguments or {})
                )
                rendered.append(f"{TOOL_CALL_OPEN}call:{name}{{{fields}}}{TOOL_CALL_CLOSE}")
            return "".join(rendered)

        # ── the generation prompt ────────────────────────────────────────────────────────────
        def _generation_suffix_text(self, prev_message) -> str:
            if prev_message is not None and prev_message["role"] == "tool":
                return THOUGHT_OPEN if self.thinking else ""
            if (
                prev_message is not None
                and prev_message["role"] == "assistant"
                and prev_message.get("tool_calls")
            ):
                return ""
            opening = "\n" if closes_turn(prev_message) else ""
            return opening + TURN_OPEN + "model\n" + ("" if self.thinking else EMPTY_THOUGHT)

        def _get_generation_suffix(self, role, ctx) -> list[int]:
            if role != "assistant":
                raise RendererError(f"Gemma-4 generates only the assistant (model) role, not {role!r}")
            return self._encode(self._generation_suffix_text(ctx.prev_message))

        def build_generation_prompt(self, messages, role="assistant", prefill=None):
            return super().build_generation_prompt(self._normalized(messages), role=role, prefill=prefill)

        # ── supervised examples: the generation prompt + what the model emits after it ──────────
        def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
            messages = self._normalized(messages)
            produced = self._produced_indices(messages, train_on_what)
            if produced is None:
                return super().build_supervised_example(messages, train_on_what=train_on_what)
            if produced != [len(messages) - 1]:
                raise RendererError(
                    f"{train_on_what} spans {len(produced)} messages, each sampled after its own prompt; use "
                    "build_supervised_examples, which makes one example per message"
                )
            prompt = self.build_generation_prompt(messages[:-1]).to_ints()
            completion = self._encode(self._completion_text(messages[-1], messages[-2]))
            weights = [0.0] * len(prompt) + [1.0] * len(completion)
            return sdk.ModelInput.from_ints(prompt + completion), torch.tensor(weights)

        def _produced_indices(self, messages, train_on_what):
            """The messages sampling would produce, for modes that train exactly those; else None."""
            if not messages or messages[-1]["role"] != "assistant":
                return None
            if train_on_what == TrainOnWhat.LAST_ASSISTANT_MESSAGE:
                return [len(messages) - 1]
            if train_on_what == TrainOnWhat.LAST_ASSISTANT_TURN:
                start = self._last_assistant_turn_start_index(messages)
                return [
                    index for index in range(start, len(messages)) if messages[index]["role"] == "assistant"
                ]
            return None

        def _completion_text(self, message, prev_message) -> str:
            """What the model emits after ``build_generation_prompt``, through its stop token."""
            suffix = self._generation_suffix_text(prev_message)
            reasoning = reasoning_of(message)
            calls = self._tool_calls(message)
            content = content_of(message, RendererError)
            end = calls + content + (TOOL_RESPONSE_OPEN if calls else TURN_CLOSE)
            if suffix.endswith(EMPTY_THOUGHT):
                if reasoning:
                    raise RendererError(
                        f"{type(self).__name__} has thinking off: its generation prompt closes an empty "
                        "thought "
                        "channel, and this turn reasons. Use the thinking renderer or drop the reasoning"
                    )
                return end
            if suffix.endswith(THOUGHT_OPEN):
                if not reasoning:
                    raise RendererError(
                        "thinking on after a tool response: the generation prompt opens a thought channel "
                        "and this "
                        "turn has no reasoning to put in it. Use the disable-thinking renderer for such data"
                    )
                return reasoning + "\n" + CHANNEL_CLOSE + end
            return (THOUGHT_OPEN + reasoning + "\n" + CHANNEL_CLOSE if reasoning else "") + end

        # ── parsing a sampled response ───────────────────────────────────────────────────────
        def parse_response(self, response):
            stops = {
                self._ids[TURN_CLOSE]: base.ParseTermination.STOP_SEQUENCE,
                self._ids[TOOL_RESPONSE_OPEN]: base.ParseTermination.STOP_SEQUENCE,
                self._ids[EOS]: base.ParseTermination.EOS,
            }
            cut = next((index for index, token in enumerate(response) if token in stops), None)
            termination = base.ParseTermination.MALFORMED if cut is None else stops[response[cut]]
            text = self.tokenizer.decode(
                response if cut is None else response[:cut], skip_special_tokens=False
            )
            reasoning = None
            if text.startswith(THOUGHT_OPEN):
                body, closed, rest = text[len(THOUGHT_OPEN) :].partition(CHANNEL_CLOSE)
                if not closed:
                    return {"role": "assistant", "content": [{"type": "thinking", "thinking": body}]}, (
                        base.ParseTermination.MALFORMED
                    )
                reasoning, text = body.removesuffix("\n"), rest
            calls, text = self._parse_tool_calls(text)
            if calls is None:
                termination = base.ParseTermination.MALFORMED
            content = (
                text
                if reasoning is None
                else [{"type": "thinking", "thinking": reasoning}, {"type": "text", "text": text}]
            )
            message = {"role": "assistant", "content": content}
            if calls:
                message["tool_calls"] = calls
            return message, termination

        def _parse_tool_calls(self, text: str):
            """Tool calls out of the text, or (None, text) when one does not parse."""
            calls, kept, at = [], [], 0
            for match in TOOL_CALL_PATTERN.finditer(text):
                if match.start() < at:
                    continue
                end = text.find(TOOL_CALL_CLOSE, match.end())
                if end < 0:
                    return None, text
                try:
                    arguments = parse_arguments(text[match.end() : end])
                except ValueError:
                    return None, text
                kept.append(text[at : match.start()])
                calls.append(
                    base.ToolCall(
                        function=base.ToolCall.FunctionBody(
                            name=match.group(1), arguments=json.dumps(arguments)
                        )
                    )
                )
                at = end + len(TOOL_CALL_CLOSE)
            kept.append(text[at:])
            return calls, "".join(kept)

        # ── tools ────────────────────────────────────────────────────────────────────────────
        def create_conversation_prefix_with_tools(self, tools, system_prompt: str = ""):
            """A system message carrying the tool declarations, formatted by the model's own chat template."""
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": ""}],
                tools=[{"type": "function", "function": dict(tool)} for tool in tools],
                tokenize=False,
            )
            start = rendered.index(TURN_OPEN + "system\n") + len(TURN_OPEN + "system\n")
            declarations = rendered[start : rendered.rindex(TURN_CLOSE)]
            if not declarations.startswith(TOOL_OPEN):
                raise RendererError(f"the tokenizer's chat template is not Gemma-4's: {rendered[:200]!r}")
            return [{"role": "system", "content": system_prompt.strip() + declarations}]

        def to_openai_message(self, message) -> dict:
            result = super().to_openai_message({**message, "content": content_text_parts(message["content"])})
            reasoning = reasoning_of(message)
            if reasoning:
                result["reasoning_content"] = reasoning
            return result

    class Gemma4DisableThinkingRenderer(Gemma4Renderer):
        """Gemma-4 with thinking off (the template default): the prompt prefills an empty thought channel."""

        thinking = False
        disables_thinking = True

    return Gemma4Renderer, Gemma4DisableThinkingRenderer


def closes_turn(message) -> bool:
    """Whether ``message`` ended on ``<turn|>`` and left the template's ``\\n`` after it to the next one."""
    if message is None or message["role"] not in ("assistant", "tool"):
        return False
    return not (message["role"] == "assistant" and message.get("tool_calls"))


def tool_name(message: dict, owner: dict) -> str:
    """The name the template prints for a response: its call's by id, else its ``name``, else unknown."""
    name = message.get("name") or "unknown"
    for call in owner.get("tool_calls") or []:
        call_id = call.id if hasattr(call, "id") else call.get("id")
        if call_id is not None and call_id == message.get("tool_call_id"):
            function = call.function if hasattr(call, "function") else call["function"]
            name = function.name if hasattr(function, "name") else function["name"]
    return name


def reasoning_of(message: dict) -> str:
    """The message's reasoning: the template's ``reasoning``/``reasoning_content`` keys or thinking parts."""
    for key in REASONING_KEYS:
        if message.get(key):
            return message[key]
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part["thinking"] for part in content if part.get("type") == "thinking")
    return ""


def content_text_parts(content):
    """Content without its thinking parts (reasoning is carried apart)."""
    if isinstance(content, list):
        return [part for part in content if part.get("type") != "thinking"]
    return content


def text_of(content, error: type) -> str:
    """User text: a string, or the concatenation of its text parts."""
    if isinstance(content, str):
        return content
    parts = content_text_parts(content) or []
    if any(part.get("type") != "text" for part in parts):
        raise error("Gemma-4 renderers are text-only; got a non-text content part")
    return "".join(part["text"].strip() for part in parts)


def content_of(message: dict, error: type) -> str:
    """Assistant text as the template writes it: thought channels stripped, trimmed, per text part."""
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return strip_thinking(content)
    parts = content_text_parts(content)
    if any(part.get("type") != "text" for part in parts):
        raise error("Gemma-4 renderers are text-only; got a non-text content part")
    return "".join(strip_thinking(part["text"]) for part in parts)


def system_text(content) -> str:
    """The first system message as the template writes it: trimmed, or each text part trimmed plus a space."""
    if isinstance(content, str):
        return content.strip()
    return "".join(part["text"].strip() + " " for part in content if part.get("type") == "text")


def tool_text(content, error: type) -> str:
    """A tool response's text: a string, or its text parts concatenated untrimmed."""
    if isinstance(content, str):
        return content
    if any(part.get("type") != "text" for part in content):
        raise error("Gemma-4 renderers are text-only; got a non-text tool response part")
    return "".join(part.get("text") or "" for part in content)
