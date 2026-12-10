"""Crusoe renderers that render exactly what the model's chat template renders.

Lightning's keep the whitespace and ``reasoning_content`` upstream's ``nemotron3_ultra`` drops; Gemma-4 has no
upstream renderer at all (``gemma4_renderer``).
"""

import dataclasses

from ._upstream import TRAINER_RELEASE, installed_trainer_release, trainer_module

PREFIX = "crusoe/"
LIGHTNING = PREFIX + "nemotron3_5_lightning"
LIGHTNING_DISABLE_THINKING = PREFIX + "nemotron3_5_lightning_disable_thinking"
GEMMA4 = PREFIX + "gemma4"
GEMMA4_DISABLE_THINKING = PREFIX + "gemma4_disable_thinking"
REASONING_KEY = "reasoning_content"


class UnsupportedTrainerRelease(RuntimeError):
    """The installed upstream trainer is not the release these renderers were checked against."""


def is_ours(renderer_name: str | None) -> bool:
    return bool(renderer_name) and renderer_name.startswith(PREFIX)


def check_trainer_release(installed: str) -> None:
    """Refuse a trainer release these renderers were not checked against: they would render silently wrong."""
    if installed != TRAINER_RELEASE:
        raise UnsupportedTrainerRelease(
            f"crusoe/ renderers need the upstream trainer at {TRAINER_RELEASE}, found {installed}: "
            "uv pip install -r requirements-games.txt"
        )


def register() -> None:
    """Register the crusoe/ renderers in the upstream trainer's registry (imported only here)."""
    from . import gemma4_renderer

    register_renderer = trainer_module("renderers").register_renderer
    for names, classes in (
        ((LIGHTNING, LIGHTNING_DISABLE_THINKING), renderer_classes()),
        ((GEMMA4, GEMMA4_DISABLE_THINKING), gemma4_renderer.renderer_classes()),
    ):
        for name, renderer_class in zip(names, classes, strict=True):
            register_renderer(name, factory(renderer_class))


def factory(renderer_class: type):
    """The upstream registry's ``(tokenizer, image_processor)`` factory for a text-only renderer class."""
    return lambda tokenizer, image_processor=None: renderer_class(tokenizer)


def renderer_classes() -> tuple[type, type]:
    """The thinking and disable-thinking renderer classes, built on the installed upstream trainer."""
    # Checked here, not only in register(): the classes below subclass the release's internals.
    check_trainer_release(installed_trainer_release())
    nemotron3 = trainer_module("renderers.nemotron3")
    Qwen3_5Renderer = trainer_module("renderers.qwen3_5").Qwen3_5Renderer

    class TemplateFaithful:
        def _normalize_messages(self, messages):
            return super()._normalize_messages([with_reasoning_as_thinking(m) for m in messages])

        def render_message(self, message, ctx):
            # Nemotron3Renderer's history rule, then past Qwen3_5Renderer, which trims every role.
            if message["role"] == "assistant" and ctx.idx >= ctx.last_user_index and not ctx.is_last:
                ctx = dataclasses.replace(ctx, is_last=True)
            if message["role"] == "assistant" and isinstance(message["content"], str):
                trimmed = template_trimmed(message, ctx, self.strip_thinking_from_history)
                message = {**message, "content": trimmed}
            return super(Qwen3_5Renderer, self).render_message(message, ctx)

    class LightningRenderer(TemplateFaithful, nemotron3.Nemotron3UltraRenderer):
        pass

    class LightningDisableThinkingRenderer(TemplateFaithful, nemotron3.Nemotron3UltraDisableThinkingRenderer):
        pass

    return LightningRenderer, LightningDisableThinkingRenderer


def template_trimmed(message: dict, ctx, truncates_history: bool) -> str:
    """Assistant text as the template trims it: "<think></think>" + text is trimmed, so only the tail goes,
    and a tool-call turn in truncated history is not trimmed at all."""
    historical = truncates_history and ctx.idx < ctx.last_user_index
    if historical and message.get("tool_calls"):
        return message["content"]
    return message["content"].rstrip()


def with_reasoning_as_thinking(message: dict) -> dict:
    """Move ``reasoning_content`` into a leading thinking part, as the template does; drop blank reasoning."""
    reasoning = message.get(REASONING_KEY)
    rest = {key: value for key, value in message.items() if key != REASONING_KEY}
    if not isinstance(reasoning, str) or not reasoning.strip():
        return rest
    content = rest.get("content") or ""
    # The template trims "<think>...</think>" + content as one string: only the content's tail is trimmed.
    text_parts = [{"type": "text", "text": content.rstrip()}] if isinstance(content, str) else list(content)
    return {**rest, "content": [{"type": "thinking", "thinking": reasoning}, *text_parts]}
