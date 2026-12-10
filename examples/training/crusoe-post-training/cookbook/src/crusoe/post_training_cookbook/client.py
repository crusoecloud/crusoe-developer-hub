"""Config-driven client for the Crusoe Managed Post-Training service: the cookbook's entry point.

    from crusoe.post_training_cookbook.client import ServiceClient
    sc = ServiceClient(config=cfg)                  # dict or recipe yaml path
    tc = sc.create_training_client()                # base model, rank, LoRA targets: the recipe

It wraps `crusoe.post_training.ServiceClient` and adds what the driver needs on top of the SDK's own
objects: render_prompt / sample_batch / build_datums / train_step / sync_and_get_sampler.
Everything else is the SDK's, untouched. Prompts are plain `types.ModelInput` token ids.
"""
from __future__ import annotations

import os
import warnings
from typing import Any

from crusoe.post_training.service_client import DEFAULT_BASE_URL

from .config import adopt_legacy_service_section, refuse_server_side, service_section

BACKEND = "crusoe"  # service.backend: the only value, so a recipe naming another is refused


def _base_model(sdk: dict) -> str:
    """service.base_model, as the service's model list names it; paths.model_name is only the run name."""
    base = sdk.get("base_model")
    if not base:
        raise ValueError("service.base_model is required (e.g. Qwen/Qwen3.6-35B-A3B): it "
                         "must match a base_model in the service's model list")
    return str(base)


def _recipe_rank(cfg: dict) -> int | None:
    """service.rank, else lora.rank: the service caps rank per model, so the two can differ."""
    rank = service_section(cfg).get("rank") or (cfg.get("lora", {}) or {}).get("rank")
    return int(rank) if rank else None


def _recipe_surfaces(sdk: dict) -> dict[str, bool]:
    """The LoRA switches the recipe trains: attention by default, each surface opt-in."""
    # Attention by DEFAULT, each surface opt-in from the recipe's service section
    # (`service.train_attn` / `train_mlp` / `train_unembed`). The SDK defaults all three to True,
    # and a sampler only serves what its spec's `lora_targets` wraps, so inheriting that default
    # would fail at adapter load rather than at launch. `train_attn` covers full AND linear
    # attention. Turning MLP on for a MoE base needs `gate_up_proj` and `down_proj` in the
    # model's served `lora_targets` too; the unembedding needs `lm_head`.
    return {"train_attn": bool(sdk.get("train_attn", True)),
            "train_mlp": bool(sdk.get("train_mlp", False)),
            "train_unembed": bool(sdk.get("train_unembed", False))}


def _required_rank(cfg: dict) -> int:
    """The recipe's rank: the session trains at it and its sampler is served at it."""
    rank = _recipe_rank(cfg)
    if rank is None:
        raise ValueError("LoRA rank is required: set lora.rank (or service.rank) in the recipe; the "
                         "session trains at it and its sampler is served at it")
    return rank


def _declared_lora(cfg: dict, rank: int):
    """The adapter the recipe trains, declared up front so the session builds it while it provisions."""
    from crusoe.post_training import LoraTraining
    return LoraTraining(rank=rank, **_recipe_surfaces(service_section(cfg)))


def _checkpoint_lora(cfg: dict, checkpoint: str):
    """The adapter `checkpoint` records, so a resume builds exactly it whatever the recipe says; the
    recipe's when the checkpoint records no shape."""
    import crusoe.post_training
    from crusoe.post_training import LoraTraining
    # No session: only its REST pool to close.
    lookup = crusoe.post_training.ServiceClient(**service_kwargs(cfg))
    try:
        info = lookup.create_rest_client().get_weights_info_by_checkpoint_path(checkpoint).result()
    except crusoe.post_training.NotFoundError:
        return _declared_lora(cfg, _required_rank(cfg))
    finally:
        lookup.close()
    # A switch the checkpoint does not record was on: the SDK's default when it was trained.
    recorded = {switch: getattr(info, switch) for switch in ("train_attn", "train_mlp", "train_unembed")}
    return LoraTraining(rank=info.lora_rank, **{s: True if v is None else v for s, v in recorded.items()})


def service_kwargs(cfg: dict) -> dict[str, Any]:
    """base_url and api_key for the SDK's ServiceClient, from the service block and the environment."""
    sdk = service_section(cfg)
    backend = str(sdk.get("backend", BACKEND)).lower()
    if backend != BACKEND:
        raise ValueError(f"service.backend={backend!r}: the only backend is {BACKEND!r}")
    # Resolved here, not left to the SDK, so the run log names the endpoint it trained against.
    base_url = sdk.get("base_url") or os.environ.get("CRUSOE_BASE_URL") or DEFAULT_BASE_URL
    key_env = sdk.get("api_key_env")
    if not key_env:
        key = os.environ.get("CRUSOE_API_KEY")
        if not key:
            raise ValueError("no API key: export CRUSOE_API_KEY=<your key>")
        return {"base_url": base_url, "api_key": key}
    key = os.environ.get(key_env)
    if not key:
        raise RuntimeError(f"service.api_key_env={key_env!r} is set but that environment variable is empty")
    return {"base_url": base_url, "api_key": key}


class _SamplingClient:
    """The SDK's SamplingClient plus prompt rendering and batch sampling."""

    def __init__(self, inner, cfg: dict, tokenizer=None):
        self._inner = inner
        self.cfg = cfg
        self._tok = tokenizer
        self._renderer = None

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def get_tokenizer(self):
        if self._tok is None:
            self._tok = self._inner.get_tokenizer()
        return self._tok

    def _render(self):
        from .data import Renderer
        if self._renderer is None:
            self._renderer = Renderer(self.get_tokenizer(), self.cfg)
        return self._renderer

    def stop_sequences(self) -> list[str]:
        return self._render().stop_sequences()

    def render_prompt(self, messages: list):
        """Chat messages -> a sample()-able prompt; the service tokenizes nothing."""
        from . import types
        ids = self._render().prompt_ids(messages)
        return types.ModelInput.from_ints(ids) if ids else None

    def sample_batch(self, prompts: list, num_samples: int, sampling_params) -> list:
        return [self._inner.sample(prompt=p, num_samples=num_samples,
                                   sampling_params=sampling_params) for p in prompts]


class _TrainingClient:
    """The SDK's TrainingClient plus the recipe's optimizer, datums and sampler refresh."""

    def __init__(self, inner, cfg: dict):
        self._inner = inner
        self.cfg = cfg
        self._tok = None

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def get_tokenizer(self):
        if self._tok is None:
            self._tok = self._inner.get_tokenizer()
        return self._tok

    def build_datums(self, prompts: list, sample_results: list, advantages: list):
        from .grpo import build_datums
        return build_datums(prompts, sample_results, advantages, self.get_tokenizer())

    def train_step(self, datums: list, lr: float, loss_fn: str = "importance_sampling",
                   loss_fn_config: dict | None = None) -> dict:
        """One forward_backward + optim_step with the recipe's AdamParams; returns their merged metrics."""
        from . import types
        from .grpo import CLIPPED_SURROGATE_LOSS_FNS, importance_ratio_stats
        o = self.cfg.get("optimizer", {}) or {}
        # Only loss_fn_config reaches the head: the training forward runs at temperature 1.0 by
        # contract, so rollout.temperature must stay 1.0 or the importance ratio is biased.
        cfg = dict(loss_fn_config or {})
        fb = self._inner.forward_backward(datums, loss_fn, loss_fn_config=cfg or None)
        opt = self._inner.optim_step(types.AdamParams(
            learning_rate=float(lr), beta1=float(o.get("beta1", 0.9)),
            beta2=float(o.get("beta2", 0.999)), eps=float(o.get("eps", 1e-8)),
            weight_decay=float(o.get("weight_decay", 0.0)),
            grad_clip_norm=float(o.get("clip_grad", 1.0))))
        fb_out = fb.result()
        metrics = dict(getattr(opt.result(), "metrics", {}) or {})
        metrics.update(getattr(fb_out, "metrics", {}) or {})
        if loss_fn in CLIPPED_SURROGATE_LOSS_FNS:
            metrics.update(importance_ratio_stats(datums, getattr(fb_out, "loss_fn_outputs", None), cfg))
        return metrics

    def sync_and_get_sampler(self, name) -> _SamplingClient:
        """Export the adapter and open its sampler in one call. Unnamed, so nothing is published per step."""
        del name  # kept in the signature for callers
        return _SamplingClient(self._inner.save_weights_and_get_sampling_client(), self.cfg, self._tok)

    def create_sampling_client(self, model_path: str, **kw) -> _SamplingClient:
        return _SamplingClient(self._inner.create_sampling_client(model_path, **kw), self.cfg, self._tok)


class ServiceClient:
    """crusoe.post_training.ServiceClient, addressed by a recipe instead of kwargs."""

    def __init__(self, config: str | dict | None = None, checkpoint: str | None = None):
        """`checkpoint` (a mill:// path) declares its adapter instead of the recipe's, to resume it."""
        if config is None:
            raise ValueError("ServiceClient needs config=<dict or yaml path> carrying a service block")
        if isinstance(config, str):
            from .config import load_config
            config = load_config(config)
        adopt_legacy_service_section(config)
        refuse_server_side(config)
        self.cfg = config
        from crusoe.post_training import (
            LoraSampling,
            SamplingBaseModelConfig,
            ServiceConfig,
            TrainingBaseModelConfig,
        )
        from crusoe.post_training import ServiceClient as _SDKServiceClient
        base = _base_model(service_section(config))
        lora = (_checkpoint_lora(config, checkpoint) if checkpoint
                else _declared_lora(config, _required_rank(config)))
        self._sc = _SDKServiceClient(
            service_config=ServiceConfig(
                training_client_base_models=[TrainingBaseModelConfig(base_model=base, config=lora)],
                sampling_client_base_models=[
                    SamplingBaseModelConfig(base_model=base, config=LoraSampling(max_rank=lora.rank))]),
            **service_kwargs(config))

    def close(self) -> None:
        """Release the session now: its reserved nodes free at close, not at lease expiry."""
        self._sc.close()

    def create_training_client(self, checkpoint: str | None = None) -> _TrainingClient:
        """The recipe's training client, fresh or with `checkpoint`'s weights (never its optimizer state)."""
        inner = self._sc.create_training_client(checkpoint=checkpoint)
        return _TrainingClient(inner, self.cfg)

    def create_lora_training_client(self, base_model: str | None = None,
                                    rank: int | None = None, **kw) -> _TrainingClient:
        """Deprecated: create_training_client(); the recipe declares the base model and adapter."""
        warnings.warn("create_lora_training_client is deprecated: call create_training_client(); "
                      "the recipe declares the base model and adapter", DeprecationWarning, stacklevel=2)
        sdk = service_section(self.cfg)
        rank = rank or _required_rank(self.cfg)
        # The same targets the session declared (`_declared_lora`), so they repeat, never change, it.
        for switch, trained in _recipe_surfaces(sdk).items():
            kw.setdefault(switch, trained)
        inner = self._sc.create_lora_training_client(
            base_model=base_model or _base_model(sdk), rank=int(rank), **kw)
        return _TrainingClient(inner, self.cfg)

    def create_sampling_client(self, model_path: str | None = None,
                               base_model: str | None = None, **kw) -> _SamplingClient:
        if base_model is None and model_path is None:   # a checkpoint path names its own base
            base_model = _base_model(service_section(self.cfg))
        inner = self._sc.create_sampling_client(model_path=model_path, base_model=base_model, **kw)
        return _SamplingClient(inner, self.cfg)

    def get_server_capabilities(self):
        return self._sc.get_server_capabilities()
