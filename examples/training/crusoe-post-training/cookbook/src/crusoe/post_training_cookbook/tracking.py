"""Backend-agnostic experiment logger for the crusoe.post_training driver.

One call site, any combination of backends::

    logger = Tracking(project_name, experiment_name, default_backend=[...], config=cfg)
    logger.log({"train/score_mean": 0.42}, step=7)
    logger.finish()

Deliberately standalone. The one thing that MUST stay stable bit-for-bit
is the MLflow key sanitizer: metric names (``val-aux/<split>/solved/mean@N``) are shared
across runs so they overlay on one dashboard, and they contain ``@``, which MLflow
rejects. If the two implementations sanitized differently the runs would silently stop
lining up — the exact failure this file exists to avoid.
See ``_MlflowAdapter._sanitize_key`` and the test in ``sanity_check()``.

Backends: wandb, mlflow, tensorboard, console, file (jsonl).
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

SUPPORTED_BACKENDS = ("wandb", "mlflow", "tensorboard", "console", "file")

MLFLOW_MAX_ATTEMPTS = 3
MLFLOW_SLEEP_SECONDS = 5
# A LOCAL sqlite file, so an unset MLFLOW_TRACKING_URI silently logs nowhere useful — kept as
# the default, with a loud warning.
MLFLOW_DEFAULT_URI = "sqlite:////tmp/mlruns.db"


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────
def _flatten(d: Any, prefix: str = "", sep: str = "/") -> dict:
    """Nested config -> flat {a/b/c: value}, so it can go in as MLflow/TB params."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{sep}{k}" if prefix else str(k), sep))
    elif isinstance(d, (list, tuple)):
        # MLflow params must be scalars; a short list is more useful stringified than
        # exploded into a/0, a/1, ... (either is lossless).
        out[prefix] = json.dumps(d) if len(json.dumps(d)) <= 250 else f"<list len={len(d)}>"
    else:
        out[prefix] = d
    return out


def resolve_backends(cfg: dict, cli: str | None = None, no_wandb: bool = False) -> list[str]:
    """Pick backends: --logger CLI > logging.backend in YAML > wandb-if-configured.

    ``no_wandb`` drops wandb from whatever was resolved, preserving the old --no-wandb flag.
    """
    lg = cfg.get("logging", {}) or {}
    if cli:
        backends = [b.strip() for b in cli.split(",") if b.strip()]
    elif lg.get("backend"):
        b = lg["backend"]
        backends = [x.strip() for x in b.split(",")] if isinstance(b, str) else list(b)
    else:
        backends = ["console", "wandb"] if lg.get("wandb_project") else ["console"]
    if no_wandb:
        backends = [b for b in backends if b != "wandb"]
    unknown = [b for b in backends if b not in SUPPORTED_BACKENDS]
    if unknown:
        raise ValueError(f"unsupported logger backend(s) {unknown}; "
                         f"supported: {list(SUPPORTED_BACKENDS)}")
    return backends or ["console"]


# ──────────────────────────────────────────────────────────────────────────────
# per-backend adapters — each exposes .log(data, step) and .finish()
# ──────────────────────────────────────────────────────────────────────────────
class _ConsoleAdapter:
    def log(self, data: dict, step: int) -> None:
        keys = sorted(data)
        print(f"[log step {step}] " + " ".join(
            f"{k}={data[k]:.4g}" if isinstance(data[k], (int, float)) else f"{k}={data[k]}"
            for k in keys))

    def finish(self) -> None:
        pass


class _FileAdapter:
    """One JSON object per step. Backend-agnostic, greppable, and diffable across arms —
    the same idea as the drivers' profile_*.jsonl."""

    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "a")
        self.path = path

    def log(self, data: dict, step: int) -> None:
        self._f.write(json.dumps({"step": step, **data}, default=str) + "\n")
        self._f.flush()

    def finish(self) -> None:
        self._f.close()


class _TensorboardAdapter:
    def __init__(self, log_dir: str) -> None:
        from tensorboardX import SummaryWriter  # no torch in the driver env
        os.makedirs(log_dir, exist_ok=True)
        self._w = SummaryWriter(log_dir)
        print(f"[tracking] tensorboard → {log_dir}")

    def log(self, data: dict, step: int) -> None:
        for k, v in data.items():
            if isinstance(v, (int, float)):
                self._w.add_scalar(k, v, step)

    def finish(self) -> None:
        self._w.close()


class _WandbAdapter:
    def __init__(self, project: str, name: str, group: str | None, config: dict | None) -> None:
        import wandb
        self._wandb = wandb
        wandb.init(project=project, name=name, group=group,
                   entity=os.environ.get("WANDB_ENTITY"), config=config)

    def log(self, data: dict, step: int) -> None:
        self._wandb.log(data, step=step)

    def finish(self) -> None:
        self._wandb.finish()


class _MlflowAdapter:
    """MLflow, with a fixed key sanitization.

    MLflow permits only slashes, alphanumerics, underscores, periods, dashes, colons and
    spaces in metric keys. Our ``pass@k`` names contain ``@``, so keys get rewritten:
    ``val-aux/humaneval/solved/mean@2`` -> ``val-aux/humaneval/solved/mean_at_2``.
    The mapping is fixed so every run lands on the SAME rewritten key.
    """

    _INVALID = re.compile(r"[^/\w.\- :]")
    _SLASHES = re.compile(r"/+")

    def __init__(self, project: str, name: str, config: dict | None) -> None:
        import logging

        import mlflow
        self._mlflow = mlflow
        self._log = logging.getLogger(__name__)
        self._cache: dict[str, str | None] = {}
        # botocore chatters "Found credentials from IAM Role" on every request when the
        # artifact store is S3-backed, so it is silenced.
        logging.getLogger("botocore.credentials").setLevel(logging.WARNING)

        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not uri:
            uri = MLFLOW_DEFAULT_URI
            print(f"[tracking] WARNING: MLFLOW_TRACKING_URI unset — falling back to "
                  f"{uri} (a LOCAL sqlite file; nothing reaches a tracking server)")
        mlflow.set_tracking_uri(uri)
        print(f"[tracking] mlflow tracking uri: {uri}")

        last: Exception | None = None
        for attempt in range(1, MLFLOW_MAX_ATTEMPTS + 1):
            try:
                # Databricks / Azure ML inject the run for you.
                run_id = os.environ.get("MLFLOW_RUN_ID")
                if run_id:
                    mlflow.start_run(run_id=run_id)
                else:
                    exp = mlflow.set_experiment(project)
                    mlflow.start_run(experiment_id=exp.experiment_id, run_name=name)
                if config:
                    mlflow.log_params(_flatten(config))
                return
            except Exception as e:                                   # pragma: no cover
                last = e
                self._log.warning("MLflow init attempt %d/%d failed: %s",
                                  attempt, MLFLOW_MAX_ATTEMPTS, e)
                if attempt < MLFLOW_MAX_ATTEMPTS:
                    time.sleep(MLFLOW_SLEEP_SECONDS)
        raise RuntimeError(f"MLflow init failed after {MLFLOW_MAX_ATTEMPTS} attempts: {last}")

    def _sanitize_key(self, key: str) -> str:
        if key in self._cache:
            return self._cache[key] or key
        s = key.replace("@", "_at_")          # @ first, for backward compatibility
        s = self._SLASHES.sub("/", s)         # MLflow treats keys as file paths
        s = self._INVALID.sub("_", s)
        if s == key:
            self._cache[key] = None
        else:
            self._log.warning("[MLflow] Metric key '%s' sanitized to '%s'.", key, s)
            self._cache[key] = s
        return s

    def log(self, data: dict, step: int) -> None:
        metrics = {self._sanitize_key(k): v for k, v in data.items()
                   if isinstance(v, (int, float))}
        # Retried WITHOUT sleep on purpose: this runs every training step, so a flaky
        # tracking server must degrade to dropped metrics, never to a stalled run.
        for attempt in range(MLFLOW_MAX_ATTEMPTS):
            try:
                self._mlflow.log_metrics(metrics=metrics, step=step)
                return
            except Exception as e:                                   # pragma: no cover
                if attempt == MLFLOW_MAX_ATTEMPTS - 1:
                    self._log.warning("mlflow.log_metrics failed (final attempt): %s", e)

    def finish(self) -> None:
        try:
            self._mlflow.end_run()
        except Exception as e:                                       # pragma: no cover
            self._log.warning("mlflow.end_run failed: %s", e)


# ──────────────────────────────────────────────────────────────────────────────
# the facade
# ──────────────────────────────────────────────────────────────────────────────
class Tracking:
    """Fan one .log() out to every configured backend."""

    supported_backend = SUPPORTED_BACKENDS

    def __init__(self, project_name: str, experiment_name: str,
                 default_backend: str | list[str] = "console", config: dict | None = None,
                 group: str | None = None, output_dir: str | None = None) -> None:
        backends = [default_backend] if isinstance(default_backend, str) else list(default_backend)
        for b in backends:
            assert b in SUPPORTED_BACKENDS, f"{b} is not supported"
        self.logger: dict[str, Any] = {}
        self._finished = False
        out = output_dir or "/tmp"

        for b in backends:
            try:
                if b == "wandb":
                    self.logger[b] = _WandbAdapter(project_name, experiment_name, group, config)
                elif b == "mlflow":
                    self.logger[b] = _MlflowAdapter(project_name, experiment_name, config)
                elif b == "tensorboard":
                    self.logger[b] = _TensorboardAdapter(os.path.join(out, "tensorboard"))
                elif b == "file":
                    self.logger[b] = _FileAdapter(os.path.join(out, "metrics.jsonl"))
                elif b == "console":
                    self.logger[b] = _ConsoleAdapter()
            except Exception as e:
                # A tracking backend must never take the run down with it.
                print(f"[tracking] backend '{b}' init FAILED (continuing without it): "
                      f"{type(e).__name__}: {e}")
        print(f"[tracking] active backends: {sorted(self.logger) or ['<none>']}")

    def log(self, data: dict, step: int, backend: str | list[str] | None = None) -> None:
        for name, adapter in self.logger.items():
            if backend is None or name in backend:
                try:
                    adapter.log(data=data, step=step)
                except Exception as e:
                    print(f"[tracking] {name}.log failed at step {step}: {type(e).__name__}: {e}")

    def finish(self, exit_code: int = 0) -> None:
        if self._finished:
            return
        self._finished = True
        for name, adapter in self.logger.items():
            try:
                adapter.finish()
            except Exception as e:
                print(f"[tracking] {name}.finish failed: {type(e).__name__}: {e}")

    def __del__(self):                                               # pragma: no cover
        try:
            self.finish()
        except Exception:
            pass


def sanity_check() -> None:
    """Assert the MLflow key rewriting is the fixed mapping, WITHOUT importing mlflow.

    Run:  python -m crusoe.post_training_cookbook.tracking
    If this drifts, the runs stop overlaying on the MLflow dashboard.
    """
    san = _MlflowAdapter.__dict__["_sanitize_key"]

    class _Stub:
        _INVALID = _MlflowAdapter._INVALID
        _SLASHES = _MlflowAdapter._SLASHES

        def __init__(self):
            import logging
            self._cache, self._log = {}, logging.getLogger("stub")

    stub = _Stub()
    cases = {
        "val-aux/humaneval/solved/mean@2": "val-aux/humaneval/solved/mean_at_2",
        "val-aux/code_val_hard/solved/best@2": "val-aux/code_val_hard/solved/best_at_2",
        "val-core/code_val_mid/reward/mean@2": "val-core/code_val_mid/reward/mean_at_2",
        "train/score_mean": "train/score_mean",          # unchanged
        "timing_s/step": "timing_s/step",                 # unchanged
        "ws/save_wait": "ws/save_wait",                   # unchanged
        "reward/frac_truncated": "reward/frac_truncated",  # unchanged
        "a//b": "a/b",                                    # consecutive slashes collapse
        "pg_loss(clipped)": "pg_loss_clipped_",           # other invalid -> _
    }
    bad = {k: (san(stub, k), v) for k, v in cases.items() if san(stub, k) != v}
    assert not bad, f"sanitizer drift: {bad}"
    print(f"[tracking] sanitizer sanity check OK ({len(cases)} cases)")
    print(f"[tracking] supported backends: {list(SUPPORTED_BACKENDS)}")


if __name__ == "__main__":
    sanity_check()
