"""Save points: a training state and a named sampler, both `step-NNNNNN` for the updates they hold.
A log beside the run's output records where the data stood at each one, so a resume continues there."""
from __future__ import annotations

import itertools
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import crusoe.post_training
from crusoe.post_training import OptimizerRestoreNotSupportedError, RequestFailedError

SAVE_POINT_LOG_FILENAME = "checkpoints.jsonl"

_SAVE_POINT_NAME = re.compile(r"step-(\d+)")
_TRAINING_STATE_KIND = "weights"
_SAMPLER_KIND = "sampler_weights"


class ResumeRefusedError(ValueError):
    """A resume the driver refuses before opening a session."""


def save_point_name(updates: int) -> str:
    """The name both halves of the save point holding `updates` optimizer updates share."""
    return f"step-{updates:06d}"


def updates_saved_in(checkpoint_path: str) -> int | None:
    """The updates a save point's path holds (`.../weights/step-000050` is 50); None for any other name."""
    match = _SAVE_POINT_NAME.fullmatch(checkpoint_path.rsplit("/", 1)[-1])
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class RunSchedule:
    """When a run of `total_updates` evaluates and saves, counted in updates; an interval of 0 is off."""

    total_updates: int
    eval_interval: int
    save_interval: int

    def evaluates_after(self, updates: int) -> bool:
        """Upstream's rule: before training batch `updates`, when it is a multiple of eval_interval
        or the last batch (total_updates - 1). The base policy is scored at 0; the final policy is not."""
        if self.eval_interval <= 0 or not 0 <= updates < self.total_updates:
            return False
        return updates % self.eval_interval == 0 or updates == self.total_updates - 1

    def saves_after(self, updates: int) -> bool:
        """Every save_interval updates before the last; the last update's save point is the final one."""
        return (self.save_interval > 0 and 0 < updates < self.total_updates
                and updates % self.save_interval == 0)


@dataclass(frozen=True)
class SavePoint:
    """The policy after `updates` optimizer updates, trained on the first `data_position` prompt batches."""

    updates: int
    data_position: int

    @property
    def name(self) -> str:
        return save_point_name(self.updates)


@dataclass(frozen=True)
class SavedCheckpoint:
    """The paths one save point wrote; None for a half it did not save."""

    state_path: str | None
    sampler_path: str | None


class CountedBatches:
    """Prompt batches from `start` on, counting every batch handed out, refill rounds included."""

    def __init__(self, batches: Iterator[list[dict]], start: int) -> None:
        self._batches = itertools.islice(batches, start, None)
        self.drawn = start

    def __iter__(self) -> CountedBatches:
        return self

    def __next__(self) -> list[dict]:
        batch = next(self._batches)
        self.drawn += 1
        return batch


class SavePointLog:
    """One JSON line per saved training state, in the run's output directory."""

    def __init__(self, output_dir: str) -> None:
        self._path = Path(output_dir) / SAVE_POINT_LOG_FILENAME

    def record(self, point: SavePoint, state_path: str) -> None:
        """Append where the data stood when `state_path` was saved, durably, in one write."""
        line = json.dumps({**asdict(point), "state_path": state_path}) + "\n"
        if not self._ends_with_newline():
            line = "\n" + line              # never merge into a line a crash cut short
        with self._path.open("a") as save_log:
            save_log.write(line)
            save_log.flush()
            os.fsync(save_log.fileno())

    def find(self, state_path: str) -> SavePoint | None:
        """The newest save point recorded for `state_path`; None when this log never recorded it."""
        if not self._path.is_file():
            return None
        matches = [row for row in self._rows() if row.get("state_path") == state_path]
        if not matches:
            return None
        return SavePoint(int(matches[-1]["updates"]), int(matches[-1]["data_position"]))

    def _ends_with_newline(self) -> bool:
        if not self._path.is_file() or self._path.stat().st_size == 0:
            return True
        with self._path.open("rb") as save_log:
            save_log.seek(-1, os.SEEK_END)
            return save_log.read(1) == b"\n"

    def _rows(self) -> list[dict]:
        rows, unreadable = [], 0
        for line in self._path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                unreadable += 1      # a line cut short by a crash mid-write
        if unreadable:
            print(f"[crusoe] WARNING: skipped {unreadable} unreadable line(s) of {self._path}", flush=True)
        return rows


@dataclass(frozen=True)
class ResumePoint:
    """Where a run starts: its first step, the prompt batches to skip, and why the log could not say."""

    start_step: int
    data_position: int
    unrecorded_because: str | None = None


def resume_point(start_step: int | None, resume_from: str | None, save_log: SavePointLog) -> ResumePoint:
    """`--start-step`, else the resumed save point's updates; its data position when the log has it."""
    if start_step is not None and start_step < 0:
        raise ResumeRefusedError(f"--start-step {start_step}: a step index is 0 or more")
    if resume_from is None:
        if start_step is not None:
            raise ResumeRefusedError("--start-step needs --resume-from: the checkpoint that holds "
                                     "the steps it skips")
        return ResumePoint(0, 0)
    _require_training_state(resume_from)
    recorded = save_log.find(resume_from)
    updates = start_step
    if updates is None:
        updates = recorded.updates if recorded else updates_saved_in(resume_from)
    if updates is None:
        raise ResumeRefusedError(
            f"{resume_from} records no step: pass --start-step with the number of updates it holds")
    if recorded is None:
        return ResumePoint(updates, updates, f"{SAVE_POINT_LOG_FILENAME} has no line for {resume_from}")
    if recorded.updates != updates:
        return ResumePoint(updates, updates, f"--start-step {updates} differs from the {recorded.updates} "
                                             f"updates {SAVE_POINT_LOG_FILENAME} recorded for {resume_from}")
    return ResumePoint(updates, recorded.data_position)


def _require_training_state(path: str) -> None:
    parts = path.split("/")
    kind = parts[-2] if len(parts) >= 2 else None
    if kind == _TRAINING_STATE_KIND:
        return
    hint = (f": resume from {'/'.join([*parts[:-2], _TRAINING_STATE_KIND, parts[-1]])}"
            if kind == _SAMPLER_KIND else "")
    raise ResumeRefusedError(f"{path} is not a training state (mill://<session>/weights/<name>){hint}")


#: The service's refusal of a with-optimizer resume of a training state that holds no optimizer state, saved
#: before the service stored it with a state (or whose store failed). It is a user-category RequestFailedError
#: with no type of its own, so its words are the signal; a test holds them to the service's.
NO_OPTIMIZER_STATE_REFUSAL = "this checkpoint has no optimizer state"


def load_training_state(trainer: Any, path: str) -> bool:
    """Resume `trainer` from the training state at `path`, with its optimizer state when the installed
    crusoe-post-training and the checkpoint allow it, else its weights alone after one warning saying why.
    True when the optimizer state was restored."""
    try:
        trainer.load_state_with_optimizer(path).result()
        return True
    except OptimizerRestoreNotSupportedError:
        # An SDK from before optimizer restore refuses the call itself, before anything is sent.
        why = (f"the installed SDK {crusoe.post_training.__version__} cannot restore optimizer state")
    except RequestFailedError as error:
        if not holds_no_optimizer_state(error):
            raise
        why = (f"{path} holds no optimizer state: it was saved before the service stored the optimizer "
               "state with a training state")
    print(f"[crusoe] WARNING: resume: {why}. Loading the weights only, so the optimizer (Adam moments and "
          "step count) restarts from zero.", flush=True)
    trainer.load_state(path).result()
    return False


def holds_no_optimizer_state(error: RequestFailedError) -> bool:
    """Whether the service refused a with-optimizer resume because the checkpoint holds no optimizer state."""
    return str(getattr(error, "category", "")) == "user" and NO_OPTIMIZER_STATE_REFUSAL in str(error)


@dataclass(frozen=True)
class FinalSave:
    """Which halves the save point at the end of a run makes."""

    state: bool
    sampler: bool

    @classmethod
    def from_recipe(cls, training: Mapping[str, Any]) -> FinalSave:
        """`training.save_final` and `training.export_final_sampler`, both on by default."""
        # On: the cookbook trains LoRA, whose state is one adapter's size.
        return cls(state=bool(training.get("save_final", True)),
                   sampler=bool(training.get("export_final_sampler", True)))


class Checkpointer:
    """Saves a training client's save points and records them in the log."""

    def __init__(self, trainer: Any, save_log: SavePointLog) -> None:
        self._trainer = trainer
        self._save_log = save_log

    def save(self, point: SavePoint) -> SavedCheckpoint:
        """Both halves; a failed sampler export is a warning, since the state is already saved and logged."""
        state = self._save_state(point)
        try:
            sampler = self._export_sampler(point.name)
        # Best-effort: a periodic sampler is a convenience the run can do without; the final one is not.
        except Exception as error:  # noqa: BLE001
            print(f"[crusoe] WARNING: sampler export {point.name} failed, training continues: {error}",
                  flush=True)
            sampler = None
        return SavedCheckpoint(state, sampler)

    def save_final(self, point: SavePoint, plan: FinalSave) -> SavedCheckpoint:
        """The state, recorded at once; then the sampler, whose failure ends the run."""
        state = self._save_state(point) if plan.state else None
        sampler = self._export_sampler(point.name) if plan.sampler else None
        return SavedCheckpoint(state, sampler)

    def _save_state(self, point: SavePoint) -> str:
        # overwrite: names are session-scoped and only a caller re-saving inside one session repeats one.
        path = self._trainer.save_state(point.name, overwrite=True).result().path
        self._save_log.record(point, path)
        print(f"[crusoe] saved state → {path}", flush=True)
        return path

    def _export_sampler(self, name: str) -> str:
        path = self._trainer.save_weights_for_sampler(name=name).result().path
        print(f"[crusoe] saved sampler → {path}", flush=True)
        return path
