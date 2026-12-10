"""Save points: a training state and a named sampler at every one, named for the updates they hold,
scored by the eval of the same label, and resumable where the data stood."""
from __future__ import annotations

import types

import pytest
from crusoe.post_training import OptimizerRestoreNotSupportedError, RequestFailedError
from crusoe.post_training import types as sdk_types

from crusoe.post_training_cookbook import config, training
from crusoe.post_training_cookbook.checkpoints import (
    Checkpointer,
    CountedBatches,
    FinalSave,
    ResumeRefusedError,
    RunSchedule,
    SavePoint,
    SavePointLog,
    load_training_state,
    resume_point,
    updates_saved_in,
)

SESSION = "mill://msess_a"


def _state(name):
    return f"{SESSION}/weights/{name}"


class _FakeTrainer:
    """Records the saves it is asked for and answers each with the path the service would mint."""

    def __init__(self):
        self.calls = []

    def save_state(self, name, ttl_seconds=None, overwrite=False):
        self.calls.append(("state", name, overwrite))
        return _resolved(_state(name))

    def save_weights_for_sampler(self, name, ttl_seconds=None):
        self.calls.append(("sampler", name))
        return _resolved(f"{SESSION}/sampler_weights/{name}")


def _resolved(path):
    return types.SimpleNamespace(result=lambda: types.SimpleNamespace(path=path))


@pytest.fixture
def save_log(tmp_path):
    return SavePointLog(str(tmp_path))


@pytest.mark.parametrize("updates, save_interval, saves", [
    pytest.param(5, 0, False, id="interval-0-never-saves"),
    pytest.param(0, 5, False, id="nothing-trained-yet"),
    pytest.param(4, 5, False, id="between-save-points"),
    pytest.param(5, 5, True, id="first-save-point"),
    pytest.param(10, 5, True, id="every-interval-after"),
    pytest.param(1, 1, True, id="interval-1-saves-every-update"),
    pytest.param(20, 5, False, id="the-last-updates-save-point-is-the-final-one"),
])
def test_a_save_point_falls_every_save_interval_updates(updates, save_interval, saves):
    schedule = RunSchedule(total_updates=20, eval_interval=0, save_interval=save_interval)
    assert schedule.saves_after(updates) is saves


@pytest.mark.parametrize("updates, eval_interval, evaluates", [
    pytest.param(0, 5, True, id="the-base-policy"),
    pytest.param(5, 5, True, id="every-interval"),
    pytest.param(4, 5, False, id="between-evals"),
    pytest.param(21, 5, True, id="before-the-last-batch"),
    pytest.param(22, 5, False, id="the-final-policy-is-unscored"),
    pytest.param(22, 11, False, id="the-final-policy-is-unscored-even-on-an-interval"),
    pytest.param(5, 0, False, id="interval-0-never-evaluates"),
])
def test_an_eval_falls_every_eval_interval_and_before_the_last_batch(updates, eval_interval, evaluates):
    assert RunSchedule(total_updates=22, eval_interval=eval_interval, save_interval=0).evaluates_after(
        updates) is evaluates


def _upstream_evals(start_batch, end_batch, eval_every):
    """The batches upstream evaluates before (its rl/train.py, `for i_batch in range(start_batch,
    end_batch)`): `(eval_every > 0 and i_batch % eval_every == 0) or i_batch == end_batch - 1`."""
    return [i_batch for i_batch in range(start_batch, end_batch)
            if (eval_every > 0 and i_batch % eval_every == 0) or i_batch == end_batch - 1]


@pytest.mark.parametrize("total, eval_interval, start", [
    pytest.param(41, 40, 0, id="a-41-step-regression-case"),
    pytest.param(21, 20, 0, id="the-qwen3.5-4b-recipe"),
    pytest.param(200, 10, 0, id="a-200-step-recipe"),
    pytest.param(145, 20, 60, id="resumed-on-an-eval"),
    pytest.param(145, 20, 50, id="resumed-between-evals"),
    pytest.param(40, 10, 39, id="resumed-before-the-last-batch"),
    pytest.param(1, 5, 0, id="one-batch"),
    pytest.param(10, 3, 0, id="the-last-batch-off-the-interval"),
])
def test_evals_fall_where_upstreams_do(total, eval_interval, start):
    schedule = RunSchedule(total_updates=total, eval_interval=eval_interval, save_interval=0)
    evaluated = [u for u in range(start, total + 1) if schedule.evaluates_after(u)]
    assert evaluated == _upstream_evals(start, total, eval_interval)


def test_every_save_point_is_a_scored_policy_when_the_intervals_align():
    schedule = RunSchedule(total_updates=100, eval_interval=10, save_interval=10)
    saved = [u for u in range(101) if schedule.saves_after(u)]
    assert saved and all(schedule.evaluates_after(u) for u in saved)
    assert not schedule.evaluates_after(100)        # the final save point, unscored as upstream's is


@pytest.mark.parametrize("path, updates", [
    pytest.param(_state("step-000050"), 50, id="a-save-point-holds-its-updates"),
    pytest.param(_state("final"), None, id="final-records-no-step"),
    pytest.param(_state("state-000050"), None, id="an-older-cookbooks-name"),
    pytest.param(_state("step-50-extra"), None, id="a-customers-own-name"),
])
def test_a_save_points_path_records_the_updates_it_holds(path, updates):
    assert updates_saved_in(path) == updates


def test_a_save_point_saves_the_state_then_the_sampler_under_one_name(save_log):
    trainer = _FakeTrainer()
    saved = Checkpointer(trainer, save_log).save(SavePoint(updates=20, data_position=20))
    assert trainer.calls == [("state", "step-000020", True), ("sampler", "step-000020")]
    assert (saved.state_path, saved.sampler_path) == (_state("step-000020"),
                                                      f"{SESSION}/sampler_weights/step-000020")


@pytest.mark.parametrize("training_section, plan", [
    pytest.param({}, FinalSave(state=True, sampler=True), id="both-by-default"),
    pytest.param({"save_final": False}, FinalSave(state=False, sampler=True), id="state-opted-out"),
    pytest.param({"export_final_sampler": False}, FinalSave(state=True, sampler=False), id="no-sampler"),
])
def test_the_final_save_point_follows_the_recipe(training_section, plan):
    assert FinalSave.from_recipe(training_section) == plan


@pytest.mark.parametrize("plan, calls", [
    pytest.param(FinalSave(state=True, sampler=True),
                 [("state", "step-000030", True), ("sampler", "step-000030")], id="both"),
    pytest.param(FinalSave(state=False, sampler=True), [("sampler", "step-000030")], id="sampler-only"),
    pytest.param(FinalSave(state=True, sampler=False), [("state", "step-000030", True)], id="state-only"),
    pytest.param(FinalSave(state=False, sampler=False), [], id="nothing"),
])
def test_the_final_save_point_is_named_for_its_updates_with_the_halves_asked(save_log, plan, calls):
    trainer = _FakeTrainer()
    saved = Checkpointer(trainer, save_log).save_final(SavePoint(30, 30), plan)
    assert trainer.calls == calls
    assert (saved.state_path is not None, saved.sampler_path is not None) == (plan.state, plan.sampler)


@pytest.mark.parametrize("start_step, resume_from, expected", [
    pytest.param(None, None, (0, 0), id="a-fresh-run-starts-at-0"),
    pytest.param(None, _state("step-000050"), (50, 50), id="the-name-gives-the-step"),
    pytest.param(7, _state("step-000050"), (7, 7), id="start-step-overrides"),
    pytest.param(51, _state("state-000050"), (51, 51), id="an-older-name-with-start-step"),
])
def test_a_resume_starts_after_the_updates_its_checkpoint_holds(save_log, start_step, resume_from, expected):
    point = resume_point(start_step, resume_from, save_log)
    assert (point.start_step, point.data_position) == expected


@pytest.mark.parametrize("resume_from", [pytest.param(_state("final"), id="final"),
                                         pytest.param(_state("state-000050"), id="an-older-name")])
def test_a_resume_that_cannot_say_where_it_starts_is_refused(save_log, resume_from):
    with pytest.raises(ResumeRefusedError, match="--start-step"):
        resume_point(None, resume_from, save_log)


def test_a_resume_skips_exactly_the_batches_its_save_point_recorded(save_log):
    """A refill step draws a varying number of batches, so the log, not the step, says how many."""
    Checkpointer(_FakeTrainer(), save_log).save(SavePoint(updates=20, data_position=27))
    point = resume_point(None, _state("step-000020"), save_log)
    assert (point.start_step, point.data_position, point.unrecorded_because) == (20, 27, None)


@pytest.mark.parametrize("start_step, why", [
    pytest.param(None, "checkpoints.jsonl has no line for", id="never-recorded"),
    pytest.param(7, "--start-step 7 differs from the 20 updates checkpoints.jsonl recorded",
                 id="start-step-differs"),
])
def test_a_resume_the_log_cannot_place_skips_one_batch_per_step_and_says_why(save_log, start_step, why):
    if start_step is not None:
        Checkpointer(_FakeTrainer(), save_log).save(SavePoint(updates=20, data_position=27))
    point = resume_point(start_step, _state("step-000020"), save_log)
    assert point.data_position == point.start_step and why in point.unrecorded_because


def test_a_negative_start_step_is_refused(save_log):
    with pytest.raises(ResumeRefusedError, match="--start-step -1"):
        resume_point(-1, _state("step-000020"), save_log)


def test_a_start_step_without_a_checkpoint_is_refused(save_log):
    with pytest.raises(ResumeRefusedError, match="--resume-from"):
        resume_point(5, None, save_log)


def test_a_record_after_a_line_a_crash_cut_short_is_still_found(tmp_path, capsys):
    save_log = SavePointLog(str(tmp_path))
    save_log.record(SavePoint(10, 12), _state("step-000010"))
    with (tmp_path / "checkpoints.jsonl").open("a") as cut_short:
        cut_short.write('{"updates": 20, "data_pos')
    save_log.record(SavePoint(30, 33), _state("step-000030"))
    assert resume_point(None, _state("step-000010"), save_log).data_position == 12
    assert resume_point(None, _state("step-000030"), save_log).data_position == 33
    assert capsys.readouterr().out.count("skipped 1 unreadable line") == 2      # once per read, blanks silent


def _failing_export(name, ttl_seconds=None):
    raise RuntimeError("the sampler export failed")


def test_a_failed_periodic_sampler_export_is_a_warning_and_the_state_stays_resumable(save_log, capsys):
    trainer = _FakeTrainer()
    trainer.save_weights_for_sampler = _failing_export
    checkpointer = Checkpointer(trainer, save_log)
    saved = [checkpointer.save(SavePoint(updates, updates + 3)) for updates in (10, 20)]
    assert [s.sampler_path for s in saved] == [None, None]
    assert resume_point(None, _state("step-000020"), save_log).data_position == 23
    out = capsys.readouterr().out
    assert "WARNING: sampler export step-000020 failed" in out and "saved sampler" not in out


def test_a_failed_final_sampler_export_ends_the_run_with_its_state_recorded(save_log):
    trainer = _FakeTrainer()
    trainer.save_weights_for_sampler = _failing_export
    with pytest.raises(RuntimeError, match="sampler export failed"):
        Checkpointer(trainer, save_log).save_final(SavePoint(30, 31), FinalSave(state=True, sampler=True))
    assert resume_point(None, _state("step-000030"), save_log).data_position == 31


def test_a_sampler_cannot_be_resumed_and_the_refusal_names_its_training_state(save_log):
    with pytest.raises(ResumeRefusedError, match="resume from mill://msess_a/weights/step-000020"):
        resume_point(None, f"{SESSION}/sampler_weights/step-000020", save_log)


def test_counted_batches_start_at_the_position_and_count_every_batch():
    data = CountedBatches(iter(range(100)), start=27)
    assert [next(data), next(data)] == [27, 28] and data.drawn == 29


class _Provisioned(Exception):
    """Raised where the driver would open a session, carrying the config it would open it with."""


@pytest.fixture
def driver(monkeypatch, tmp_path):
    """training.main up to the session it would open: the config it reached, or its refusal."""
    def refuse_to_provision(config, checkpoint=None):
        raise _Provisioned(config)

    monkeypatch.setattr(training, "ServiceClient", refuse_to_provision)

    def run(*argv):
        with pytest.raises(_Provisioned) as reached:
            training.main(["--config", "qwen3.5-4b_apps-taco_e01", "--logger", "console", "--no-wandb",
                           "--set", f"paths.output_dir={tmp_path}", *argv])
        return reached.value.args[0]
    return run


@pytest.mark.parametrize("key, value", [
    pytest.param("save_final", False, id="save-final"),
    pytest.param("export_final_sampler", False, id="export-final-sampler"),
])
def test_the_save_knobs_no_recipe_carries_can_be_set_from_the_command_line(driver, key, value):
    assert driver("--set", f"training.{key}={value}")["training"][key] == value


@pytest.mark.parametrize("argv", [
    pytest.param(["--resume-from", _state("final")], id="a-resume-with-no-step"),
    pytest.param(["--resume-from", f"{SESSION}/sampler_weights/step-000020"], id="a-resume-from-a-sampler"),
    pytest.param(["--start-step", "5"], id="a-start-step-without-a-checkpoint"),
    pytest.param(["--resume-from", _state("step-000005"), "--start-step", "-1"], id="a-negative-start-step"),
    pytest.param(["--resume-from", _state("step-000021")], id="nothing-left-to-train"),
])
def test_a_run_that_cannot_proceed_is_refused_before_a_session_opens(monkeypatch, tmp_path, argv):
    monkeypatch.setattr(training, "ServiceClient", lambda **kw: pytest.fail("a session was opened"))
    with pytest.raises(SystemExit):
        training.main(["--config", "qwen3.5-4b_apps-taco_e01", "--set", f"paths.output_dir={tmp_path}",
                       *argv])


class _FakeSession:
    """A session whose trainer records its saves; `fail_on` names a trainer call that raises."""

    def __init__(self, fail_on=None):
        self.trainer, self.closed, self._fail_on, self.loads = _FakeTrainer(), False, fail_on, []

    def __call__(self, config, checkpoint=None):
        return self

    def create_training_client(self):
        sampler = types.SimpleNamespace(get_tokenizer=lambda: None)
        trainer = self.trainer
        trainer.sync_and_get_sampler = lambda name: sampler
        for call in ("load_state", "load_state_with_optimizer"):
            setattr(trainer, call, lambda path, call=call: self._load(call, path))
        return trainer

    def _load(self, call, path):
        self.loads.append((call, path))
        if self._fail_on == call:
            raise RuntimeError("the engine refused the checkpoint")
        return _resolved(path)

    def close(self):
        self.closed = True


def test_an_error_after_the_session_opens_still_closes_it(monkeypatch, tmp_path):
    session = _FakeSession(fail_on="load_state_with_optimizer")
    monkeypatch.setattr(training, "ServiceClient", session)
    with pytest.raises(RuntimeError, match="refused the checkpoint"):
        training.main(["--config", "qwen3.5-4b_apps-taco_e01", "--logger", "console", "--no-wandb",
                       "--set", f"paths.output_dir={tmp_path}", "--resume-from", _state("step-000020")])
    assert session.closed


def test_a_resume_restores_the_optimizer_state_with_the_weights(monkeypatch, tmp_path):
    """As upstream resumes: load_state_with_optimizer, never the weights-only load_state."""
    session = _FakeSession(fail_on="load_state_with_optimizer")  # stops the run once it has loaded
    monkeypatch.setattr(training, "ServiceClient", session)
    with pytest.raises(RuntimeError, match="refused the checkpoint"):
        training.main(["--config", "qwen3.5-4b_apps-taco_e01", "--logger", "console", "--no-wandb",
                       "--set", f"paths.output_dir={tmp_path}", "--resume-from", _state("step-000020")])
    assert session.loads == [("load_state_with_optimizer", _state("step-000020"))]


def _refused(message, category=sdk_types.RequestErrorCategory.User):
    """A failed request as the SDK raises it from a future's result()."""
    return RequestFailedError(f"Request failed: {message} for self.request_id='req-1' and expected type "
                              "self.model_cls=LoadWeightsResponse", request_id="req-1", category=category)


#: The service's words for a training state saved before it stored optimizer state with one.
_NO_OPTIMIZER_STATE = (
    "this checkpoint has no optimizer state this project can restore (it was saved before optimizer state "
    "was kept, its optimizer state failed to store, or it was saved in another project), so it cannot be "
    "resumed with its optimizer; resume a later checkpoint of this project with its optimizer, or load this "
    "one's weights alone")


class _ResumingTrainer:
    """A training client whose load_state_with_optimizer answers as the SDK and the service would."""

    def __init__(self, sdk_refuses=False, service_refuses=None):
        self.loads, self._sdk_refuses, self._service_refuses = [], sdk_refuses, service_refuses

    def load_state_with_optimizer(self, path):
        self.loads.append(("load_state_with_optimizer", path))
        if self._sdk_refuses:  # crusoe-post-training 0.1.0.dev5: refused on the call, nothing sent
            raise OptimizerRestoreNotSupportedError()
        if self._service_refuses is not None:
            def result(error=self._service_refuses):
                raise error
            return types.SimpleNamespace(result=result)
        return _resolved(path)

    def load_state(self, path):
        self.loads.append(("load_state", path))
        return _resolved(path)


def _warnings(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]


def test_a_resume_restores_the_optimizer_state_when_the_sdk_and_the_checkpoint_can(capsys):
    trainer = _ResumingTrainer()
    assert load_training_state(trainer, _state("step-000020")) is True
    assert trainer.loads == [("load_state_with_optimizer", _state("step-000020"))]
    assert _warnings(capsys) == []


@pytest.mark.parametrize("trainer, says", [
    pytest.param(_ResumingTrainer(sdk_refuses=True), "the installed SDK", id="an-sdk-too-old"),
    pytest.param(_ResumingTrainer(service_refuses=_refused(_NO_OPTIMIZER_STATE)),
                 f"{_state('step-000020')} holds no optimizer state: it was saved before",
                 id="a-checkpoint-without-optimizer-state"),
])
def test_a_resume_that_cannot_restore_the_optimizer_loads_the_weights_with_one_warning(capsys, trainer, says):
    assert load_training_state(trainer, _state("step-000020")) is False
    assert trainer.loads == [("load_state_with_optimizer", _state("step-000020")),
                             ("load_state", _state("step-000020"))]
    (warning,) = _warnings(capsys)
    assert says in warning and "restarts from zero" in warning


@pytest.mark.parametrize("refusal", [
    pytest.param(_refused("this checkpoint's optimizer state was saved by a trainer split across its GPUs "
                          "another way, so it cannot be restored here"), id="another-layout"),
    pytest.param(_refused(_NO_OPTIMIZER_STATE, sdk_types.RequestErrorCategory.Server), id="a-server-fault"),
])
def test_any_other_refusal_of_the_optimizer_restore_ends_the_resume(capsys, refusal):
    trainer = _ResumingTrainer(service_refuses=refusal)
    with pytest.raises(RequestFailedError):
        load_training_state(trainer, _state("step-000020"))
    assert trainer.loads == [("load_state_with_optimizer", _state("step-000020"))]
    assert _warnings(capsys) == []


@pytest.mark.parametrize("name", training.shipped_recipes())
def test_every_recipe_declares_its_save_points_and_leaves_the_final_state_on(name):
    section = config.load_config(training.resolve_config(name))["training"]
    assert isinstance(section.get("save_interval"), int) and section["save_interval"] >= 0
    assert "save_final" not in section


@pytest.mark.parametrize("name", training.shipped_recipes())
def test_every_save_point_a_recipe_makes_is_one_its_evals_score(name):
    cfg = config.load_config(training.resolve_config(name))
    save, every = cfg["training"]["save_interval"], (cfg.get("logging") or {}).get("eval_interval") or 0
    assert not (save and every) or save % every == 0
