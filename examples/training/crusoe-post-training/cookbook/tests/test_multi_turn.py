"""The multi-turn mechanism (`multi_turn.py`) and its place behind `training --config`.

A multi-turn recipe speaks the same schema as a single-turn one, so the tests that matter are:
every shipped recipe routes to exactly one mechanism; the shared keys translate onto the
upstream recipe's CLIConfig fields; and a value upstream cannot honour is refused, not ignored.
Nothing here imports the real upstream trainer (it pulls torch); the SDK module it builds its
client from and `crusoe.post_training` are replaced by stand-ins.
"""
import copy
import importlib
import sys
import types

import pytest

from crusoe.post_training_cookbook import config, multi_turn, training
from crusoe.post_training_cookbook._upstream import GAMES, SDK_PACKAGE

MULTI_TURN = ["qwen3.5-4b_guess-number_e01", "qwen3.5-4b_tictactoe_e01",
              "qwen3.6-35b-a3b_guess-number_e01", "qwen3.6-35b-a3b_tictactoe_e01"]


def _load(name, mode="normal"):
    return config.load_config(training.resolve_config(name), mode)


def test_the_four_game_recipes_ship_and_are_listed():
    assert set(MULTI_TURN) <= set(training.shipped_recipes())


@pytest.mark.parametrize("name", training.shipped_recipes())
def test_every_shipped_recipe_routes_to_exactly_one_mechanism(name):
    cfg = _load(name)
    assert multi_turn.is_multi_turn(cfg) == (name in MULTI_TURN)
    config.validate_recipe(cfg)                       # one validator, both mechanisms


@pytest.mark.parametrize("name", MULTI_TURN)
@pytest.mark.parametrize("mode", ["normal", "debug_minimal"])
def test_a_game_recipe_validates_in_both_modes(name, mode):
    config.validate_recipe(_load(name, mode))


def test_the_shared_keys_become_upstream_cli_fields():
    args = multi_turn.cli_args(config.validate_recipe(_load("qwen3.5-4b_guess-number_e01")))
    assert args == ["model_name=Qwen/Qwen3.5-4B", "wandb_name=qwen3.5-4b_guess-number_e01",
                    "log_path=/tmp/qwen3.5-4b_guess-number_e01", "batch_size=32",
                    "group_size=8", "max_tokens=64", "max_steps=28", "learning_rate=3e-05",
                    "save_every=20", "eval_every=2", "renderer_name=qwen3_5_disable_thinking",
                    "behavior_if_log_dir_exists=raise"]


def test_task_knobs_pass_through_from_multi_turn_env():
    args = multi_turn.cli_args(config.validate_recipe(_load("qwen3.5-4b_tictactoe_e01")))
    assert {"game_name=TicTacToe-v0", "test_opponent=base_model",
            "num_train_datapoints=40960", "num_test_datapoints=128"} <= set(args)


def test_debug_minimal_shrinks_the_run_through_the_shared_debug_block():
    args = multi_turn.cli_args(_load("qwen3.5-4b_guess-number_e01", "debug_minimal"))
    assert {"max_steps=2", "batch_size=4", "group_size=4"} <= set(args)


def test_an_existing_log_dir_fails_instead_of_prompting():
    """Upstream defaults to an interactive prompt, an EOFError under nohup or CI."""
    assert "behavior_if_log_dir_exists=raise" in multi_turn.cli_args(_load(MULTI_TURN[0]))


def _recipe(**patch):
    cfg = copy.deepcopy(_load("qwen3.5-4b_guess-number_e01"))
    for dotted, value in patch.items():
        *path, leaf = dotted.split("__")
        node = cfg
        for key in path:
            node = node.setdefault(key, {})
        node[leaf] = value
    return cfg


@pytest.mark.parametrize("patch,needle", [
    ({"lora__rank": 64}, "lora.rank=64 cannot be honoured"),
    ({"rollout__temperature": 0.7}, "rollout.temperature"),
    ({"grpo__normalize_advantages": True}, "grpo.normalize_advantages"),
    ({"optimizer__clip_grad": 1.0}, "optimizer.clip_grad"),
    ({"optimizer__min_lr": 1e-6}, "optimizer.min_lr must equal optimizer.lr"),
])
def test_a_value_upstream_cannot_honour_is_refused(patch, needle):
    with pytest.raises(ValueError, match=needle.replace(".", r"\.")):
        config.validate_recipe(_recipe(**patch))


def test_a_key_with_no_multi_turn_meaning_is_refused_by_name():
    with pytest.raises(ValueError, match=r"optimizer\.beta2"):
        config.validate_recipe(_recipe(optimizer__beta2=0.98))
    with pytest.raises(ValueError, match="reward"):
        config.validate_recipe(_recipe(reward__kind="gsm8k"))


@pytest.mark.parametrize("save_interval", [pytest.param(0, id="no-save-points"),
                                           pytest.param(5, id="every-5-steps")])
def test_save_interval_is_upstreams_save_every(save_interval):
    """Upstream saves state and sampler together at every `save_every`, and always at the end."""
    args = multi_turn.cli_args(config.validate_recipe(_recipe(training__save_interval=save_interval)))
    assert f"save_every={save_interval}" in args


def test_save_final_is_refused_because_upstream_always_saves_the_final_checkpoint():
    with pytest.raises(ValueError, match=r"training\.save_final"):
        config.validate_recipe(_recipe(training__save_final=False))


def test_env_cannot_override_a_field_the_shared_sections_own():
    with pytest.raises(ValueError, match="learning_rate"):
        config.validate_recipe(_recipe(multi_turn__env={"learning_rate": 1e-5}))


@pytest.fixture
def fake_sdks(monkeypatch):
    """Stand-ins for upstream's SDK and `crusoe.post_training`, recording what upstream would construct."""
    made = []
    fake_sdk = types.ModuleType("crusoe.post_training")

    class Cfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_sdk.ServiceConfig = fake_sdk.TrainingBaseModelConfig = fake_sdk.SamplingBaseModelConfig = Cfg
    fake_sdk.LoraTraining = fake_sdk.LoraSampling = Cfg
    fake_sdk.ServiceClient = lambda *a, **kw: made.append(kw) or kw
    sdk = types.ModuleType(SDK_PACKAGE)
    sdk.ServiceClient = object
    monkeypatch.setitem(sys.modules, "crusoe.post_training", fake_sdk)
    # `import crusoe.post_training` reads the attribute on the namespace package before sys.modules.
    monkeypatch.setattr(importlib.import_module("crusoe"), "post_training", fake_sdk, raising=False)
    monkeypatch.setitem(sys.modules, SDK_PACKAGE, sdk)
    return sdk, made


def test_upstreams_client_becomes_a_session_for_the_base_model(fake_sdks):
    sdk, made = fake_sdks
    multi_turn.install_service_client("Qwen/Qwen3.5-4B")
    sdk.ServiceClient(base_url=None)          # what the upstream recipe passes
    sc = made[0]["service_config"]
    trained = [(m.base_model, m.config.rank) for m in sc.training_client_base_models]
    assert trained == [("Qwen/Qwen3.5-4B", 32)]
    served = [(m.base_model, m.config.max_rank) for m in sc.sampling_client_base_models]
    assert served == [("Qwen/Qwen3.5-4B", 32)]
    assert made[0]["base_url"] is None           # left for the SDK to resolve from env


def test_every_upstream_client_in_a_run_shares_one_session(fake_sdks):
    """TicTacToe's base-model opponent builds a second upstream ServiceClient; it must not
    provision a second Crusoe Managed Post-Training session."""
    sdk, made = fake_sdks
    multi_turn.install_service_client("Qwen/Qwen3.5-4B")
    first = sdk.ServiceClient(base_url=None, user_metadata={"recipe": "x"})   # rl.train.main
    second = sdk.ServiceClient(base_url=None)                                 # the opponent
    assert first is second and len(made) == 1


@pytest.fixture
def ran(fake_sdks, monkeypatch):
    out = {}
    monkeypatch.setenv("CRUSOE_API_KEY", "test-key")
    monkeypatch.setattr(multi_turn, "missing_game_requirements", lambda: [])   # the trainer is a stand-in
    monkeypatch.setattr("runpy.run_module",
                        lambda m, **kw: out.update(module=m, argv=list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x"])
    return out


def test_the_shared_flags_mean_the_same_on_a_game_recipe(ran):
    training.main(["--config", "qwen3.6-35b-a3b_guess-number_e01", "--steps", "4",
                   "--set", "optimizer.lr=1e-5", "--set", "optimizer.min_lr=1e-5",
                   "--set", "logging.eval_interval=1", "--set", "logging.wandb_project=p"])
    assert ran["module"] == GAMES["guess_number"]
    assert {"max_steps=4", "learning_rate=1e-5", "eval_every=1", "wandb_project=p"} <= set(ran["argv"])


def test_no_wandb_drops_the_project(ran):
    training.main(["--config", MULTI_TURN[0], "--set", "logging.eval_interval=2",
                   "--set", "logging.wandb_project=p", "--no-wandb"])
    assert not any(a.startswith("wandb_project=") for a in ran["argv"])


def test_flags_with_no_multi_turn_meaning_are_refused(ran):
    with pytest.raises(SystemExit):
        training.main(["--config", MULTI_TURN[0], "--resume-from", "/tmp/x"])
    with pytest.raises(SystemExit):
        training.main(["--config", MULTI_TURN[0], "--logger", "mlflow"])


def test_a_missing_game_install_names_the_requirements_file(ran, monkeypatch):
    monkeypatch.setattr(multi_turn, "missing_game_requirements", lambda: ["textarena"])
    with pytest.raises(SystemExit, match="requirements-games.txt"):
        training.main(["--config", MULTI_TURN[0], "--set", "logging.eval_interval=2"])
    assert "module" not in ran                   # refused before the trainer was started


def test_a_game_recipe_runs_against_the_default_endpoint(ran, monkeypatch):
    """No CRUSOE_BASE_URL is the normal case: the SDK's default endpoint is the service."""
    monkeypatch.delenv("CRUSOE_BASE_URL", raising=False)
    training.main(["--config", MULTI_TURN[0], "--set", "logging.eval_interval=2"])
    assert ran["module"] == GAMES["guess_number"]


@pytest.mark.parametrize(("renderer", "registered"), [
    pytest.param("crusoe/nemotron3_5_lightning", True, id="ours-is-registered-first"),
    pytest.param("qwen3_5", False, id="upstreams-is-left-alone"),
])
def test_a_crusoe_renderer_is_registered_before_upstream_resolves_it(ran, monkeypatch, renderer, registered):
    calls = []
    monkeypatch.setattr(multi_turn.renderers, "register", lambda: calls.append(sys.argv[:]))
    training.main(["--config", MULTI_TURN[0], "--set", "logging.eval_interval=2",
                   "--set", f"multi_turn.renderer={renderer}"])
    assert bool(calls) is registered
    assert calls == [] or calls[0] == ["x"]      # before the upstream recipe's argv is installed
    assert f"renderer_name={renderer}" in ran["argv"]
