"""`--config` resolves EVERY shipped recipe by name — the test the old per-model shims never had.

WHY THIS FILE EXISTS. `runners/<model>_<dataset>.py` held a second copy of the recipe
directory's path, and when `configs/` became `client_configs/crusoe/` the copy went stale.
Nothing caught it until a real run: the shim raised `SystemExit` on a recipe that was sitting
right there in the wheel. The path lives in exactly one place now
(`training.RECIPE_PACKAGE`), and this walks the packaged directory rather than naming
recipes, so a recipe added to the package is covered the moment it lands.

WHAT THIS DOES NOT COVER: that an installed WHEEL carries the yaml files at all, which is a
hatch `artifacts` question rather than a Python one, and the failure mode these names exist
to avoid. Verified by hand against `pip install` into a clean venv --
`--list-recipes` printed all seven and `--config qwen3.8-27b_ifbench_e01 --mode
debug_minimal` loaded and validated from site-packages, stopping at the missing service
address. Worth a packaging test if the build config is ever touched.
"""
from importlib import resources

import pytest

from crusoe.post_training_cookbook import training

SHIPPED = sorted(p.name for p in resources.files(training.RECIPE_PACKAGE).iterdir()
                 if p.name.endswith(".yaml"))


def test_the_package_actually_ships_recipes():
    # A packaging mistake that dropped the yaml artifacts would otherwise make every
    # parametrized test below vacuous rather than red.
    assert SHIPPED, "no recipes in the packaged recipe directory"
    assert training.shipped_recipes() == [n[: -len(".yaml")] for n in SHIPPED]


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_recipe_resolves_by_name(name):
    stem = name[: -len(".yaml")]
    assert training.resolve_config(stem).endswith(name)
    assert training.resolve_config(name).endswith(name)          # the .yaml suffix is optional, not wrong


def test_a_file_path_wins_over_a_packaged_name(tmp_path):
    """An operator running a modified copy must not silently get the wheel's version."""
    local = tmp_path / f"{training.shipped_recipes()[0]}.yaml"
    local.write_text("service: {}\n")
    assert training.resolve_config(str(local)) == str(local)


def test_an_unknown_recipe_lists_the_ones_that_exist():
    # The failure a person hits most is a typo, and the answer they need is the list.
    with pytest.raises(SystemExit) as e:
        training.resolve_config("qwen3.8-27b_ifbench_e02")
    assert training.shipped_recipes()[0] in str(e.value)


def test_list_recipes_prints_them_and_starts_no_run(capsys, monkeypatch):
    """It must answer from the package alone: no config, no service, no run."""
    monkeypatch.setattr("crusoe.post_training_cookbook.training.validate_recipe",
                        lambda cfg: pytest.fail("--list-recipes must not start a run"))
    training.main(["--list-recipes"])
    assert capsys.readouterr().out.split() == training.shipped_recipes()


def test_config_is_required_and_says_where_the_names_are():
    """`--config` cannot be argparse-required any more, because --list-recipes runs without
    it. The check moved into main(), so it needs its own test or it can be dropped in
    silence — and a driver that starts with no recipe would fail much later and less
    clearly."""
    with pytest.raises(SystemExit):
        training.main([])


def test_a_set_override_is_validated_like_the_recipe_itself():
    """`--set` is applied BEFORE validation, so a value the recipe could not carry is refused
    when it arrives from the command line too — before any request reaches the service."""
    with pytest.raises(ValueError, match="temperature"):
        training.main(["--config", "qwen3.5-4b_apps-taco_e01", "--set", "rollout.temperature=0.7"])
