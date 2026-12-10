"""Which renderer names are ours, and the upstream trainer release the renderers require.

Needs no upstream trainer, so it runs in the package's own suite; the render-against-template tests
live in test_nemotron_lightning_renderer.py and test_gemma4_renderer.py.
"""

import pathlib

import pytest

from crusoe.post_training_cookbook import _upstream, renderers


@pytest.mark.parametrize(("name", "ours"), [
    pytest.param(renderers.LIGHTNING, True, id="lightning"),
    pytest.param(renderers.LIGHTNING_DISABLE_THINKING, True, id="lightning-disable-thinking"),
    pytest.param(renderers.GEMMA4, True, id="gemma4"),
    pytest.param(renderers.GEMMA4_DISABLE_THINKING, True, id="gemma4-disable-thinking"),
    pytest.param("nemotron3_ultra", False, id="upstream"),
    pytest.param(None, False, id="unset"),
])
def test_only_crusoe_renderer_names_are_ours(name, ours):
    assert renderers.is_ours(name) is ours


@pytest.mark.parametrize("installed", ["0.5.4", "0.5.6", "0.6.0"])
def test_another_trainer_release_is_refused(installed):
    with pytest.raises(renderers.UnsupportedTrainerRelease, match="requirements-games.txt"):
        renderers.check_trainer_release(installed)


def test_the_supported_release_is_accepted():
    renderers.check_trainer_release(_upstream.TRAINER_RELEASE)


def test_the_supported_release_is_the_one_requirements_games_pins():
    requirements = (pathlib.Path(__file__).resolve().parents[1] / "requirements-games.txt").read_text()
    distribution = _upstream.TRAINER_PACKAGE.replace("_", "-")
    pins = [line for line in requirements.splitlines() if line.startswith(distribution)]
    assert pins and pins[0].endswith(f"=={_upstream.TRAINER_RELEASE}")
