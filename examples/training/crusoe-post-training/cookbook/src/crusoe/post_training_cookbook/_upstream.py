"""The one module that names the upstream trainer the game recipes run.

guess_number and TicTacToe run the upstream environment trainer unmodified. A recipe names its
game (`multi_turn.recipe: guess_number`); the module that game runs, and the SDK module whose
client the trainer builds, are spelled here and nowhere else.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import types

from crusoe.post_training._upstream import PACKAGE as SDK_PACKAGE

TRAINER_PACKAGE = SDK_PACKAGE + "_cookbook"
"""The upstream trainer's import name; installed from requirements-games.txt."""

GAMES = {
    "guess_number": TRAINER_PACKAGE + ".recipes.multiplayer_rl.guess_number.train",
    "tictactoe": TRAINER_PACKAGE + ".recipes.multiplayer_rl.text_arena.train",
}
"""Each game a recipe may name, and the upstream module that trains it."""


GAME_REQUIREMENTS = (TRAINER_PACKAGE, "textarena")
"""What the game recipes import that this package does not install (see requirements-games.txt)."""


def missing_game_requirements() -> list[str]:
    """The game requirements that are not importable here, checked without importing them."""
    return [name for name in GAME_REQUIREMENTS if importlib.util.find_spec(name) is None]


def sdk_module() -> types.ModuleType:
    """The SDK module the upstream trainer constructs its `ServiceClient` from."""
    return importlib.import_module(SDK_PACKAGE)


TRAINER_RELEASE = "0.5.5"
"""The trainer release requirements-games.txt pins: `renderers` subclasses its internals."""


def trainer_module(path: str) -> types.ModuleType:
    """An upstream trainer module by its path inside the package, e.g. ``renderers.qwen3_5``."""
    return importlib.import_module(f"{TRAINER_PACKAGE}.{path}")


def installed_trainer_release() -> str:
    """The installed upstream trainer's version."""
    return importlib.metadata.version(TRAINER_PACKAGE)
