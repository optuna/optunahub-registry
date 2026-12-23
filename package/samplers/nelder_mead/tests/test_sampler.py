from __future__ import annotations

import os

import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import FloatDistribution
import optunahub


NelderMeadSampler = optunahub.load_local_module(
    package="samplers/nelder_mead",
    registry_root=os.path.join(os.path.dirname(__file__), "..", "..", ".."),
).NelderMeadSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -10, 10)
    y = trial.suggest_float("y", -10, 10)
    return (x - 3) ** 2 + (y + 4) ** 2


def test_maximize_mirrors_minimize() -> None:
    """Maximizing ``-f`` must evaluate the same points as minimizing ``f``."""
    params = {}
    for direction, sign in (("minimize", 1), ("maximize", -1)):
        search_space: dict[str, BaseDistribution] = {
            "x": FloatDistribution(-10, 10),
            "y": FloatDistribution(-10, 10),
        }
        sampler = NelderMeadSampler(search_space, seed=0)
        study = optuna.create_study(direction=direction, sampler=sampler)
        study.optimize(lambda trial: sign * _objective(trial), n_trials=60)
        params[direction] = [t.params for t in study.trials]

    assert params["minimize"] == params["maximize"]
