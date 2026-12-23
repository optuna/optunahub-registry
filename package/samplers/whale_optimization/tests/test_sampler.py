from __future__ import annotations

import os

import optuna
import optunahub


WhaleOptimizationSampler = optunahub.load_local_module(
    package="samplers/whale_optimization",
    registry_root=os.path.join(os.path.dirname(__file__), "..", "..", ".."),
).WhaleOptimizationSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -10, 10)
    y = trial.suggest_float("y", -10, 10)
    return (x - 3) ** 2 + (y + 4) ** 2


def test_maximize_mirrors_minimize() -> None:
    """Maximizing ``-f`` must evaluate the same points as minimizing ``f``."""
    params = {}
    for direction, sign in (("minimize", 1), ("maximize", -1)):
        study = optuna.create_study(direction=direction, sampler=WhaleOptimizationSampler(seed=0))
        study.optimize(lambda trial: sign * _objective(trial), n_trials=60)
        params[direction] = [t.params for t in study.trials]

    assert params["minimize"] == params["maximize"]
