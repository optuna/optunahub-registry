from __future__ import annotations

import os

import numpy as np
import optuna
import optunahub


SimulatedAnnealingSampler = optunahub.load_local_module(
    package="samplers/simulated_annealing",
    registry_root=os.path.join(os.path.dirname(__file__), "..", "..", ".."),
).SimulatedAnnealingSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -10, 10)
    y = trial.suggest_float("y", -10, 10)
    return (x - 3) ** 2 + (y + 4) ** 2


def test_maximize_mirrors_minimize() -> None:
    """Maximizing ``-f`` must evaluate the same points as minimizing ``f``."""
    params = {}
    for direction, sign in (("minimize", 1), ("maximize", -1)):
        sampler = SimulatedAnnealingSampler()
        sampler._rng = np.random.RandomState(0)
        study = optuna.create_study(direction=direction, sampler=sampler)
        study.enqueue_trial({"x": -5.0, "y": 5.0})
        study.optimize(lambda trial: sign * _objective(trial), n_trials=60)
        params[direction] = [t.params for t in study.trials]

    assert params["minimize"] == params["maximize"]
