from __future__ import annotations

from pathlib import Path

import optuna
import optunahub


def objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -5, 5)
    y = trial.suggest_float("y", -5, 5)
    return x**2 + y**2


registry_root = Path(__file__).resolve().parents[2]
module = optunahub.load_module("samplers/hyperuniform")


if __name__ == "__main__":
    n_init = 16
    n_trials = 30
    search_space = {
        "x": optuna.distributions.FloatDistribution(-5, 5),
        "y": optuna.distributions.FloatDistribution(-5, 5),
    }
    sampler = module.HyperuniformInitSampler(search_space, n_init=n_init)

    print(f"Running {n_init} hyperuniform trials, then {n_trials - n_init} TPE trials.")
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    print(f"Best value: {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")
