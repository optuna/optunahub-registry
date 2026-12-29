"""Tune an estimator whose training time strongly depends on its hyperparameters."""

from __future__ import annotations

import optuna
import optunahub
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


TIME_BUDGET_IN_SECONDS = 60


def objective(trial: optuna.Trial) -> float:
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 1, 512, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 20),
        max_features=trial.suggest_float("max_features", 0.05, 1.0),
        random_state=0,
    )
    X, y = load_digits(return_X_y=True)
    return cross_val_score(model, X, y, cv=3).mean()


if __name__ == "__main__":
    module = optunahub.load_module("samplers/cost_aware_gp")
    sampler = module.CostAwareGPSampler(budget=TIME_BUDGET_IN_SECONDS, seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, timeout=TIME_BUDGET_IN_SECONDS)
    print(f"Best accuracy: {study.best_value:.4f} with {study.best_params}")
    print(f"Number of trials: {len(study.trials)}")
