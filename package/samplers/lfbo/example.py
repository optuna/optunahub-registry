from __future__ import annotations

import optuna
import optunahub
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


X, y = load_digits(return_X_y=True)


def objective(trial: optuna.Trial) -> float:
    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=trial.suggest_float("C", 1e-3, 1e3, log=True),
            gamma=trial.suggest_float("gamma", 1e-6, 1.0, log=True),
            kernel=trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"]),
        ),
    )
    return cross_val_score(model, X, y, cv=3).mean()


if __name__ == "__main__":
    module = optunahub.load_module(package="samplers/lfbo")
    sampler = module.LFBOSampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=50)
    print(study.best_params, study.best_value)
