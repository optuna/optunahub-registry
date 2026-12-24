"""Minimize a 100-D shifted Sphere with signed residuals or only a scalar score."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import optuna
import optunahub


TARGET = 1e-3


def objective(trial: optuna.Trial, *, scalar: bool = False) -> float:
    x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(100)])
    errors = x - 0.5
    if not scalar:
        trial.set_user_attr("signed_residuals", errors.tolist())
    return float((errors**2).sum())


def stop_at_target(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    if trial.value is not None and trial.value <= TARGET:
        study.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar", action="store_true", help="Return only the scalar score")
    parser.add_argument("--stop-at-target", action="store_true", help="Stop at loss <= 0.001")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    JanusSampler = optunahub.load_local_module(
        package="samplers/janus", registry_root=str(Path(__file__).resolve().parents[2])
    ).JanusSampler
    logging.getLogger("evotorch.core").setLevel(logging.WARNING)
    sampler = JanusSampler(seed=0, n_startup_trials=17)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        lambda trial: objective(trial, scalar=args.scalar),
        n_trials=680,
        callbacks=[stop_at_target] if args.stop_at_target else None,
    )
    hit = next(
        (t.number + 1 for t in study.trials if t.value is not None and t.value <= TARGET), None
    )
    print(f"Best loss after {len(study.trials)} evaluations = {study.best_value:.3g}")
    print(f"First evaluation at or below 0.001 = {hit}" if hit else "Target not reached")
