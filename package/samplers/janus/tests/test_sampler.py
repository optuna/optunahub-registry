"""Exercise the OptunaHub entry point against the released engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
import optunahub
import pytest


JanusSampler = optunahub.load_local_module(
    package="samplers/janus", registry_root=str(Path(__file__).resolve().parents[3])
).JanusSampler


def test_seeded_scalar_study_respects_start_and_bounds() -> None:
    def run() -> list[float]:
        start = {"x": 0.9, "y": 0.8}
        study = optuna.create_study(sampler=JanusSampler(seed=3, x0=start))
        study.enqueue_trial(start)

        def objective(trial: optuna.Trial) -> float:
            x = trial.suggest_float("x", 0.0, 1.0)
            y = trial.suggest_float("y", 0.0, 1.0)
            return (x - 0.2) ** 2 + (y - 0.3) ** 2 - 1.0

        study.optimize(objective, n_trials=65)
        assert study.trials[0].params == start
        assert study.best_value < -0.99
        assert all(0 <= v <= 1 for t in study.trials for v in t.params.values())
        return [float(t.value) for t in study.trials if t.value is not None]

    np.testing.assert_array_equal(run(), run())


@pytest.mark.parametrize("attribute", ["component_losses", "rae", "signed_residuals"])
def test_vector_feedback_preserves_the_reported_score(attribute: str) -> None:
    study = optuna.create_study(
        sampler=JanusSampler(seed=7, n_startup_trials=6, cma_opts={"popsize": 6})
    )

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1.0, 1.0)
        y = trial.suggest_float("y", -1.0, 1.0)
        residual = np.array([x - 0.25, y + 0.5])
        errors = residual if attribute == "signed_residuals" else residual**2
        trial.set_user_attr(attribute, errors.tolist())
        return float(residual @ residual)

    study.optimize(objective, n_trials=60)
    assert len(study.trials) == 60
    for t in study.trials:
        v = np.asarray(t.user_attrs[attribute])
        assert t.value == pytest.approx(v @ v if attribute == "signed_residuals" else v.sum())
    if attribute == "signed_residuals":
        assert study.best_value < 1e-12


def test_mixed_directions_preserve_both_objectives() -> None:
    study = optuna.create_study(
        directions=["minimize", "maximize"],
        sampler=JanusSampler(seed=42, cma_opts={"popsize": 8}),
    )

    def beam(trial: optuna.Trial) -> tuple[float, float]:
        w = trial.suggest_float("width", 0.5, 2.0)
        h = trial.suggest_float("height", 0.5, 2.0)
        return w * h, w * h**3

    study.optimize(beam, n_trials=45)
    assert len(study.best_trials) > 1
    for t in study.trials:
        w, h = t.params["width"], t.params["height"]
        assert t.values == pytest.approx((w * h, w * h**3))


def test_pruned_trial_does_not_block_further_sampling() -> None:
    study = optuna.create_study(sampler=JanusSampler(seed=10))

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1.0, 1.0)
        y = trial.suggest_float("y", -1.0, 1.0)
        if trial.number == 3:
            raise optuna.TrialPruned()
        return x**2 + y**2

    study.optimize(objective, n_trials=45)
    assert study.trials[3].state == optuna.trial.TrialState.PRUNED
    assert study.trials[-1].state == optuna.trial.TrialState.COMPLETE
    assert len({tuple(t.params.values()) for t in study.trials[4:]}) > 10
