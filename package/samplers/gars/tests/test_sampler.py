"""Tests for ``samplers/gars``. Run from repository root: ``pytest package/samplers/gars``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
import optunahub
import pytest


REGISTRY_ROOT = str(Path(__file__).resolve().parents[3])
GarsSampler: Any = optunahub.load_local_module(
    package="samplers/gars",
    registry_root=REGISTRY_ROOT,
).GarsSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sphere(trial: optuna.Trial) -> float:
    xs = [trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(5)]
    return sum((x - 1.0) ** 2 for x in xs)


def test_n_pop_validation() -> None:
    with pytest.raises(ValueError, match="n_pop must be >= 2"):
        GarsSampler(n_pop=1)


def test_continuous_algorithms_and_beats_random() -> None:
    for kwargs in (
        {"algorithm": "cmaes"},
        {"algorithm": "sep-cmaes"},
        {"algorithm": "pso", "pso_topology": "lbest", "n_pop": 12},
        {"algorithm": "ga", "crossover": "sbx", "mutation": "polynomial", "n_pop": 12},
    ):
        study = optuna.create_study(sampler=GarsSampler(seed=42, **kwargs))
        study.optimize(_sphere, n_trials=150)
        assert study.best_value < 5.0

    cma_study = optuna.create_study(sampler=GarsSampler(seed=0))
    cma_study.optimize(_sphere, n_trials=150)
    rnd_study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    rnd_study.optimize(_sphere, n_trials=150)
    assert cma_study.best_value < rnd_study.best_value


def test_seed_reproducibility_and_maximize() -> None:
    runs: list[list[float | None]] = []
    for _ in range(2):
        study = optuna.create_study(
            direction="maximize",
            sampler=GarsSampler(seed=123),
        )
        study.optimize(lambda t: -_sphere(t), n_trials=50)
        runs.append([tr.value for tr in study.trials])
    assert runs[0] == runs[1]


def test_discrete_and_categorical() -> None:
    def disc_obj(trial: optuna.Trial) -> float:
        a = trial.suggest_int("a", 0, 10)
        b = trial.suggest_int("b", 0, 20, step=2)
        op = trial.suggest_categorical("op", ["low", "high"])
        target = 2 if op == "low" else 8
        return float((a - target) ** 2 + (b - 12) ** 2)

    study = optuna.create_study(
        sampler=GarsSampler(n_pop=12, crossover="two_point", eliminate_duplicates=True, seed=7)
    )
    study.optimize(disc_obj, n_trials=60)
    assert study.best_value <= 4.0


def test_mixed_log_step_wide_and_fixed_distributions() -> None:
    def mixed_obj(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-4, 1.0, log=True)
        q = trial.suggest_float("q", 0.0, 1.0, step=0.25)
        m_log = trial.suggest_int("m_log", 1, 64, log=True)
        wide = trial.suggest_int("wide", 0, 100_000, step=10)
        fixed_i = trial.suggest_int("fixed_i", 5, 5)
        fixed_f = trial.suggest_float("fixed_f", 1.5, 1.5)
        mode = trial.suggest_categorical("mode", ["a", "b"])
        assert fixed_i == 5
        assert fixed_f == 1.5
        bonus = 0.0 if mode == "a" else 1.0
        return (lr - 0.01) ** 2 + (q - 0.5) ** 2 + 1e-4 * m_log + 1e-9 * wide + bonus

    study = optuna.create_study(sampler=GarsSampler(n_pop=10, seed=11))
    study.optimize(mixed_obj, n_trials=40)
    assert len(study.trials) == 40


def test_constraints_func_and_optuna_v5_set_constraint() -> None:
    def c_obj(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0.0, 5.0)
        y = trial.suggest_int("y", 0, 5)
        return -(x + float(y))

    # 1. Explicit constraints_func (x + y <= 4.0)
    study_fn = optuna.create_study(
        sampler=GarsSampler(
            n_pop=12,
            constraints_func=lambda tr: [float(tr.params["x"]) + float(tr.params["y"]) - 4.0],
            seed=3,
        )
    )
    study_fn.optimize(c_obj, n_trials=60)
    feas_fn = [
        t.value
        for t in study_fn.trials
        if t.value is not None and float(t.params["x"]) + float(t.params["y"]) <= 4.0
    ]
    assert feas_fn and min(feas_fn) < -3.2

    # 2. Optuna 5.0 trial.set_constraint when available
    if hasattr(optuna.Trial, "set_constraint"):

        def c_obj_v5(trial: optuna.Trial) -> float:
            x = trial.suggest_float("x", 0.0, 5.0)
            y = trial.suggest_int("y", 0, 5)
            trial.set_constraint("cap", x + float(y) - 4.0)
            return -(x + float(y))

        study_v5 = optuna.create_study(sampler=GarsSampler(n_pop=12, seed=3))
        study_v5.optimize(c_obj_v5, n_trials=60)
        feas_v5 = [
            t.value
            for t in study_v5.trials
            if t.value is not None and float(t.params["x"]) + float(t.params["y"]) <= 4.0
        ]
        assert feas_v5 and min(feas_v5) < -3.2


def test_multi_objective_algorithms() -> None:
    def zdt_like(trial: optuna.Trial) -> tuple[float, float]:
        x = trial.suggest_float("x", 0.0, 1.0)
        y = trial.suggest_float("y", 0.0, 1.0)
        g = 1.0 + 9.0 * y
        return x, g * (1.0 - (x / g) ** 0.5)

    for moo in ("nsga2", "nsga3", "moead"):
        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=GarsSampler(moo_algorithm=moo, n_partitions=4, n_pop=10, seed=5),
        )
        study.optimize(zdt_like, n_trials=35)
        assert len(study.best_trials) >= 2

    # Discrete and mixed multi-objective
    space_d = {"a": IntDistribution(0, 4), "c": CategoricalDistribution(["u", "v"])}
    study_d = optuna.create_study(
        directions=["minimize", "maximize"],
        sampler=GarsSampler(search_space=space_d, n_pop=8, seed=9),
    )
    study_d.optimize(
        lambda t: (
            float(t.suggest_int("a", 0, 4)),
            1.0 if t.suggest_categorical("c", ["u", "v"]) == "v" else 0.0,
        ),
        n_trials=24,
    )
    assert len(study_d.best_trials) >= 1


def test_pruned_trials_warm_start_and_parallel_ask() -> None:
    space: dict[str, BaseDistribution] = {
        "x": FloatDistribution(-3.0, 3.0),
        "y": FloatDistribution(-3.0, 3.0),
    }
    sampler = GarsSampler(n_pop=6, seed=21)
    study = optuna.create_study(sampler=sampler)

    def maybe_prune(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -3.0, 3.0)
        y = trial.suggest_float("y", -3.0, 3.0)
        if trial.number == 3:
            raise optuna.TrialPruned
        return x * x + y * y

    study.optimize(maybe_prune, n_trials=20)

    # Concurrent ask() overflow (> n_pop asks before tells) + warm-start on existing study
    warm = GarsSampler(search_space=space, n_pop=6, seed=99)
    study_warm = optuna.create_study(sampler=warm)
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            study_warm.add_trial(t)

    asked = [study_warm.ask(fixed_distributions=space) for _ in range(9)]
    for tr in asked:
        study_warm.tell(tr, float(tr.params["x"]) ** 2 + float(tr.params["y"]) ** 2)

    warm.reseed_rng()
    tr_after = study_warm.ask(fixed_distributions=space)
    study_warm.tell(tr_after, 0.5)
