"""Tests for ``samplers/gars``. Run from repository root: ``pytest package/samplers/gars``."""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import pickle
from typing import Any

import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.testing.pytest_samplers import BasicSamplerTestCase
from optuna.testing.pytest_samplers import MultiObjectiveSamplerTestCase
from optuna.testing.pytest_samplers import RelativeSamplerTestCase
from optuna.trial import TrialState
import optunahub
import pytest


REGISTRY_ROOT = str(Path(__file__).resolve().parents[3])
GarsSampler: Any = optunahub.load_local_module(
    package="samplers/gars",
    registry_root=REGISTRY_ROOT,
).GarsSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


class TestOfficialOptunaSamplerSuite(
    BasicSamplerTestCase,
    MultiObjectiveSamplerTestCase,
    RelativeSamplerTestCase,
):
    @pytest.fixture
    def sampler(self) -> Callable[[], BaseSampler]:
        return lambda: GarsSampler(seed=0)


def _sphere(trial: optuna.Trial) -> float:
    xs = [trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(5)]
    return sum((x - 1.0) ** 2 for x in xs)


def test_constructor_validation_and_warnings() -> None:
    for bad_kwargs in (
        {"n_pop": 1},
        {"n_pop": True},
        {"n_breed": 0},
        {"n_breed": False},
        {"n_mutate": 0},
        {"n_partitions": 0},
        {"n_partitions": True},
        {"algorithm": "typo"},
        {"moo_algorithm": "typo"},
        {"crossover": "typo"},
        {"mutation": "typo"},
        {"pso_topology": "typo"},
        {"mutation_sigma": 0.0},
        {"mutation_sigma": -0.5},
        {"mutation_sigma": math.nan},
        {"mutation_sigma": math.inf},
        {"mutation_sigma": True},
    ):
        with pytest.raises(ValueError):
            GarsSampler(**bad_kwargs)

    with pytest.raises(TypeError):
        GarsSampler(search_space={"x": object()})
    with pytest.raises(TypeError):
        GarsSampler(independent_sampler=object())

    # Crossover domain mismatch warns cleanly and falls back instead of crashing mid-study
    study_disc = optuna.create_study(sampler=GarsSampler(n_pop=4, crossover="sbx", seed=0))
    with pytest.warns(UserWarning, match="pure discrete"):
        study_disc.optimize(lambda t: float(t.suggest_int("k", 0, 5)), n_trials=6)

    study_cont = optuna.create_study(sampler=GarsSampler(n_pop=4, crossover="one_point", seed=0))
    with pytest.warns(UserWarning, match="pure discrete"):
        study_cont.optimize(lambda t: t.suggest_float("x", -1.0, 1.0) ** 2, n_trials=6)

    # Explicit non-default algorithm warns when study is discrete/mixed or multi-objective
    study_pso_disc = optuna.create_study(sampler=GarsSampler(n_pop=4, algorithm="pso", seed=0))
    with pytest.warns(UserWarning, match="only applies to pure continuous"):
        study_pso_disc.optimize(lambda t: float(t.suggest_int("k", 0, 10)), n_trials=4)


def test_no_trial1_duplicate_and_full_warm_start_advances_generation() -> None:
    for algo in ("cmaes", "sep-cmaes", "pso", "ga"):
        st = optuna.create_study(sampler=GarsSampler(algorithm=algo, n_pop=6, seed=42))
        st.optimize(_sphere, n_trials=3)
        assert st.trials[0].params != st.trials[1].params

    st_disc = optuna.create_study(sampler=GarsSampler(n_pop=6, seed=42))
    st_disc.optimize(
        lambda t: float(t.suggest_int("a", 0, 10_000) + t.suggest_int("b", 0, 10_000)),
        n_trials=3,
    )
    assert st_disc.trials[0].params != st_disc.trials[1].params

    st_moo = optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=GarsSampler(moo_algorithm="nsga2", n_pop=6, seed=42),
    )
    st_moo.optimize(
        lambda t: (t.suggest_float("x", 0.0, 1.0), t.suggest_float("y", 0.0, 1.0)),
        n_trials=3,
    )
    assert st_moo.trials[0].params != st_moo.trials[1].params

    # Attaching GarsSampler(n_pop=6) to a study that already has >= 6 COMPLETE trials
    # immediately advances to Generation 1 without re-evaluating existing trials.
    base_study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    base_study.optimize(_sphere, n_trials=8)
    existing_params = [dict(tr.params) for tr in base_study.trials]

    warm_sampler = GarsSampler(algorithm="ga", n_pop=6, seed=99)
    base_study.sampler = warm_sampler
    base_study.optimize(_sphere, n_trials=2)
    assert warm_sampler._runtime is not None
    assert warm_sampler._runtime.gen_id == 1
    assert dict(base_study.trials[8].params) not in existing_params


def test_parallel_overflow_falls_back_to_independent_without_duplicates() -> None:
    space: dict[str, BaseDistribution] = {
        "x": FloatDistribution(-10.0, 10.0),
        "y": FloatDistribution(-10.0, 10.0),
    }
    sampler = GarsSampler(search_space=space, algorithm="cmaes", n_pop=4, seed=123)
    study = optuna.create_study(sampler=sampler)

    asked = [study.ask(fixed_distributions=space) for _ in range(10)]
    coords = [(tr.params["x"], tr.params["y"]) for tr in asked]
    assert len(set(coords)) == 10
    for tr in asked:
        study.tell(tr, tr.params["x"] ** 2 + tr.params["y"] ** 2)


def test_stepped_float_and_log_int_boundary_bins_unbiased() -> None:
    space: dict[str, BaseDistribution] = {
        "s": FloatDistribution(0.0, 1.0, step=0.5),
        "li": IntDistribution(1, 4, log=True),
    }
    # Sample Generation 0 across many seeds to verify uniform boundary coverage on {0.0, 0.5, 1.0}
    counts = {0.0: 0, 0.5: 0, 1.0: 0}
    li_seen: set[int] = set()
    for seed in range(60):
        sampler = GarsSampler(search_space=space, algorithm="ga", n_pop=12, seed=seed)
        study = optuna.create_study(sampler=sampler)
        for _ in range(12):
            tr = study.ask(fixed_distributions=space)
            counts[float(tr.params["s"])] += 1
            li_seen.add(int(tr.params["li"]))

    total = sum(counts.values())
    for val, cnt in counts.items():
        frac = cnt / total
        assert 0.27 <= frac <= 0.39, f"Boundary bias on step value {val}: {frac:.3f}"
    assert li_seen == {1, 2, 3, 4}


def test_custom_independent_sampler_and_stalled_running_trial_inference() -> None:
    ind_calls = {"sample": 0, "after": 0, "reseed": 0}

    class TrackingIndependent(optuna.samplers.RandomSampler):
        def sample_independent(
            self,
            study: optuna.Study,
            trial: optuna.trial.FrozenTrial,
            param_name: str,
            param_distribution: BaseDistribution,
        ) -> Any:
            ind_calls["sample"] += 1
            return super().sample_independent(study, trial, param_name, param_distribution)

        def after_trial(
            self,
            study: optuna.Study,
            trial: optuna.trial.FrozenTrial,
            state: TrialState,
            values: Any,
        ) -> None:
            ind_calls["after"] += 1
            super().after_trial(study, trial, state, values)

        def reseed_rng(self) -> None:
            ind_calls["reseed"] += 1
            super().reseed_rng()

    sampler = GarsSampler(
        n_pop=4,
        independent_sampler=TrackingIndependent(seed=0),
        warn_independent_sampling=True,
        seed=0,
    )
    study = optuna.create_study(sampler=sampler)

    # Create a permanently RUNNING trial at index 0 to simulate a crashed worker,
    # then complete trials after it and verify infer_relative_search_space does not stall.
    stalled = study.ask({"x": FloatDistribution(-2.0, 2.0), "y": FloatDistribution(-2.0, 2.0)})
    assert study.trials[stalled.number].state == TrialState.RUNNING

    def cond_obj(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2.0, 2.0)
        y = trial.suggest_float("y", -2.0, 2.0)
        extra = trial.suggest_float("cond", 0.0, 1.0) if trial.number % 2 == 0 else 0.0
        return x * x + y * y + extra

    study.optimize(cond_obj, n_trials=8)
    assert sampler._runtime is not None
    assert ind_calls["sample"] >= 3
    assert ind_calls["after"] >= 8
    sampler.reseed_rng()
    assert ind_calls["reseed"] == 1


def test_nan_and_pruned_constraints_handling() -> None:
    study_fn = optuna.create_study(
        sampler=GarsSampler(
            n_pop=4,
            constraints_func=lambda _tr: [0.0, math.nan],
            seed=0,
        )
    )
    with pytest.raises(ValueError, match="Constraint values cannot be NaN"):
        study_fn.optimize(lambda t: t.suggest_float("x", -1.0, 1.0) ** 2, n_trials=2)
    # Match Optuna's _process_constraints_after_trial: None written on NaN failure
    assert study_fn.trials[0].system_attrs.get("constraints") is None

    # Pruned trials still persist constraints_func output to system_attrs["constraints"]
    study_pruned = optuna.create_study(
        sampler=GarsSampler(
            n_pop=4,
            constraints_func=lambda tr: [float(tr.params["x"]) - 0.5],
            seed=0,
        )
    )

    def prune_obj(trial: optuna.Trial) -> float:
        _ = trial.suggest_float("x", 0.0, 2.0)
        raise optuna.TrialPruned

    study_pruned.optimize(prune_obj, n_trials=1)
    assert study_pruned.trials[0].state == TrialState.PRUNED
    assert isinstance(study_pruned.trials[0].system_attrs.get("constraints"), tuple)

    def bad_sys_attr_obj(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1.0, 1.0)
        trial.study._storage.set_trial_system_attr(trial._trial_id, "constraints", [math.nan])
        return x * x

    study_sys = optuna.create_study(sampler=GarsSampler(n_pop=4, seed=0))
    with pytest.raises(ValueError, match="Constraint values cannot be NaN"):
        study_sys.optimize(bad_sys_attr_obj, n_trials=2)

    if hasattr(optuna.Trial, "set_constraint"):

        def bad_v5_obj(trial: optuna.Trial) -> float:
            x = trial.suggest_float("x", -1.0, 1.0)
            trial.set_constraint("c0", math.nan)
            return x * x

        study_v5 = optuna.create_study(sampler=GarsSampler(n_pop=4, seed=0))
        with pytest.raises(ValueError, match="NaN"):
            study_v5.optimize(bad_v5_obj, n_trials=2)


def test_pickle_mid_study_and_multithreaded_n_jobs() -> None:
    sampler = GarsSampler(algorithm="cmaes", n_pop=6, seed=42)
    study = optuna.create_study(sampler=sampler)
    study.optimize(_sphere, n_trials=10)
    assert sampler._runtime is not None

    restored = pickle.loads(pickle.dumps(sampler))
    study.sampler = restored
    study.optimize(_sphere, n_trials=14)
    assert len(study.trials) == 24

    mt_study = optuna.create_study(sampler=GarsSampler(algorithm="cmaes", n_pop=8, seed=7))
    mt_study.optimize(_sphere, n_trials=40, n_jobs=4)
    assert len(mt_study.trials) == 40


def test_multi_study_isolation_enqueue_trial_and_single_dist_cmaes() -> None:
    shared = GarsSampler(algorithm="cmaes", n_pop=6, seed=0)
    s1 = optuna.create_study(sampler=shared)
    s1.optimize(_sphere, n_trials=5)
    rt1 = shared._runtime
    assert rt1 is not None

    s2 = optuna.create_study(sampler=shared)
    s2.enqueue_trial({"x0": 1.0})
    s2.optimize(_sphere, n_trials=10)
    assert shared._runtime is not None
    assert shared._runtime is not rt1
    assert s2.trials[0].params["x0"] == 1.0

    # Constant 1-value distributions should not downgrade ContinuousAskTell (CMA-ES) to MixedGA
    cma_sampler = GarsSampler(algorithm="cmaes", seed=12)
    s_const = optuna.create_study(sampler=cma_sampler)

    def sphere_with_constants(trial: optuna.Trial) -> float:
        cf = trial.suggest_float("const_f", 1.5, 1.5)
        ci = trial.suggest_int("const_i", 3, 3)
        cc = trial.suggest_categorical("const_c", ["fixed"])
        assert cf == 1.5 and ci == 3 and cc == "fixed"
        return _sphere(trial)

    s_const.optimize(sphere_with_constants, n_trials=40)
    assert cma_sampler._runtime is not None
    assert type(cma_sampler._runtime.engine).__name__ == "ContinuousAskTell"


def test_continuous_algorithms_and_beats_random() -> None:
    for kwargs in (
        {"algorithm": "cmaes"},
        {"algorithm": "sep-cmaes"},
        {"algorithm": "pso", "pso_topology": "lbest", "n_pop": 12},
        {"algorithm": "ga", "crossover": "sbx", "mutation": "polynomial", "n_pop": 12},
        {"algorithm": "ga", "crossover": "blx_alpha", "n_pop": 12},
        {"algorithm": "ga", "crossover": "de", "n_pop": 12},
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
        study.optimize(zdt_like, n_trials=50)
        assert len(study.best_trials) >= 2

    # Discrete and mixed multi-objective
    space_d: dict[str, BaseDistribution] = {
        "a": IntDistribution(0, 4),
        "c": CategoricalDistribution(["u", "v"]),
    }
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
