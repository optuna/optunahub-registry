from __future__ import annotations

from datetime import datetime
from datetime import timedelta
import pickle
from typing import Any

import numpy as np
import optuna
from optuna._gp import acqf as acqf_module
from optuna._gp import gp
from optuna._gp import prior
from optuna._gp import search_space as gp_search_space
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.trial import create_trial
from optuna.trial import TrialState
import optunahub
import pytest
import torch


_module = optunahub.load_local_module(package="samplers/cost_aware_gp", registry_root="package/")
CostAwareGPSampler = _module.CostAwareGPSampler
_sampler = _module.sampler


def _cost_from_user_attrs(trial: optuna.trial.FrozenTrial) -> float | None:
    return trial.user_attrs.get("cost")


def _objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", 0, 1)
    y = trial.suggest_float("y", 0, 1)
    trial.set_user_attr("cost", float(np.exp(4 * x)))
    return (x - 0.3) ** 2 + (y - 0.6) ** 2


def _add_trials(
    study: optuna.Study, costs: list[float], states: list[TrialState] | None = None
) -> None:
    states = states or [TrialState.COMPLETE] * len(costs)
    rng = np.random.RandomState(0)
    for cost, state in zip(costs, states):
        study.add_trial(
            create_trial(
                state=state,
                value=float(rng.rand()) if state == TrialState.COMPLETE else None,
                params={"x": float(rng.rand())},
                distributions={"x": FloatDistribution(0, 1)},
                user_attrs={"cost": cost},
            )
        )


@pytest.mark.parametrize("budget", [None, 100.0])
def test_optimize(budget: float | None) -> None:
    sampler = CostAwareGPSampler(budget=budget, cost_func=_cost_from_user_attrs, seed=0)
    study = optuna.create_study(sampler=sampler)
    study.optimize(_objective, n_trials=20)
    assert len(study.trials) == 20
    assert study.best_value < 0.05


def test_optimize_with_default_cost() -> None:
    study = optuna.create_study(sampler=CostAwareGPSampler(budget=60, seed=0))
    study.optimize(_objective, n_trials=13)
    assert all(t.state == TrialState.COMPLETE for t in study.trials)


def test_optimize_in_parallel() -> None:
    sampler = CostAwareGPSampler(budget=300, cost_func=_cost_from_user_attrs, seed=0)
    study = optuna.create_study(sampler=sampler)
    study.optimize(_objective, n_trials=24, n_jobs=4)
    assert all(t.state == TrialState.COMPLETE for t in study.trials)


def test_mixed_search_space() -> None:
    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 1e-3, 1, log=True)
        n = trial.suggest_int("n", 1, 64, log=True)
        c = trial.suggest_categorical("c", ["a", "b", "c"])
        trial.set_user_attr("cost", float(n))
        return x + 1 / n + (c != "b")

    sampler = CostAwareGPSampler(budget=500, cost_func=_cost_from_user_attrs, seed=0)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=18)
    assert len(study.trials) == 18


def test_multi_objective_and_constraints() -> None:
    def objective(trial: optuna.Trial) -> tuple[float, float]:
        x = trial.suggest_float("x", 0, 1)
        trial.set_user_attr("cost", 1 + x)
        return x**2, (x - 1) ** 2

    study = optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=CostAwareGPSampler(cost_func=_cost_from_user_attrs, seed=0),
    )
    study.optimize(objective, n_trials=13)
    assert len(study.trials) == 13

    with pytest.warns(FutureWarning) if _constraints_func_is_deprecated() else _no_op():
        sampler = CostAwareGPSampler(
            cost_func=_cost_from_user_attrs,
            seed=0,
            constraints_func=lambda t: (t.params["x"] - 0.5,),
        )
    study = optuna.create_study(sampler=sampler)
    study.optimize(_objective, n_trials=13)
    assert len(study.trials) == 13


def _constraints_func_is_deprecated() -> bool:
    return int(optuna.__version__.split(".")[0]) >= 5


class _no_op:
    def __enter__(self) -> None:
        pass

    def __exit__(self, *args: Any) -> None:
        pass


def test_reproducible_and_picklable() -> None:
    def run(sampler: Any) -> list[dict[str, Any]]:
        study = optuna.create_study(sampler=sampler)
        study.optimize(_objective, n_trials=14)
        return [t.params for t in study.trials]

    sampler = CostAwareGPSampler(budget=100, cost_func=_cost_from_user_attrs, seed=1)
    restored = pickle.loads(pickle.dumps(sampler))
    assert run(sampler) == run(restored)


def test_acquisition_is_log_ei_minus_scaled_log_cost() -> None:
    rng = np.random.RandomState(0)
    space = gp_search_space.SearchSpace(
        {"x": FloatDistribution(0, 1), "y": FloatDistribution(0, 1)}
    )
    X = rng.rand(12, 2)
    log_costs = 3 * X[:, 0] - 1

    def fit(values: np.ndarray) -> gp.GPRegressor:
        return gp.fit_kernel_params(
            X=X,
            Y=(values - values.mean()) / values.std(),
            is_categorical=space.is_categorical,
            log_prior=prior.default_log_prior,
            minimum_noise=prior.DEFAULT_MINIMUM_NOISE_VAR,
            deterministic_objective=True,
        )

    logei = acqf_module.LogEI(gpr=fit(np.sin(5 * X[:, 0])), search_space=space, threshold=1.0)
    model = _sampler._LogCostModel(fit(log_costs), log_costs.mean(), log_costs.std())
    acqf = _sampler._CostCooledAcquisitionFunc(logei, model, alpha=0.4)

    X_test = rng.rand(50, 2)
    # The cost GP is fitted on noiseless linear log costs, so it recovers them closely.
    true_penalty = 0.4 * (3 * X_test[:, 0] - 1)
    penalty = logei.eval_acqf_no_grad(X_test) - acqf.eval_acqf_no_grad(X_test)
    np.testing.assert_allclose(penalty, true_penalty, atol=0.4 * 0.05)
    assert torch.autograd.gradcheck(
        acqf.eval_acqf, torch.from_numpy(X_test[:3]).requires_grad_(True)
    )


def test_alpha_schedule() -> None:
    sampler = CostAwareGPSampler(
        budget=160, cost_func=_cost_from_user_attrs, n_startup_trials=3, seed=0
    )
    study = optuna.create_study(sampler=sampler)
    _add_trials(study, [5, 5, 5])
    # There are enough trials, but less than 1/8 of the budget has been spent.
    assert sampler._get_alpha(study) is None
    _add_trials(study, [25])
    assert sampler._get_alpha(study) == 1.0
    _add_trials(study, [30])
    assert sampler._get_alpha(study) == pytest.approx(90 / 120)
    # Pruned and failed trials consume the budget too.
    _add_trials(study, [15, 15], [TrialState.PRUNED, TrialState.FAIL])
    assert sampler._get_alpha(study) == pytest.approx(60 / 120)
    _add_trials(study, [1000])
    assert sampler._get_alpha(study) == 0.0


def test_alpha_without_budget() -> None:
    sampler = CostAwareGPSampler(cost_func=_cost_from_user_attrs, n_startup_trials=2, seed=0)
    study = optuna.create_study(sampler=sampler)
    _add_trials(study, [1], [TrialState.PRUNED])
    _add_trials(study, [1])
    assert sampler._get_alpha(study) is None
    _add_trials(study, [1])
    assert sampler._get_alpha(study) == 1.0
    _add_trials(study, [1000])
    assert sampler._get_alpha(study) == 1.0


def test_alpha_is_zero_when_initial_design_exceeds_budget() -> None:
    sampler = CostAwareGPSampler(
        budget=10, cost_func=_cost_from_user_attrs, n_startup_trials=2, seed=0
    )
    study = optuna.create_study(sampler=sampler)
    _add_trials(study, [10, 10, 10])
    assert sampler._get_alpha(study) == 0.0


def test_same_as_gp_sampler_after_budget_is_exhausted() -> None:
    def suggest(sampler: optuna.samplers.BaseSampler) -> float:
        study = optuna.create_study(sampler=sampler)
        _add_trials(study, [1.0 * i for i in range(1, 13)])
        return study.ask({"x": FloatDistribution(0, 1)}).params["x"]

    sampler = CostAwareGPSampler(budget=5, cost_func=_cost_from_user_attrs, seed=0)
    assert suggest(sampler) == suggest(optuna.samplers.GPSampler(seed=0))


@pytest.mark.parametrize("cost", [None, 2.0])
def test_unknown_or_constant_cost_falls_back_to_gp_sampler(cost: float | None) -> None:
    def suggest(sampler: optuna.samplers.BaseSampler) -> float:
        study = optuna.create_study(sampler=sampler)
        _add_trials(study, [1.0] * 12)
        return study.ask({"x": FloatDistribution(0, 1)}).params["x"]

    sampler = CostAwareGPSampler(cost_func=lambda _: cost, seed=0)
    assert suggest(sampler) == suggest(optuna.samplers.GPSampler(seed=0))


@pytest.mark.parametrize("cost", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_cost(cost: float) -> None:
    study = optuna.create_study(sampler=CostAwareGPSampler(cost_func=lambda _: cost, seed=0))
    _add_trials(study, [1.0] * 12)
    with pytest.raises(ValueError, match="positive and finite"):
        study.ask({"x": FloatDistribution(0, 1)})


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_invalid_budget(budget: float) -> None:
    with pytest.raises(ValueError, match="budget"):
        CostAwareGPSampler(budget=budget)


def test_default_cost_is_duration() -> None:
    start = datetime(2026, 1, 1)
    trial = create_trial(value=0.0)
    trial.datetime_start = start
    trial.datetime_complete = start + timedelta(minutes=2)
    assert _sampler._get_duration_in_seconds(trial) == 120
    trial.datetime_complete = start
    assert _sampler._get_duration_in_seconds(trial) is None


def test_select_cheap_and_distant_matches_naive_algorithm() -> None:
    rng = np.random.RandomState(0)
    for n in (1, 2, 3, 10, 51):
        log_costs, distances = rng.randn(n), rng.rand(n)
        alive = list(range(n))
        while len(alive) > 1:
            alive.remove(max(alive, key=lambda i: log_costs[i]))
            if len(alive) > 1:
                alive.remove(min(alive, key=lambda i: distances[i]))
        assert _sampler._select_cheap_and_distant(log_costs, distances) == alive[0]


def test_initial_design_is_cheaper_than_random() -> None:
    def total_cost(sampler: optuna.samplers.BaseSampler) -> float:
        study = optuna.create_study(sampler=sampler)
        study.optimize(_objective, n_trials=10)
        return sum(t.user_attrs["cost"] for t in study.trials)

    cost_aware = [
        total_cost(CostAwareGPSampler(cost_func=_cost_from_user_attrs, seed=i)) for i in range(5)
    ]
    random = [total_cost(optuna.samplers.RandomSampler(seed=i)) for i in range(5)]
    assert np.mean(cost_aware) < 0.8 * np.mean(random)


def test_initial_design_with_categorical() -> None:
    sampler = CostAwareGPSampler(cost_func=_cost_from_user_attrs, seed=0)
    study = optuna.create_study(sampler=sampler)
    dists: dict[str, Any] = {"c": CategoricalDistribution(["a", "b", "c", "d"])}
    for _ in range(6):
        trial = study.ask(dists)
        trial.set_user_attr("cost", 1.0 + 0.01 * trial.number)
        study.tell(trial, float(trial.number))
    # The distance term prevents repeating the same choice while others are unexplored.
    assert len({t.params["c"] for t in study.trials}) == 4
