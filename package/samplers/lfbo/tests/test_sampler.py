"""Tests for the LFBO sampler."""

from __future__ import annotations

from typing import Any
from typing import Callable

import numpy as np
import optuna
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.testing.pytest_samplers import BasicSamplerTestCase
from optuna.testing.pytest_samplers import RelativeSamplerTestCase
from optuna.testing.pytest_samplers import SingleOnlySamplerTestCase
import optunahub
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


_module = optunahub.load_local_module(package="samplers/lfbo", registry_root="package/")
LFBOSampler = _module.LFBOSampler
_compute_good_trials = _module.sampler._compute_good_trials
_SearchSpaceEncoder = _module.sampler._SearchSpaceEncoder

SPACE = {
    "float": FloatDistribution(-2.0, 3.0),
    "float_log": FloatDistribution(1e-5, 1.0, log=True),
    "float_step": FloatDistribution(0.0, 1.0, step=0.25),
    "int": IntDistribution(-3, 4),
    "int_log": IntDistribution(1, 100, log=True),
    "int_step": IntDistribution(2, 14, step=4),
    "cat": CategoricalDistribution(["a", "b", None]),
}


# ``n_startup_trials=1`` makes the generic tests reach the classifier.
class TestLFBOSampler(BasicSamplerTestCase, RelativeSamplerTestCase, SingleOnlySamplerTestCase):
    @pytest.fixture(params=["ei", "pi"])
    def sampler(self, request: pytest.FixtureRequest) -> Callable[[], BaseSampler]:
        return lambda: LFBOSampler(
            utility=request.param, n_startup_trials=1, n_candidates=64, seed=0
        )


def _mixed_objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -5, 5)
    n = trial.suggest_int("n", 1, 64, log=True)
    c = trial.suggest_categorical("c", ["a", "b", "c"])
    return x**2 + abs(n - 8) / 8 + (0.0 if c == "b" else 2.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"utility": "ucb"},
        {"gamma": 0.0},
        {"gamma": 1.0},
        {"n_startup_trials": 0},
        {"n_candidates": 0},
        {"random_prob": -0.1},
        {"classifier": KNeighborsClassifier()},
    ],
)
def test_invalid_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        LFBOSampler(**kwargs)


def test_good_trials_and_weights() -> None:
    losses = np.array([4.0, 0.0, 3.0, 1.0, 2.0])
    good, weights = _compute_good_trials(losses, 0.5, "ei")
    assert good.tolist() == [1, 3]
    assert weights.tolist() == [2.0, 1.0]
    good, weights = _compute_good_trials(losses, 0.5, "pi")
    assert good.tolist() == [1, 3]
    assert weights.tolist() == [1.0, 1.0]


def test_good_trials_with_ties_and_infinity() -> None:
    good, weights = _compute_good_trials(np.array([0.0, 0.0, 0.0, 5.0]), 0.33, "ei")
    assert good.tolist() == [0, 1, 2]
    assert weights.tolist() == [1.0, 1.0, 1.0]
    good, weights = _compute_good_trials(np.array([-np.inf, 1.0, 2.0, np.inf]), 0.5, "ei")
    assert np.isfinite(weights).all() and (weights > 0).all()
    good, weights = _compute_good_trials(np.array([np.inf, np.inf]), 0.5, "ei")
    assert len(good) == len(weights) == 2


@pytest.mark.parametrize("utility", ["ei", "pi"])
def test_classifier_ratio_is_proportional_to_utility(utility: str) -> None:
    # With one categorical parameter and an unrestricted tree, C / (1 - C) must equal the mean
    # utility observed for each choice, up to one constant (Corollary 3.5 of the paper).
    rng = np.random.RandomState(0)
    choice = rng.randint(3, size=300)
    losses = rng.normal(loc=choice, size=300)
    good, weights = _compute_good_trials(losses, 0.33, utility)
    one_hot = np.eye(3)
    sampler = LFBOSampler(utility=utility, classifier=DecisionTreeClassifier(), seed=0)
    p = sampler._fit_and_score(one_hot[choice[good]], weights, one_hot[choice], one_hot)

    threshold = np.quantile(losses, 0.33)
    gain = np.maximum(threshold - losses, 0.0)
    if utility == "pi":
        gain = (gain > 0).astype(float)
    expected = np.array([gain[choice == i].mean() for i in range(3)])
    ratio = p / (1 - p)
    np.testing.assert_allclose(ratio / ratio.sum(), expected / expected.sum(), rtol=1e-6)


def test_candidates_can_be_suggested_by_optuna() -> None:
    encoder = _SearchSpaceEncoder(SPACE)
    rows = encoder.sample(500, np.random.RandomState(0))
    features = encoder.to_features(rows)
    assert features.shape == (500, 6 + 3)
    assert features.min() >= 0.0 and features.max() <= 1.0
    for row in rows:
        params = encoder.to_params(row)
        for name, dist in SPACE.items():
            assert dist._contains(dist.to_internal_repr(params[name]))
        np.testing.assert_array_equal(encoder.to_internal(params), row)


def test_grid_points_are_sampled_evenly() -> None:
    encoder = _SearchSpaceEncoder({"i": IntDistribution(0, 3)})
    values = encoder.sample(40000, np.random.RandomState(0))[:, 0]
    np.testing.assert_allclose(np.bincount(values.astype(int)) / 40000, 0.25, atol=0.02)


@pytest.mark.parametrize("sign,direction", [(1, "minimize"), (-1, "maximize")])
def test_both_directions_find_the_optimum(sign: int, direction: str) -> None:
    study = optuna.create_study(direction=direction, sampler=LFBOSampler(seed=0))
    study.optimize(lambda t: sign * _mixed_objective(t), n_trials=50)
    assert study.best_params["c"] == "b"
    assert sign * study.best_value < 0.5


def test_same_seed_gives_same_trials() -> None:
    results = []
    for _ in range(2):
        study = optuna.create_study(sampler=LFBOSampler(seed=7))
        study.optimize(_mixed_objective, n_trials=15)
        results.append([t.params for t in study.trials])
    assert results[0] == results[1]


def test_no_repeats_until_a_discrete_space_is_exhausted() -> None:
    study = optuna.create_study(sampler=LFBOSampler(n_startup_trials=1, seed=0))
    study.optimize(lambda t: t.suggest_int("i", 0, 19), n_trials=20)
    assert len({t.params["i"] for t in study.trials}) == 20
    study.optimize(lambda t: t.suggest_int("i", 0, 19), n_trials=1)
    assert len(study.trials) == 21


def test_custom_classifier_is_not_modified() -> None:
    classifier = LogisticRegression()
    study = optuna.create_study(sampler=LFBOSampler(classifier=classifier, seed=0))
    study.optimize(_mixed_objective, n_trials=15)
    assert not hasattr(classifier, "coef_")


def test_constant_liar_avoids_running_trials() -> None:
    def suggest_two(constant_liar: bool) -> tuple[int, int]:
        sampler = LFBOSampler(
            constant_liar=constant_liar, random_prob=0.0, n_startup_trials=5, seed=0
        )
        study = optuna.create_study(sampler=sampler)
        for i in range(5):
            study.add_trial(
                optuna.create_trial(
                    params={"i": i}, distributions={"i": IntDistribution(0, 6)}, value=float(-i)
                )
            )
        first = study.ask().suggest_int("i", 0, 6)
        return first, study.ask().suggest_int("i", 0, 6)

    first, second = suggest_two(constant_liar=True)
    assert {first, second} == {5, 6}


def test_given_search_space_and_conditional_parameters() -> None:
    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0, 1)
        if x > 0.5:
            return x + trial.suggest_float("y", 0, 1)
        return x

    sampler = LFBOSampler({"x": FloatDistribution(0, 1)}, n_startup_trials=5, seed=0)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=20)
    assert study.best_value < 0.2


def test_pruned_and_failed_trials_are_ignored() -> None:
    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0, 1)
        if trial.number % 3 == 1:
            raise optuna.TrialPruned
        return float("nan") if trial.number % 3 == 2 else x

    study = optuna.create_study(sampler=LFBOSampler(n_startup_trials=2, seed=0))
    study.optimize(objective, n_trials=20)
    assert len(study.trials) == 20


def test_random_prob_escapes_from_a_plateau() -> None:
    def run(random_prob: float) -> float:
        sampler = LFBOSampler(random_prob=random_prob, n_startup_trials=5, seed=0)
        study = optuna.create_study(sampler=sampler)
        for i in range(5):
            # All the startup trials are tied on the plateau [0, 0.5) or worse.
            x = 0.1 * i
            study.add_trial(
                optuna.create_trial(
                    params={"x": x},
                    distributions={"x": FloatDistribution(0, 1)},
                    value=1.0 if i < 3 else 2.0,
                )
            )
        study.optimize(lambda t: 1.0 if t.suggest_float("x", 0, 1) < 0.5 else 0.0, n_trials=40)
        return study.best_value

    assert run(0.0) == 1.0
    assert run(0.1) == 0.0
