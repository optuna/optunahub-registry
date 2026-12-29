"""Cost-aware Gaussian process sampler with cost cooling.

Implements the cost-effective initial design and the cost-cooled expected improvement of
Lee, Perrone, Archambeau & Seeger, "Cost-aware Bayesian Optimization", 2020
(https://arxiv.org/abs/2003.10870), on top of Optuna's built-in ``GPSampler``.
"""

from __future__ import annotations

from contextvars import ContextVar
import math
from typing import Any
from typing import TYPE_CHECKING

import numpy as np
import optuna
from optuna.samplers import GPSampler
from optuna.samplers._gp.sampler import _get_params
from optuna.trial import TrialState


if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    import optuna._gp.acqf as acqf_module
    import optuna._gp.gp as gp
    import optuna._gp.search_space as gp_search_space
    from optuna.distributions import BaseDistribution
    from optuna.study import Study
    from optuna.trial import FrozenTrial
    import torch
else:
    from optuna._imports import _LazyImport

    torch = _LazyImport("torch")
    gp_search_space = _LazyImport("optuna._gp.search_space")
    gp = _LazyImport("optuna._gp.gp")
    acqf_module = _LazyImport("optuna._gp.acqf")


__all__ = ["CostAwareGPSampler"]


_N_INITIAL_DESIGN_CANDIDATES = 512
# The fraction of the budget reserved for the initial design, which is the paper's default.
_INITIAL_DESIGN_BUDGET_RATIO = 1 / 8


class _LogCostModel:
    """Gaussian process on the log cost, so that the predicted cost is always positive."""

    def __init__(self, gpr: gp.GPRegressor, mean: float, std: float) -> None:
        self._gpr = gpr
        self._mean = mean
        self._std = std

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        standardized_mean, _ = self._gpr.posterior(x)
        return standardized_mean * self._std + self._mean


class _CostCooledAcquisitionFunc(acqf_module.BaseAcquisitionFunc):
    """``log(acqf(x) / cost(x)**alpha)`` for a log-scale acquisition function."""

    def __init__(
        self,
        acqf: acqf_module.BaseAcquisitionFunc,
        log_cost_model: _LogCostModel,
        alpha: float,
    ) -> None:
        self._acqf = acqf
        self._log_cost_model = log_cost_model
        self._alpha = alpha
        super().__init__(acqf.length_scales, acqf.search_space)

    def eval_acqf(self, x: torch.Tensor) -> torch.Tensor:
        return self._acqf.eval_acqf(x) - self._alpha * self._log_cost_model.predict(x)


# ``GPSampler._optimize_acqf`` is the documented extension point, but it does not receive the
# study. A context variable hands over the cost term without storing it on the sampler, which
# is shared by all the threads when ``n_jobs > 1``.
_cost_term: ContextVar[tuple[_LogCostModel, float] | None] = ContextVar("cost_term", default=None)


def _get_duration_in_seconds(trial: FrozenTrial) -> float | None:
    # Trials registered by ``study.add_trial`` have no meaningful duration.
    if trial.duration is None or (seconds := trial.duration.total_seconds()) <= 0:
        return None
    return seconds


class CostAwareGPSampler(GPSampler):
    """Gaussian process sampler that takes the evaluation cost of each trial into account.

    Args:
        budget:
            Total cost to be spent on the study, in the unit of ``cost_func``, i.e. seconds by
            default. The influence of the cost decays to zero as the budget is consumed. If
            :obj:`None`, the cost is never discounted and the acquisition function is the
            expected improvement per unit cost.
        cost_func:
            Function returning the cost of a finished trial, or :obj:`None` if it is unknown.
            Costs must be positive. By default, the duration of the trial in seconds is used.
        seed: See :class:`~optuna.samplers.GPSampler`.
        independent_sampler: See :class:`~optuna.samplers.GPSampler`.
        n_startup_trials:
            Minimum number of completed trials in the cost-effective initial design. If
            ``budget`` is given, the initial design also lasts until 1/8 of it is spent.
        deterministic_objective: See :class:`~optuna.samplers.GPSampler`.
        constraints_func: See :class:`~optuna.samplers.GPSampler`.
        warn_independent_sampling: See :class:`~optuna.samplers.GPSampler`.
    """

    def __init__(
        self,
        *,
        budget: float | None = None,
        cost_func: Callable[[FrozenTrial], float | None] | None = None,
        seed: int | None = None,
        independent_sampler: optuna.samplers.BaseSampler | None = None,
        n_startup_trials: int = 10,
        deterministic_objective: bool = False,
        constraints_func: Callable[[FrozenTrial], Sequence[float]] | None = None,
        warn_independent_sampling: bool = True,
    ) -> None:
        if budget is not None and not (math.isfinite(budget) and budget > 0):
            raise ValueError(f"budget must be positive and finite, got {budget}.")
        super().__init__(
            seed=seed,
            independent_sampler=independent_sampler,
            n_startup_trials=n_startup_trials,
            deterministic_objective=deterministic_objective,
            constraints_func=constraints_func,
            warn_independent_sampling=warn_independent_sampling,
        )
        self._budget = budget
        self._cost_func = cost_func or _get_duration_in_seconds

    def _get_cost(self, trial: FrozenTrial) -> float | None:
        cost = self._cost_func(trial)
        if cost is None:
            return None
        cost = float(cost)
        if not (math.isfinite(cost) and cost > 0):
            raise ValueError(
                f"The cost must be positive and finite, got {cost} for trial {trial.number}. "
                "Return None from cost_func if the cost is unknown."
            )
        return cost

    def _fit_log_cost_model(
        self,
        trials: list[FrozenTrial],
        internal_search_space: gp_search_space.SearchSpace,
    ) -> _LogCostModel | None:
        costs = [self._get_cost(t) for t in trials]
        known = [(t, math.log(c)) for t, c in zip(trials, costs) if c is not None]
        if len(known) < 2:
            return None

        log_costs = np.array([log_cost for _, log_cost in known])
        mean, std = float(np.mean(log_costs)), float(np.std(log_costs))
        if std < 1e-10:
            return None

        gpr = gp.fit_kernel_params(
            X=internal_search_space.get_normalized_params([t for t, _ in known]),
            Y=(log_costs - mean) / std,
            is_categorical=internal_search_space.is_categorical,
            log_prior=self._log_prior,
            minimum_noise=self._minimum_noise,
            deterministic_objective=False,
        )
        return _LogCostModel(gpr, mean, std)

    def _get_alpha(self, study: Study) -> float | None:
        """Return the exponent of the cost, or :obj:`None` during the initial design.

        With a budget, this is ``(budget - spent) / (budget - spent_on_initial_design)``.
        """
        # Pruned and failed trials consume the budget as well.
        states = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)
        trials = study._get_trials(deepcopy=False, states=states, use_cache=False)
        n_completed = 0
        spent = 0.0
        spent_on_init: float | None = None
        for trial in sorted(trials, key=lambda t: t.number):
            n_completed += trial.state == TrialState.COMPLETE
            spent += self._get_cost(trial) or 0.0
            if (
                spent_on_init is None
                and n_completed >= max(self._n_startup_trials, 1)
                and (self._budget is None or spent >= _INITIAL_DESIGN_BUDGET_RATIO * self._budget)
            ):
                spent_on_init = spent

        if spent_on_init is None:
            return None
        if self._budget is None:
            return 1.0
        if spent >= self._budget:
            return 0.0
        return (self._budget - spent) / (self._budget - spent_on_init)

    def sample_relative(
        self, study: Study, trial: FrozenTrial, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        if search_space == {}:
            return {}
        if self._get_alpha(study) is not None:
            return super().sample_relative(study, trial, search_space)

        # Force CPU for the same reason as ``GPSampler.sample_relative``.
        with torch.device("cpu"):
            return self._sample_initial_design(study, search_space)

    def _sample_initial_design(
        self, study: Study, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        """Algorithm 1 of the paper: pick a point both cheap and far from the evaluated ones."""
        internal_search_space = gp_search_space.SearchSpace(search_space)
        completed_trials = study._get_trials(
            deepcopy=False, states=(TrialState.COMPLETE,), use_cache=False
        )
        log_cost_model = self._fit_log_cost_model(completed_trials, internal_search_space)
        if log_cost_model is None:
            return {}

        candidates = internal_search_space.sample_normalized_params(
            _N_INITIAL_DESIGN_CANDIDATES, self._rng.rng
        )
        with torch.no_grad():
            log_costs = log_cost_model.predict(torch.from_numpy(candidates)).numpy()

        running_trials = [
            t
            for t in study._get_trials(
                deepcopy=False, states=(TrialState.RUNNING,), use_cache=False
            )
            if search_space.keys() <= _get_params(t).keys()
        ]
        chosen_trials = completed_trials + running_trials
        chosen = internal_search_space.get_normalized_params(
            chosen_trials, [_get_params(t) for t in chosen_trials]
        )
        diffs = np.abs(candidates[:, np.newaxis, :] - chosen)
        is_categorical = internal_search_space.is_categorical
        diffs[..., is_categorical] = diffs[..., is_categorical] > 0
        distances = np.min(np.sum(diffs**2, axis=-1), axis=-1)

        index = _select_cheap_and_distant(log_costs, distances)
        return internal_search_space.get_unnormalized_param(candidates[index])

    def _sample_relative_impl(
        self,
        study: Study,
        completed_trials: list[FrozenTrial],
        running_trials: list[FrozenTrial],
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        alpha = self._get_alpha(study)
        log_cost_model = (
            self._fit_log_cost_model(completed_trials, gp_search_space.SearchSpace(search_space))
            if alpha
            else None
        )
        token = _cost_term.set((log_cost_model, alpha) if alpha and log_cost_model else None)
        try:
            return super()._sample_relative_impl(
                study, completed_trials, running_trials, search_space
            )
        finally:
            _cost_term.reset(token)

    def _optimize_acqf(
        self, acqf: acqf_module.BaseAcquisitionFunc, best_params: np.ndarray | None
    ) -> np.ndarray:
        if (cost_term := _cost_term.get()) is not None:
            acqf = _CostCooledAcquisitionFunc(acqf, *cost_term)
        return super()._optimize_acqf(acqf, best_params)


def _select_cheap_and_distant(log_costs: np.ndarray, distances: np.ndarray) -> int:
    """Alternately discard the most expensive and the closest candidate until one is left."""
    from_expensive = iter(np.argsort(-log_costs, kind="stable"))
    from_closest = iter(np.argsort(distances, kind="stable"))
    is_alive = np.ones(len(log_costs), dtype=bool)
    for i in range(len(log_costs) - 1):
        order = from_expensive if i % 2 == 0 else from_closest
        is_alive[next(j for j in order if is_alive[j])] = False
    return int(np.flatnonzero(is_alive)[0])
