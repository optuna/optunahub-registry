from __future__ import annotations

from typing import Any
from typing import TYPE_CHECKING

import numpy as np
from optuna._transform import _SearchSpaceTransform
from optuna.samplers.nsgaii import BaseMutation
from optuna.samplers.nsgaii._constraints_evaluation import _evaluate_penalty
from optuna.samplers.nsgaii._crossover import _is_contained
from optuna.samplers.nsgaii._crossover import _NUMERICAL_DISTRIBUTIONS
from optuna.samplers.nsgaii._crossover import _try_crossover
from optuna.samplers.nsgaii._mutation import perform_mutation


if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution
    from optuna.samplers._lazy_random_state import LazyRandomState
    from optuna.samplers.nsgaii import BaseCrossover
    from optuna.study import Study
    from optuna.trial import FrozenTrial


class MOEAdChildGenerationStrategy:
    """Generate offspring using a MOEA/D neighborhood and Optuna's operators."""

    def __init__(
        self,
        *,
        mutation: BaseMutation | None,
        mutation_prob: float | None,
        crossover: BaseCrossover,
        crossover_prob: float,
        rng: LazyRandomState,
    ) -> None:
        if not (mutation_prob is None or 0.0 <= mutation_prob <= 1.0):
            raise ValueError(
                "`mutation_prob` must be None or a float value within the range [0.0, 1.0]."
            )
        if not (0.0 <= crossover_prob <= 1.0):
            raise ValueError("`crossover_prob` must be a float value within the range [0.0, 1.0].")
        if mutation is not None and not isinstance(mutation, BaseMutation):
            raise ValueError(f"'{mutation}' is not a valid mutation.")

        self._crossover_prob = crossover_prob
        self._mutation_prob = mutation_prob
        self._mutation = mutation
        self._crossover = crossover
        self._rng = rng

    def __call__(
        self,
        study: Study,
        search_space: dict[str, BaseDistribution],
        parent_population: list[FrozenTrial],
        neighbor_indices: list[int],
    ) -> dict[str, Any]:
        rng = self._rng.rng
        if rng.rand() < self._crossover_prob:
            neighborhood = [parent_population[i] for i in neighbor_indices]
            child_params = self._cross_neighbors(study, search_space, neighborhood)
        else:
            violations = _evaluate_penalty(parent_population)
            candidates = np.flatnonzero(violations == violations.min())
            parent = parent_population[rng.choice(candidates)]
            child_params = {name: parent.params[name] for name in search_space}

        mutation_prob = self._mutation_prob
        if mutation_prob is None:
            mutation_prob = 1.0 / max(1, len(child_params))

        params = {}
        for name, value in child_params.items():
            if rng.rand() >= mutation_prob:
                params[name] = value
            elif self._mutation is not None:
                mutated = perform_mutation(self._mutation, rng, study, search_space[name], value)
                if mutated is not None:
                    params[name] = mutated
        return params

    def _cross_neighbors(
        self,
        study: Study,
        search_space: dict[str, BaseDistribution],
        neighborhood: list[FrozenTrial],
    ) -> dict[str, Any]:
        numerical_space: dict[str, BaseDistribution] = {}
        categorical_space = {}
        for name, distribution in search_space.items():
            if isinstance(distribution, _NUMERICAL_DISTRIBUTIONS):
                numerical_space[name] = distribution
            else:
                categorical_space[name] = distribution
        transform = _SearchSpaceTransform(numerical_space) if numerical_space else None
        violations = _evaluate_penalty(neighborhood)
        rng = self._rng.rng

        while True:
            parents = self._select_parents(neighborhood, violations)
            child_params = _try_crossover(
                parents,
                self._crossover,
                study,
                rng,
                swapping_prob=0.5,
                categorical_search_space=categorical_space,
                numerical_search_space=numerical_space,
                numerical_transform=transform,
            )
            if _is_contained(child_params, search_space):
                return child_params

    def _select_parents(
        self, neighborhood: list[FrozenTrial], violations: np.ndarray
    ) -> list[FrozenTrial]:
        rng = self._rng.rng
        n_parents = self._crossover.n_parents
        if np.all(violations == violations[0]):
            indices = rng.choice(len(neighborhood), n_parents, replace=False)
        else:
            shuffled = rng.permutation(len(neighborhood))
            # Break equal-violation ties randomly and randomize the order passed to crossover.
            by_violation = np.argsort(violations[shuffled], kind="stable")
            indices = shuffled[by_violation[:n_parents]]
            rng.shuffle(indices)
        # Several subproblems can hold the same trial, so sample neighborhood slots.
        return [neighborhood[i] for i in indices]
