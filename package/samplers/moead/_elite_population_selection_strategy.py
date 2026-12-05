from __future__ import annotations

import numpy as np
from optuna import Study
from optuna.samplers.nsgaii._constraints_evaluation import _evaluate_penalty
from optuna.samplers.nsgaii._constraints_evaluation import _validate_constraints
from optuna.study import StudyDirection
from optuna.study._constrained_optimization import _is_constrained_optimization
from optuna.trial import FrozenTrial
from scipy.spatial import cKDTree
from scipy.stats import qmc

from ._scalar_aggregation_func import ScalarAggregationFunc


class MOEAdElitePopulationSelectionStrategy:
    def __init__(
        self,
        seed: int | None,
        population_size: int,
        n_neighbors: int,
        scalar_aggregation_func: ScalarAggregationFunc,
    ) -> None:
        self._seed = seed
        self._population_size = population_size
        self._n_neighbors = n_neighbors
        self._scalar_aggregation_func = scalar_aggregation_func
        self._decomposition: tuple[np.ndarray, dict[int, list[int]]] | None = None

    def __call__(
        self,
        study: Study,
        population: list[FrozenTrial],
        parent_population: list[FrozenTrial],
        *,
        warm_start: bool = False,
    ) -> list[FrozenTrial]:
        trials = population + parent_population
        _validate_constraints(trials, is_constrained=_is_constrained_optimization(trials))
        if not parent_population and not warm_start:
            return population[: self._population_size]

        self._update_reference_point(study.directions, trials)
        weight_vectors, neighborhoods = self._get_decomposition(len(study.directions))
        if warm_start:
            return self._select_initial_parents(population, weight_vectors)
        return self._update_neighboring_solutions(
            trials, len(population), weight_vectors, neighborhoods
        )

    def _select_initial_parents(
        self, population: list[FrozenTrial], weight_vectors: np.ndarray
    ) -> list[FrozenTrial]:
        violations = _evaluate_penalty(population)
        candidates = [population[i] for i in np.flatnonzero(violations == violations.min())]
        return [
            min(
                candidates,
                key=lambda trial: self._scalar_aggregation_func(
                    weight_vector, trial, self._reference_point, self._nadir_point
                ),
            )
            for weight_vector in weight_vectors
        ]

    def get_neighborhoods(self, n_objectives: int) -> dict[int, list[int]]:
        return self._get_decomposition(n_objectives)[1]

    def _get_decomposition(self, n_objectives: int) -> tuple[np.ndarray, dict[int, list[int]]]:
        if self._decomposition is None:
            weights = self._generate_weight_vectors(self._population_size, n_objectives)
            self._decomposition = weights, self._compute_neighborhoods(weights)
        return self._decomposition

    def _update_neighboring_solutions(
        self,
        trials: list[FrozenTrial],
        n_children: int,
        weight_vectors: np.ndarray,
        neighborhoods: dict[int, list[int]],
    ) -> list[FrozenTrial]:
        children_by_subproblem: list[list[int]] = [[] for _ in range(self._population_size)]
        for index, trial in enumerate(trials[:n_children]):
            children_by_subproblem[trial.number % self._population_size].append(index)

        violations = _evaluate_penalty(trials)
        elite_population: list[FrozenTrial] = []
        for subproblem, neighbors in neighborhoods.items():
            weight_vector = weight_vectors[subproblem]
            candidates = [n_children + subproblem]
            for neighbor in neighbors:
                candidates.extend(children_by_subproblem[neighbor])
                candidates.append(n_children + neighbor)
            selected = min(
                candidates,
                key=lambda index: (
                    violations[index],
                    self._scalar_aggregation_func(
                        weight_vector, trials[index], self._reference_point, self._nadir_point
                    ),
                ),
            )
            elite_population.append(trials[selected])

        return elite_population

    def _update_reference_point(
        self, directions: list[StudyDirection], population: list[FrozenTrial]
    ) -> None:
        self._reference_point = []
        self._nadir_point = []  # using for normalize of subproblem objective values

        for i, direction in enumerate(directions):
            target_values = np.array([trial.values[i] for trial in population])
            if direction == StudyDirection.MINIMIZE:
                self._reference_point.append(np.min(target_values, axis=0))
                self._nadir_point.append(np.max(target_values, axis=0))
            else:
                self._reference_point.append(np.max(target_values, axis=0))
                self._nadir_point.append(np.min(target_values, axis=0))

    def _generate_weight_vectors(self, n_vector: int, n_objective: int) -> np.ndarray:
        if n_objective == 2:
            x = np.linspace(0, 1, n_vector)
            y = 1 - x
            return np.column_stack((x, y))

        # Direct Sobol sampling avoids the high-dimensional Lloyd tessellation.
        sampler = qmc.Sobol(d=n_objective, scramble=True, seed=self._seed)
        sample = sampler.random_base2(m=int(np.ceil(np.log2(n_vector))))[:n_vector]
        totals = sample.sum(axis=1, keepdims=True)
        return np.divide(
            sample, totals, out=np.full_like(sample, 1 / n_objective), where=totals > 0
        )

    def _compute_neighborhoods(self, weight_vectors: np.ndarray) -> dict[int, list[int]]:
        tree = cKDTree(weight_vectors)
        _, indices = tree.query(weight_vectors, k=np.arange(1, self._n_neighbors + 2))
        return {
            subproblem: [subproblem, *[i for i in row if i != subproblem][: self._n_neighbors]]
            for subproblem, row in enumerate(indices.tolist())
        }
