from __future__ import annotations

from typing import Literal
from typing import TYPE_CHECKING
import warnings

import numpy as np
import numpy.typing as npt
from optuna._hypervolume import compute_hypervolume
from optuna.samplers.nsgaii._constraints_evaluation import _validate_constraints
from optuna.samplers.nsgaii._elite_population_selection_strategy import _rank_population
from optuna.study import StudyDirection
from optuna.study._constrained_optimization import _is_constrained_optimization
from optuna.study._multi_objective import _is_pareto_front
from optuna.trial import FrozenTrial
from scipy.stats import qmc


if TYPE_CHECKING:
    from optuna.study import Study


class HypEElitePopulationSelectionStrategy:
    """HypE (Hypervolume Estimation Algorithm) Elite Population Selection Strategy.

    This implements the environmental selection strategy described in:
    Bader, J. and Zitzler, E. (2011). HypE: An Algorithm for Fast Hypervolume-Based
    Many-Objective Optimization. Evolutionary Computation, 19(1):45-76.
    """

    def __init__(
        self,
        *,
        population_size: int,
        n_samples: int,
        seed: int | None = None,
        hypervolume_method: Literal["auto", "exact", "estimation"] = "auto",
    ) -> None:
        """Initialize HypE elite selection strategy.

        Args:
            population_size: Size of the population.
            n_samples: Number of samples for hypervolume estimation.
            seed: Random seed for Sobol sequence generator.
            hypervolume_method: Method for hypervolume contribution calculation.
                If "auto", "exact" is used when the number of objectives
                is 3 or less, and "estimation" is used otherwise, following the
                original HypE paper.
                If "exact", exact hypervolume calculation is always used.
                If "estimation", Monte Carlo estimation is always used.
        """
        if population_size < 2:
            raise ValueError("`population_size` must be greater than or equal to 2.")

        if n_samples < 1:
            raise ValueError("`n_samples` must be greater than or equal to 1.")
        if (n_samples & (n_samples - 1)) != 0:
            warnings.warn(
                f"`n_samples` ({n_samples}) is not a power of 2. "
                "QMC's Sobol sequence works most effectively with powers of 2 (e.g., 1024, 2048, 4096). "
                "Consider using a power of 2 for better QMC performance.",
            )

        self._population_size = population_size
        self._n_samples = n_samples
        self._sobol_sampler: qmc.Sobol | None = None
        self._sobol_dimensions: int = 0
        self._seed = seed
        self._hypervolume_method = hypervolume_method

    def __call__(
        self,
        study: Study,
        population: list[FrozenTrial],
    ) -> list[FrozenTrial]:
        """Select elite population using HypE environmental selection.

        Args:
            study: Optuna study object.
            population: Current population of trials.

        Returns:
            Selected elite population.
        """
        is_constrained = _is_constrained_optimization(population)
        _validate_constraints(population, is_constrained=is_constrained)
        if len(population) <= self._population_size:
            return population
        population_per_rank = _rank_population(
            population, study.directions, is_constrained=is_constrained
        )

        elite_population: list[FrozenTrial] = []

        for individuals in population_per_rank:
            if len(elite_population) + len(individuals) <= self._population_size:
                elite_population.extend(individuals)
                if len(elite_population) == self._population_size:
                    break
            else:
                n_truncate = len(elite_population) + len(individuals) - self._population_size
                remaining_individuals = self._truncate_by_hypervolume_contributions(
                    study, individuals, n_truncate
                )
                elite_population.extend(remaining_individuals)
                break

        return elite_population

    def _truncate_by_hypervolume_contributions(
        self,
        study: Study,
        population: list[FrozenTrial],
        n_truncate: int,
    ) -> list[FrozenTrial]:
        """Truncate last non-fitting nondominated population by removing k individuals using hypervolume."""
        remaining_individuals = list(population)
        n_select = len(population) - n_truncate
        reference_point = self._calculate_reference_point(study, remaining_individuals)
        directions = study.directions
        use_exact = self._should_use_exact_hypervolume(len(directions))
        assume_pareto = False
        if use_exact and len(population) > 1:
            signs = [-1 if direction == StudyDirection.MAXIMIZE else 1 for direction in directions]
            values = np.array([trial.values for trial in population]) * signs
            ordered_values = values[values[:, 0].argsort()]
            # Distinct first coordinates give both Optuna paths the same order. Check the
            # objective front because constrained ranks can group dominated points together.
            # Both conditions still hold as individuals are removed from a verified front.
            assume_pareto = bool(
                np.all(ordered_values[:-1, 0] < ordered_values[1:, 0])
                and np.all(_is_pareto_front(ordered_values, assume_unique_lexsorted=True))
            )

        for _ in range(n_truncate):
            if len(remaining_individuals) <= 1:
                break

            if use_exact:
                fitness_values = self._compute_exact_hypervolume_contributions(
                    study, remaining_individuals, reference_point, assume_pareto=assume_pareto
                )
            else:
                fitness_values = self._estimate_hypervolume_contributions(
                    study, remaining_individuals, reference_point, n_select
                )

            # Remove individual with minimum fitness (minimum expected hypervolume loss)
            min_idx = np.argmin(fitness_values)
            remaining_individuals.pop(min_idx)

        return remaining_individuals

    def _should_use_exact_hypervolume(self, n_objectives: int) -> bool:
        if self._hypervolume_method == "auto":
            # Follow the original HypE paper: use exact for 3 or fewer objectives
            return n_objectives <= 3
        return self._hypervolume_method == "exact"

    def _calculate_reference_point(
        self, study: Study, population: list[FrozenTrial]
    ) -> npt.NDArray[np.float64]:
        """Calculate reference point for hypervolume calculation.

        The reference point is set to be slightly worse than the worst objective
        values in the population (by 10% of the range).
        """
        if not population:
            return np.array([])

        values = np.array([trial.values for trial in population])
        n_objectives = len(study.directions)
        reference_point = np.zeros(n_objectives)

        for i in range(n_objectives):
            max_val = np.max(values[:, i])
            min_val = np.min(values[:, i])
            if study.directions[i] == StudyDirection.MINIMIZE:
                reference_point[i] = max_val + 0.1 * (max_val - min_val)
            else:
                reference_point[i] = min_val - 0.1 * (max_val - min_val)

        return reference_point

    def _compute_exact_hypervolume_contributions(
        self,
        study: Study,
        population: list[FrozenTrial],
        reference_point: npt.NDArray[np.float64],
        *,
        assume_pareto: bool = False,
    ) -> npt.NDArray[np.float64]:
        """Compute exact hypervolume contributions for each individual."""
        n_population = len(population)
        values = np.array([trial.values for trial in population])

        # Normalize to minimization problem
        normalized_values = values.copy()
        normalized_ref = reference_point.copy()
        for i, direction in enumerate(study.directions):
            if direction == StudyDirection.MAXIMIZE:
                normalized_values[:, i] = -normalized_values[:, i]
                normalized_ref[i] = -normalized_ref[i]

        total_hypervolume = compute_hypervolume(
            normalized_values, normalized_ref, assume_pareto=assume_pareto
        )

        # Compute hypervolume contribution for each individual
        contributions = np.zeros(n_population)
        for i in range(n_population):
            remaining_values = np.concatenate(
                [normalized_values[:i], normalized_values[i + 1 :]], axis=0
            )
            if len(remaining_values) > 0:
                hv_without_i = compute_hypervolume(
                    remaining_values, normalized_ref, assume_pareto=assume_pareto
                )
            else:
                hv_without_i = 0.0

            contributions[i] = total_hypervolume - hv_without_i

        return contributions

    def _estimate_hypervolume_contributions(
        self,
        study: Study,
        population: list[FrozenTrial],
        reference_point: npt.NDArray[np.float64],
        fitness_param: int,
    ) -> npt.NDArray[np.float64]:
        """Estimate hypervolume contributions using Monte Carlo or Quasi-Monte Carlo sampling.

        This implements Algorithm 3 from the paper, estimating I_h^k(a, P, R)
        for each individual a in the population.
        """
        n_population = len(population)
        if n_population == 0:
            raise ValueError("Population must contain at least one trial.")

        values = np.array([trial.values for trial in population])

        # Normalize to minimization problem
        normalized_values = values.copy()
        normalized_ref = reference_point.copy()
        for i, direction in enumerate(study.directions):
            if direction == StudyDirection.MAXIMIZE:
                normalized_values[:, i] = -normalized_values[:, i]
                normalized_ref[i] = -normalized_ref[i]

        # determine sampling box S
        lower_bounds = np.min(normalized_values, axis=0)
        upper_bounds = normalized_ref
        box_volume = np.prod(upper_bounds - lower_bounds)
        if box_volume <= 0 or fitness_param <= 0:
            return np.ones(n_population)

        # Every sample with the same number of dominators contributes the same weight.
        counts = np.arange(1, min(fitness_param, n_population) + 1)
        previous_counts = counts[:-1]
        ratios = (fitness_param - previous_counts) / (n_population - previous_counts)
        alpha = np.concatenate(([1.0], np.cumprod(ratios)))
        weights = np.zeros(n_population + 1)
        weights[counts] = (alpha / counts) * (box_volume / self._n_samples)

        sampling_points = self._generate_sampling_points(lower_bounds, upper_bounds)
        hv_estimates = np.zeros(n_population)
        # Bound the sample-by-candidate comparison array for large fronts.
        batch_size = max(1, 1_000_000 // normalized_values.size)
        for start in range(0, len(sampling_points), batch_size):
            samples = sampling_points[start : start + batch_size]
            dominates = np.all(normalized_values[:, None, :] <= samples[None, :, :], axis=2)
            contributions = np.where(dominates, weights[dominates.sum(axis=0)], 0.0)
            # Continue summing in Sobol order to preserve floating-point tie breaking.
            contributions[:, 0] += hv_estimates
            np.cumsum(contributions, axis=1, out=contributions)
            hv_estimates[:] = contributions[:, -1]

        return hv_estimates

    def _generate_sampling_points(
        self,
        lower_bounds: npt.NDArray[np.float64],
        upper_bounds: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Generate sampling points using Sobol sequence for hypervolume estimation."""
        n_dimensions = len(lower_bounds)
        if self._sobol_sampler is None or self._sobol_dimensions != n_dimensions:
            self._sobol_sampler = qmc.Sobol(d=n_dimensions, scramble=True, seed=self._seed)
            self._sobol_dimensions = n_dimensions
        else:
            self._sobol_sampler.reset()
        samples_unit = self._sobol_sampler.random(n=self._n_samples)
        sampling_points = qmc.scale(samples_unit, lower_bounds, upper_bounds)

        return sampling_points
