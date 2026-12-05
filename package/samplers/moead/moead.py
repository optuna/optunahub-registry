from __future__ import annotations

from typing import Any
from typing import TYPE_CHECKING

from optuna.samplers import BaseGASampler
from optuna.samplers import RandomSampler
from optuna.samplers._lazy_random_state import LazyRandomState
from optuna.samplers.nsgaii import BaseCrossover
from optuna.samplers.nsgaii import UniformCrossover
from optuna.search_space import IntersectionSearchSpace
from optuna.trial import TrialState

from ._child_generation_strategy import MOEAdChildGenerationStrategy
from ._elite_population_selection_strategy import MOEAdElitePopulationSelectionStrategy
from ._scalar_aggregation_func import ScalarAggregationFunc
from ._scalar_aggregation_func import tchebycheff


if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution
    from optuna.samplers.nsgaii import BaseMutation
    from optuna.study import Study
    from optuna.trial import FrozenTrial


class MOEADSampler(BaseGASampler):
    """Multi-objective sampler using MOEA/D with warm-start support."""

    def __init__(
        self,
        *,
        population_size: int = 100,
        n_neighbors: int | None = None,
        scalar_aggregation_func: ScalarAggregationFunc = tchebycheff,
        mutation: BaseMutation | None = None,
        mutation_prob: float | None = None,
        crossover: BaseCrossover | None = None,
        crossover_prob: float = 0.9,
        seed: int | None = None,
    ) -> None:
        """Multi-objective sampler using the MOEA/D algorithm.

        MOEA/D stands for "Multi-Objective Evolutionary Algorithm based on Decomposition.

        For more information about MOEA/D, please refer to the following paper:

        - `MOEA/D: A Multiobjective Evolutionary Algorithm Based on Decomposition<https://doi.org/10.1109/TEVC.2007.892759>`__

        Args:
            seed:
                Seed for random number generator.

            n_neighbors:
                The number of the weight vectors in the neighborhood of each weight vector.
                The neighborhood includes the subproblem itself in addition to these neighbors.

            scalar_aggregation_func:
                A callable taking a weight vector, a frozen trial, the ideal point, and the
                nadir point. Lower scores are preferred. The default is ``tchebycheff``.
                Pass ``weighted_sum`` or a callable created by ``pbi(theta=...)`` to use
                another built-in scalarization.

            population_size:
                Number of individuals (trials) in a generation.
                ``population_size`` must be greater than or equal to ``crossover.n_parents``.
                For :class:`~optuna.samplers.nsgaii.UNDXCrossover` and
                :class:`~optuna.samplers.nsgaii.SPXCrossover`, ``n_parents=3``, and for the other
                algorithms, ``n_parents=2``.

            mutation:
                Optuna mutation operator. If None, selected parameters are resampled independently.

            mutation_prob:
                Probability of mutating each parameter when creating a new individual.
                If :obj:`None` is specified, the value ``1.0 / len(parent_trial.params)`` is used
                where ``parent_trial`` is the parent trial of the target individual.

            crossover:
                Crossover to apply to numerical parameters. The default is
                ``UniformCrossover(swapping_prob=0.5)``. Categorical parameters use uniform
                crossover with a swap probability of ``0.5``.

            crossover_prob:
                Probability that a crossover (parameters swapping between parents) will occur
                when creating a new individual.

        """
        if population_size < 2:
            raise ValueError("`population_size` must be greater than or equal to 2.")
        if not callable(scalar_aggregation_func):
            raise ValueError("`scalar_aggregation_func` must be callable.")

        if crossover is None:
            crossover = UniformCrossover(swapping_prob=0.5)
        if not isinstance(crossover, BaseCrossover):
            raise ValueError(f"'{crossover}' is not a valid crossover.")
        if population_size < crossover.n_parents:
            raise ValueError(
                "`population_size` must be greater than or equal to `crossover.n_parents`."
            )
        if n_neighbors is None:
            n_neighbors = max(population_size // 10, crossover.n_parents - 1)
        if not 0 <= n_neighbors < population_size:
            raise ValueError("`n_neighbors` must be non-negative and less than `population_size`.")
        if crossover_prob > 0 and n_neighbors + 1 < crossover.n_parents:
            raise ValueError("`n_neighbors + 1` must be at least `crossover.n_parents`.")

        super().__init__(population_size=population_size)
        self._random_sampler = RandomSampler(seed=seed)
        self._rng = LazyRandomState(seed)
        self._search_space = IntersectionSearchSpace()

        self._elite_population_selection_strategy = MOEAdElitePopulationSelectionStrategy(
            seed=seed,
            population_size=population_size,
            n_neighbors=n_neighbors,
            scalar_aggregation_func=scalar_aggregation_func,
        )
        self._child_generation_strategy = MOEAdChildGenerationStrategy(
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
            mutation=mutation,
            crossover=crossover,
            rng=self._rng,
        )

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        generation = self.get_trial_generation(study, trial)
        if generation == 0:
            return {}

        parent_population = self.get_parent_population(study, generation)
        neighborhoods = self._elite_population_selection_strategy.get_neighborhoods(
            len(study.directions)
        )
        population_size = self.population_size
        assert population_size is not None
        neighbor_indices = neighborhoods[trial.number % population_size]
        return self._child_generation_strategy(
            study, search_space, parent_population, neighbor_indices
        )

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        # Following parameters are randomly sampled here.
        # 1. A parameter in the initial population/first generation.
        # 2. A parameter to mutate.
        # 3. A parameter excluded from the intersection search space.

        return self._random_sampler.sample_independent(
            study, trial, param_name, param_distribution
        )

    def reseed_rng(self) -> None:
        self._random_sampler.reseed_rng()
        self._rng.rng.seed()

    def infer_relative_search_space(
        self, study: Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
        search_space: dict[str, BaseDistribution] = {}
        for name, distribution in self._search_space.calculate(study).items():
            if distribution.single():
                # The `untransform` method of `optuna._transform._SearchSpaceTransform`
                # does not assume a single value,
                # so single value objects are not sampled with the `sample_relative` method,
                # but with the `sample_independent` method.
                continue
            search_space[name] = distribution
        return search_space

    def get_trial_generation(self, study: Study, trial: FrozenTrial) -> int:
        generation_key = self._get_generation_key()
        generation = trial.system_attrs.get(generation_key)
        if generation is not None:
            return generation

        population_size = self.population_size
        assert population_size is not None
        if self._cached_generation == 0:
            trials = self._sync_generation_cache(study)
            # Other samplers' completed trials can fill generation zero.
            if (
                self._cached_generation == 0
                and len(trials) >= population_size
                and len(self._get_initial_population(trials)) >= population_size
            ):
                study._storage.set_trial_system_attr(trial._trial_id, generation_key, 1)
                return 1

        return super().get_trial_generation(study, trial)

    def get_population(self, study: Study, generation: int) -> list[FrozenTrial]:
        if generation != 0:
            return super().get_population(study, generation)

        trials = study._get_trials(deepcopy=False, use_cache=True)
        return self._get_initial_population(trials)

    def _get_initial_population(self, trials: list[FrozenTrial]) -> list[FrozenTrial]:
        generation_key = self._get_generation_key()
        return [
            trial
            for trial in trials
            if trial.state == TrialState.COMPLETE
            and trial.system_attrs.get(generation_key, 0) == 0
        ]

    def select_parent(self, study: Study, generation: int) -> list[FrozenTrial]:
        population = self.get_population(study, generation - 1)
        previous_parents = self.get_parent_population(study, generation - 1)
        generation_key = self._get_generation_key()
        population_size = self.population_size
        assert population_size is not None
        warm_start = (
            generation == 1
            and len(population) >= population_size
            and any(generation_key not in trial.system_attrs for trial in population)
        )
        return self._elite_population_selection_strategy(
            study, population, previous_parents, warm_start=warm_start
        )

    def get_parent_population(self, study: Study, generation: int) -> list[FrozenTrial]:
        if generation == 0:
            return []

        cache_key = f"{self._get_parent_cache_key_prefix()}{generation}"
        attrs = study._storage.get_study_system_attrs(study._study_id)
        parent_ids = attrs.get(cache_key)
        if parent_ids is None:
            parents = self.select_parent(study, generation)
            if len(parents) == self.population_size:
                study._storage.set_study_system_attr(
                    study._study_id, cache_key, [trial._trial_id for trial in parents]
                )
            return parents

        trials = study._get_trials(deepcopy=False, use_cache=True)
        trials_by_id = {trial._trial_id: trial for trial in trials}
        # The order and multiplicity of trial IDs identify the MOEA/D weight slots.
        return [trials_by_id[trial_id] for trial_id in parent_ids]
