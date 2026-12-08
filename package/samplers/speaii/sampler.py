from __future__ import annotations

from typing import TYPE_CHECKING

from optuna.samplers import NSGAIISampler
from optuna.samplers.nsgaii import UniformCrossover
from optuna.trial import TrialState

from ._elite_population_selection_strategy import SPEAIIElitePopulationSelectionStrategy


if TYPE_CHECKING:
    from optuna.samplers.nsgaii import BaseCrossover
    from optuna.samplers.nsgaii import BaseMutation
    from optuna.study import Study
    from optuna.trial import FrozenTrial


class SPEAIISampler(NSGAIISampler):
    """SPEA-II sampler with warm-start support."""

    def __init__(
        self,
        *,
        population_size: int = 50,
        archive_size: int | None = None,
        mutation: BaseMutation | None = None,
        mutation_prob: float | None = None,
        crossover: BaseCrossover | None = None,
        crossover_prob: float = 0.9,
        seed: int | None = None,
    ) -> None:
        if archive_size is None:
            archive_size = population_size

        super().__init__(
            population_size=population_size,
            mutation=mutation,
            mutation_prob=mutation_prob,
            crossover=crossover,
            crossover_prob=crossover_prob,
            seed=seed,
            elite_population_selection_strategy=SPEAIIElitePopulationSelectionStrategy(
                population_size=population_size, archive_size=archive_size
            ),
        )
        n_parents = UniformCrossover.n_parents if crossover is None else crossover.n_parents
        if archive_size < n_parents:
            raise ValueError(
                "`archive_size` must be greater than or equal to `crossover.n_parents`."
            )

    def get_trial_generation(self, study: Study, trial: FrozenTrial) -> int:
        generation_key = self._get_generation_key()
        generation = trial.system_attrs.get(generation_key)
        if generation is not None:
            return generation

        population_size = self.population_size
        assert population_size is not None
        if self._cached_generation == 0:
            trials = self._sync_generation_cache(study)
            # Optuna tracks tagged trials. Include untagged completed trials at startup.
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
