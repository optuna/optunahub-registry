from __future__ import annotations

from typing import TYPE_CHECKING

from optuna.samplers import NSGAIISampler
from optuna.trial import TrialState


if TYPE_CHECKING:
    from optuna.study import Study
    from optuna.trial import FrozenTrial


class NSGAIIwITSampler(NSGAIISampler):
    """NSGA-II sampler that reuses completed trials in its initial population."""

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
