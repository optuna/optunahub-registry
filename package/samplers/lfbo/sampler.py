"""Likelihood-free Bayesian optimization (LFBO) sampler.

Implements Song et al., "A General Recipe for Likelihood-free Bayesian Optimization",
ICML 2022. With ``utility="pi"`` it reduces to BORE (Tiao et al., ICML 2021).
"""

from __future__ import annotations

from typing import Any
from typing import TYPE_CHECKING

import numpy as np
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.study import StudyDirection
from optuna.trial import TrialState
import optunahub
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import has_fit_parameter


if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution
    from optuna.study import Study
    from optuna.trial import FrozenTrial
    from sklearn.base import ClassifierMixin


class _NumericalColumn:
    """Maps one numerical parameter to and from [0, 1]."""

    def __init__(self, distribution: FloatDistribution | IntDistribution) -> None:
        self._dist = distribution
        self._is_int = isinstance(distribution, IntDistribution)
        low, high = float(distribution.low), float(distribution.high)
        if distribution.step is not None and not distribution.log:
            # Each grid point owns an equally wide cell, so the two ends are not undersampled.
            half = 0.5 * distribution.step
            low, high = low - half, high + half
        elif self._is_int:
            low, high = low - 0.5, high + 0.5
        self._low = np.log(low) if distribution.log else low
        self._high = np.log(high) if distribution.log else high

    def encode(self, values: np.ndarray) -> np.ndarray:
        x = np.log(values) if self._dist.log else values
        return (x - self._low) / (self._high - self._low)

    def decode(self, unit: np.ndarray) -> np.ndarray:
        x = self._low + unit * (self._high - self._low)
        if self._dist.log:
            x = np.exp(x)
        low, high, step = self._dist.low, self._dist.high, self._dist.step
        if step is not None:
            x = low + np.round((x - low) / step) * step
        return np.clip(x, low, high)

    def to_external(self, value: float) -> float | int:
        return int(value) if self._is_int else float(value)


class _SearchSpaceEncoder:
    """Converts parameters to classifier features and draws candidates.

    A candidate is stored as one row of internal values: the parameter value itself for a
    numerical parameter and the choice index for a categorical one. Candidates are snapped to
    values that Optuna can suggest before they are scored, so the classifier never ranks a
    point that differs from the one that gets evaluated.
    """

    def __init__(self, search_space: dict[str, BaseDistribution]) -> None:
        self._space = search_space
        self._numerical = {
            i: _NumericalColumn(d)
            for i, d in enumerate(search_space.values())
            if isinstance(d, (FloatDistribution, IntDistribution))
        }
        self._n_choices = {
            i: len(d.choices)
            for i, d in enumerate(search_space.values())
            if isinstance(d, CategoricalDistribution)
        }

    def to_internal(self, params: dict[str, Any]) -> list[float]:
        return [d.to_internal_repr(params[name]) for name, d in self._space.items()]

    def to_params(self, row: np.ndarray) -> dict[str, Any]:
        params = {}
        for i, (name, dist) in enumerate(self._space.items()):
            if isinstance(dist, CategoricalDistribution):
                params[name] = dist.choices[int(row[i])]
            else:
                params[name] = self._numerical[i].to_external(row[i])
        return params

    def to_features(self, rows: np.ndarray) -> np.ndarray:
        """Scale numerical parameters to [0, 1] and one-hot encode categorical ones."""
        blocks = []
        for i in range(rows.shape[1]):
            if i in self._numerical:
                blocks.append(self._numerical[i].encode(rows[:, i])[:, None])
            else:
                blocks.append(np.eye(self._n_choices[i])[rows[:, i].astype(int)])
        return np.concatenate(blocks, axis=1)

    def sample(self, n: int, rng: np.random.RandomState) -> np.ndarray:
        rows = np.empty((n, len(self._space)))
        for i in range(rows.shape[1]):
            if i in self._numerical:
                rows[:, i] = self._numerical[i].decode(rng.uniform(size=n))
            else:
                rows[:, i] = rng.randint(self._n_choices[i], size=n)
        return rows


class LFBOSampler(optunahub.samplers.SimpleBaseSampler):
    """Sampler based on likelihood-free Bayesian optimization.

    Instead of modelling the objective, LFBO trains a classifier to separate good trials from
    all trials. If every good trial is weighted by how far it beats a threshold, the ratio
    ``C(x) / (1 - C(x))`` of the trained classifier is proportional to the expected
    improvement, so the most promising candidate is the one with the highest ``C(x)``.

    Args:
        search_space:
            The search space. If :obj:`None`, it is inferred from the completed trials.
        utility:
            ``"ei"`` weights each good trial by its improvement over the threshold (LFBO).
            ``"pi"`` weights all good trials equally (BORE).
        classifier:
            A scikit-learn classifier with ``predict_proba`` whose ``fit`` accepts
            ``sample_weight``. It is cloned before every fit. If :obj:`None`, a random forest
            is used.
        gamma:
            The fraction of completed trials that is treated as good. Must be in (0, 1).
        n_startup_trials:
            The number of completed trials to collect by random sampling before the
            classifier is used.
        n_candidates:
            The number of random candidates scored by the classifier in each trial.
        random_prob:
            The probability of suggesting a random candidate instead of the best one. The
            method in the paper corresponds to 0, but it can stay on a plateau forever if all
            the startup trials land there.
        constant_liar:
            If :obj:`True`, running trials are treated as not good, which keeps parallel
            workers from evaluating similar parameters.
        seed:
            Seed for the random number generator.
    """

    def __init__(
        self,
        search_space: dict[str, BaseDistribution] | None = None,
        *,
        utility: str = "ei",
        classifier: ClassifierMixin | None = None,
        gamma: float = 0.33,
        n_startup_trials: int = 10,
        n_candidates: int = 2048,
        random_prob: float = 0.1,
        constant_liar: bool = False,
        seed: int | None = None,
    ) -> None:
        if utility not in ("ei", "pi"):
            raise ValueError(f"`utility` must be 'ei' or 'pi', but got {utility!r}.")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"`gamma` must be in (0, 1), but got {gamma}.")
        if n_startup_trials < 1:
            raise ValueError(f"`n_startup_trials` must be positive, but got {n_startup_trials}.")
        if n_candidates < 1:
            raise ValueError(f"`n_candidates` must be positive, but got {n_candidates}.")
        if not 0.0 <= random_prob <= 1.0:
            raise ValueError(f"`random_prob` must be in [0, 1], but got {random_prob}.")
        if classifier is None:
            classifier = RandomForestClassifier(n_estimators=100, min_samples_leaf=2)
        if not hasattr(classifier, "predict_proba"):
            raise ValueError("`classifier` must implement `predict_proba`.")
        if not has_fit_parameter(classifier, "sample_weight"):
            raise ValueError("`classifier.fit` must accept `sample_weight`.")

        super().__init__(search_space, seed)
        self._utility = utility
        self._classifier = classifier
        self._gamma = gamma
        self._n_startup_trials = n_startup_trials
        self._n_candidates = n_candidates
        self._random_prob = random_prob
        self._constant_liar = constant_liar
        self._rng = np.random.RandomState(seed)

    def reseed_rng(self) -> None:
        super().reseed_rng()
        self._rng.seed()

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        self._raise_error_if_multi_objective(study)
        return super().sample_independent(study, trial, param_name, param_distribution)

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        self._raise_error_if_multi_objective(study)
        if not search_space:
            return {}

        def is_usable(t: FrozenTrial) -> bool:
            return all(
                name in t.params and dist._contains(dist.to_internal_repr(t.params[name]))
                for name, dist in search_space.items()
            )

        trials = study._get_trials(deepcopy=False, use_cache=True)
        completed = [t for t in trials if t.state == TrialState.COMPLETE and is_usable(t)]
        if len(completed) < self._n_startup_trials:
            return {}

        encoder = _SearchSpaceEncoder(search_space)
        observed = np.array([encoder.to_internal(t.params) for t in completed])
        losses = np.array([t.value for t in completed], dtype=float)
        if study.direction == StudyDirection.MAXIMIZE:
            losses = -losses

        running = np.empty((0, len(search_space)))
        if self._constant_liar:
            rows = [
                encoder.to_internal(t.params)
                for t in trials
                if t.state == TrialState.RUNNING and t.number != trial.number and is_usable(t)
            ]
            running = np.array(rows).reshape(-1, len(search_space))

        candidates = self._sample_candidates(encoder, np.concatenate([observed, running]))
        if self._rng.uniform() < self._random_prob:
            return encoder.to_params(candidates[0])

        good, weights = _compute_good_trials(losses, self._gamma, self._utility)
        scores = self._fit_and_score(
            encoder.to_features(observed[good]),
            weights,
            encoder.to_features(np.concatenate([observed, running])),
            encoder.to_features(candidates),
        )
        # Tree ensembles are piecewise constant, so many candidates can share the top score.
        best = self._rng.choice(np.flatnonzero(scores == scores.max()))
        return encoder.to_params(candidates[best])

    def _sample_candidates(self, encoder: _SearchSpaceEncoder, seen: np.ndarray) -> np.ndarray:
        candidates = encoder.sample(self._n_candidates, self._rng)
        # In a discrete space the classifier would otherwise propose the best trial again.
        seen_rows = {row.tobytes() for row in seen}
        is_new = np.array([row.tobytes() not in seen_rows for row in candidates])
        return candidates[is_new] if is_new.any() else candidates

    def _fit_and_score(
        self,
        good_features: np.ndarray,
        good_weights: np.ndarray,
        all_features: np.ndarray,
        candidate_features: np.ndarray,
    ) -> np.ndarray:
        # Eq. (7) of the paper: good trials appear twice, once with label 1 and their utility
        # as the weight, and once among all trials with label 0 and weight 1.
        features = np.concatenate([good_features, all_features])
        labels = np.concatenate([np.ones(len(good_features)), np.zeros(len(all_features))])
        # Scaling a class only rescales C / (1 - C), so both classes get the same total weight.
        weights = np.concatenate(
            [
                good_weights / good_weights.sum(),
                np.full(len(all_features), 1.0 / len(all_features)),
            ]
        )
        classifier = clone(self._classifier)
        if "random_state" in classifier.get_params():
            classifier.set_params(random_state=self._rng.randint(2**31 - 1))
        classifier.fit(features, labels.astype(int), sample_weight=weights * len(features) / 2)
        return classifier.predict_proba(candidate_features)[:, 1]


def _compute_good_trials(
    losses: np.ndarray, gamma: float, utility: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the indices and the weights of the good trials (losses are minimized)."""
    finite = losses[np.isfinite(losses)]
    if len(finite) == 0:
        return np.arange(len(losses)), np.ones(len(losses))
    losses = np.clip(losses, finite.min(), finite.max())

    threshold = np.quantile(losses, gamma)
    improvements = threshold - losses
    good = np.flatnonzero(improvements > 0)
    if len(good) == 0:
        # At least a fraction gamma of the trials is tied for the best value.
        good = np.flatnonzero(losses == losses.min())
        return good, np.ones(len(good))
    if utility == "pi":
        return good, np.ones(len(good))
    return good, improvements[good]
