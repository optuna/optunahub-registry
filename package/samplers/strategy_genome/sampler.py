"""Steady-state genetic algorithm sampler from strategy-genome.

Copied from the ``strategy_genome.optuna`` module of strategy-genome 0.1.0
(https://github.com/Mattbusel/strategy-genome, MIT), so it runs without
installing that package.

How it samples:

* Until ``population_size`` trials have completed, parameters come from the
  ``independent_sampler`` (``RandomSampler`` by default).
* After that, each new trial is the child of two parents picked by
  tournament from the best ``population_size`` completed trials ("elite
  pool"): simulated binary crossover (SBX) on numeric parameters, uniform
  crossover on categorical ones, then polynomial mutation. Multi-objective
  studies rank the pool with non-dominated sorting and crowding distance
  (NSGA-II style).
* Steady-state (no generation barrier) means it works with parallel and
  batched ``ask()`` workflows: every child is bred from whatever has
  finished so far.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
from typing import Any

from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.samplers import RandomSampler
from optuna.search_space import IntersectionSearchSpace
from optuna.study import Study
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

from ._genome import Chromosome
from ._genome import ParamRange
from ._genome import ParamType
from ._genome import polynomial_mutation
from ._genome import simulated_binary_crossover


def _to_param_range(name: str, dist: BaseDistribution) -> ParamRange:
    """Map an Optuna distribution to a ``ParamRange``."""
    if isinstance(dist, FloatDistribution):
        if dist.log:
            return ParamRange(name, ParamType.LOG_SCALE, dist.low, dist.high)
        return ParamRange(name, ParamType.CONTINUOUS, dist.low, dist.high, step=dist.step)
    if isinstance(dist, IntDistribution):
        if dist.log:
            return ParamRange(name, ParamType.LOG_SCALE, float(dist.low), float(dist.high))
        step = None if dist.step == 1 else dist.step
        return ParamRange(name, ParamType.INTEGER, dist.low, dist.high, step=step)
    if isinstance(dist, CategoricalDistribution):
        return ParamRange(name, ParamType.CATEGORICAL, choices=list(dist.choices))
    raise TypeError(f"unsupported distribution for {name}: {dist!r}")


def _finalize(dist: BaseDistribution, value: Any) -> Any:
    """Snap a decoded value onto the distribution's grid and bounds."""
    if isinstance(dist, CategoricalDistribution):
        return value
    if isinstance(dist, IntDistribution):
        v = int(round(value))
        if dist.step != 1 and not dist.log:
            v = dist.low + int(round((v - dist.low) / dist.step)) * dist.step
            while v > dist.high:
                v -= dist.step
        return max(dist.low, min(dist.high, v))
    f = float(value)
    if dist.step is not None:
        k = round((f - dist.low) / dist.step)
        f = dist.low + k * dist.step
        if f > dist.high:
            f -= dist.step
    return max(dist.low, min(dist.high, f))


def _signs(study: Study) -> list[float]:
    return [1.0 if d == StudyDirection.MAXIMIZE else -1.0 for d in study.directions]


def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    better = False
    for x, y in zip(a, b):
        if x < y:
            return False
        if x > y:
            better = True
    return better


def _rank_pool(trials: list[FrozenTrial], signs: list[float], pool_size: int) -> list[FrozenTrial]:
    """Return up to ``pool_size`` trials, best first (higher is better after
    applying ``signs``). Multi-objective: NSGA-II front order + crowding."""
    scored = [(t, [s * v for s, v in zip(signs, t.values)]) for t in trials]
    if len(signs) == 1:
        scored.sort(key=lambda tv: (-tv[1][0], tv[0].number))
        return [t for t, _ in scored[:pool_size]]

    remaining = list(range(len(scored)))
    ordered: list[int] = []
    while remaining and len(ordered) < pool_size:
        front = [
            i
            for i in remaining
            if not any(_dominates(scored[j][1], scored[i][1]) for j in remaining if j != i)
        ]
        # crowding distance within the front
        dist = {i: 0.0 for i in front}
        for m in range(len(signs)):
            srt = sorted(front, key=lambda i: scored[i][1][m])
            lo, hi = scored[srt[0]][1][m], scored[srt[-1]][1][m]
            dist[srt[0]] = dist[srt[-1]] = math.inf
            if hi > lo:
                for k in range(1, len(srt) - 1):
                    gap = scored[srt[k + 1]][1][m] - scored[srt[k - 1]][1][m]
                    dist[srt[k]] += gap / (hi - lo)
        front.sort(key=lambda i: (-dist[i], scored[i][0].number))
        ordered.extend(front)
        fs = set(front)
        remaining = [i for i in remaining if i not in fs]
    return [scored[i][0] for i in ordered[:pool_size]]


class GeneticStrategySampler(BaseSampler):
    """Steady-state GA sampler for Optuna.

    Args:
        population_size: size of the random warm-up and of the elite pool
            parents are drawn from.
        crossover_prob: probability a child is produced by crossover
            (otherwise it is a mutated copy of one parent).
        mutation_prob: per-parameter mutation probability. Default
            ``1 / n_params``.
        sbx_eta: SBX distribution index (higher = children closer to parents).
        mutation_eta: polynomial-mutation distribution index.
        tournament_size: parents are the best of this many pool members.
        seed: makes sampling reproducible for a sequential study.
        independent_sampler: used during warm-up and for parameters outside
            the shared search space. Defaults to ``RandomSampler(seed)``.
    """

    def __init__(
        self,
        *,
        population_size: int = 50,
        crossover_prob: float = 0.9,
        mutation_prob: float | None = None,
        sbx_eta: float = 15.0,
        mutation_eta: float = 20.0,
        tournament_size: int = 3,
        seed: int | None = None,
        independent_sampler: BaseSampler | None = None,
    ) -> None:
        if population_size < 2:
            raise ValueError("population_size must be >= 2")
        if not 0.0 <= crossover_prob <= 1.0:
            raise ValueError("crossover_prob must be in [0, 1]")
        if mutation_prob is not None and not 0.0 <= mutation_prob <= 1.0:
            raise ValueError("mutation_prob must be in [0, 1]")
        if tournament_size < 1:
            raise ValueError("tournament_size must be >= 1")
        self.population_size = population_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.sbx_eta = sbx_eta
        self.mutation_eta = mutation_eta
        self.tournament_size = tournament_size
        self._seed = seed
        self._rng = random.Random(seed)
        self._independent = independent_sampler or RandomSampler(seed=seed)
        self._search_space = IntersectionSearchSpace()

    def reseed_rng(self) -> None:
        self._rng = random.Random()
        self._seed = None
        self._independent.reseed_rng()

    def infer_relative_search_space(
        self, study: Study, trial: FrozenTrial
    ) -> dict[str, BaseDistribution]:
        return {
            name: dist
            for name, dist in self._search_space.calculate(study).items()
            if not dist.single()
        }

    def sample_relative(
        self, study: Study, trial: FrozenTrial, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        if not search_space:
            return {}
        names = sorted(search_space)
        completed = [
            t
            for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.values is not None
            and all(n in t.params for n in names)
            and all(not (isinstance(v, float) and math.isnan(v)) for v in t.values)
        ]
        if len(completed) < self.population_size:
            return {}

        rng = (
            random.Random(self._seed * 1_000_003 + trial.number)
            if self._seed is not None
            else self._rng
        )
        pool = _rank_pool(completed, _signs(study), self.population_size)
        params = [_to_param_range(n, search_space[n]) for n in names]

        def chromosome(t: FrozenTrial) -> Chromosome:
            values = {n: t.params[n] for n in names}
            return Chromosome.from_dict(params, values, random.Random(rng.random()))

        def pick() -> FrozenTrial:
            idx = min(rng.randrange(len(pool)) for _ in range(self.tournament_size))
            return pool[idx]  # pool is ordered best-first

        p1 = pick()
        if rng.random() < self.crossover_prob and len(pool) > 1:
            p2 = pick()
            for _ in range(5):
                if p2.number != p1.number:
                    break
                p2 = pick()
            c1, c2 = chromosome(p1), chromosome(p2)
            child, other = simulated_binary_crossover(c1, c2, self.sbx_eta, rng)
            for i, prm in enumerate(params):
                if prm.param_type == ParamType.CATEGORICAL:
                    # SBX would treat categories as ordered; swap uniformly.
                    src = c1 if rng.random() < 0.5 else c2
                    child.genes[i].value = src.genes[i].value
                elif rng.random() < 0.5:
                    # SBX's first child always leans toward the smaller parent
                    # value; picking a child per gene removes that bias.
                    child.genes[i].value = other.genes[i].value
        else:
            child = chromosome(p1)

        pm = self.mutation_prob if self.mutation_prob is not None else 1.0 / len(params)
        child = polynomial_mutation(child, pm, self.mutation_eta, rng)

        return {n: _finalize(search_space[n], child[n]) for n in names}

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        return self._independent.sample_independent(study, trial, param_name, param_distribution)

    def before_trial(self, study: Study, trial: FrozenTrial) -> None:
        self._independent.before_trial(study, trial)

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        self._independent.after_trial(study, trial, state, values)
