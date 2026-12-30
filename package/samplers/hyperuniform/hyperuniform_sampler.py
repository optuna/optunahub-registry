"""Stealthy hyperuniform sampler for Optuna. Needs NumPy, SciPy, optuna and optunahub.

    space = {"lr": FloatDistribution(1e-5, 1e-1, log=True), "layers": IntDistribution(1, 8)}
    study = optuna.create_study(sampler=HyperuniformInitSampler(space, n_init=16))
    study.optimize(objective, n_trials=100)     # 16 hyperuniform trials, then 84 TPE trials

The pattern is made by collective coordinate minimisation (Lipiec et al 2026,
doi:10.1088/2632-2153/aeaf45): the points are moved until the structure factor S(k) vanishes
for every wave vector 0 < |k| <= K. Here chi = M / (d (N - 1)), where M counts independent
wave vectors, one of each +k, -k pair.

If you use this code, please cite Lipiec et al. (2026), doi:10.1088/2632-2153/aeaf45.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.samplers import TPESampler
from optunahub.samplers import SimpleBaseSampler
from scipy.optimize import minimize


_KEY = "hyperuniform:design"


def _half_ball(d: int, r2: int) -> np.ndarray:
    """Integer vectors with 0 < |n|^2 <= r2, one of each +n, -n pair."""
    m, out = math.isqrt(r2), []

    def grow(prefix: tuple[int, ...], left: int, started: bool) -> None:
        if len(prefix) == d:
            if started:
                out.append(prefix)
            return
        for a in range(-m if started else 0, m + 1):
            if a * a <= left:
                grow((*prefix, a), left - a * a, started or a > 0)

    grow((), r2, False)
    return np.array(out, dtype=float)


def _wave_vectors(d: int, n_points: int, chi: float) -> tuple[np.ndarray, float]:
    """Shell cutoff whose chi is closest to the target, below the order threshold."""
    dof, best, r2 = d * (n_points - 1), None, 1
    limit = 1 / 3 if d == 1 else 1 / 2
    if not 0 < chi < limit:
        raise ValueError(f"chi must be between 0 and {limit:.2f}, got {chi}")
    while True:
        k = _half_ball(d, r2)
        c = len(k) / dof
        if best is not None and c >= limit:
            return best
        if best is None or abs(c - chi) < abs(best[1] - chi):
            best = (k, c)
        r2 += 1


def stealthy_hyperuniform(
    n_points: int, d: int, chi: float = 0.4, seed: int | None = None, tol: float = 1e-20
) -> np.ndarray:
    """N points in [0, 1)^d with S(k) < tol on the constrained wave vectors."""
    if n_points < 2:
        return np.random.default_rng(seed).random((n_points, d))
    rng = np.random.default_rng(seed)
    k = 2 * np.pi * _wave_vectors(d, n_points, chi)[0]

    def phi(x: np.ndarray) -> tuple[float, np.ndarray]:
        phase = x.reshape(n_points, d) @ k.T
        c, s = np.cos(phase), np.sin(phase)
        cs, ss = c.sum(0), s.sum(0)
        grad = (2 / n_points) * ((c * ss - s * cs) @ k)
        return float(cs @ cs + ss @ ss) / n_points, grad.ravel()

    for _ in range(20):
        x = rng.random(n_points * d)
        for _ in range(4):
            res = minimize(
                phi,
                x,
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxcor": 20,
                    "ftol": 0.0,
                    "gtol": 1e-13,
                    "maxiter": 5000,
                    "maxfun": 20000,
                },
            )
            x = res.x
            if res.fun < tol:
                # One row per point, wrapped into the periodic box [0, 1). This leaves S(k) unchanged.
                return x.reshape(n_points, d) % 1.0
    raise RuntimeError("No pattern reached the tolerance. Lower chi or change n_trials.")


def _to_param(dist: Any, u: float) -> Any:
    if isinstance(dist, CategoricalDistribution):
        return dist.choices[min(int(u * len(dist.choices)), len(dist.choices) - 1)]
    is_int = isinstance(dist, IntDistribution)
    low, high = float(dist.low), float(dist.high)
    step = dist.step if dist.step is not None else 0.0
    half = 0.5 * step if step else 0.0  # equal mass for every step, both ends included
    a, b = low - half, high + half
    v = math.exp(math.log(a) + u * (math.log(b) - math.log(a))) if dist.log else a + u * (b - a)
    if step:
        v = low + step * round((v - low) / step)
    v = min(max(v, low), high)
    return int(round(v)) if is_int else v


class HyperuniformSampler(SimpleBaseSampler):
    """One shot design of exactly ``n_trials`` points. Later trials fall back to random search."""

    def __init__(
        self, search_space: dict[str, Any], n_trials: int, chi: float = 0.4, seed: int | None = 0
    ) -> None:
        for name, dist in search_space.items():
            if not isinstance(dist, (FloatDistribution, IntDistribution, CategoricalDistribution)):
                raise ValueError(f"Unsupported distribution for {name}: {dist}")
        super().__init__(search_space=dict(search_space), seed=seed)
        self._names = sorted(search_space)
        self._design = stealthy_hyperuniform(n_trials, len(search_space), chi, seed)

    def before_trial(self, study: Any, trial: Any) -> None:
        # Trial 0 stores the pattern and every worker reads that copy, because the same seed can
        # converge to a different pattern on a different CPU.
        for _ in range(600):
            stored = study._storage.get_study_system_attrs(study._study_id).get(_KEY)
            if stored is not None:
                self._design = np.asarray(stored)
                return
            if trial.number == 0:
                study._storage.set_study_system_attr(study._study_id, _KEY, self._design.tolist())
            else:
                time.sleep(0.1)
        raise RuntimeError("No stored pattern. Start a new study with HyperuniformSampler.")

    def sample_relative(
        self, study: Any, trial: Any, search_space: dict[str, Any]
    ) -> dict[str, Any]:
        if trial.number >= len(self._design):
            return {}
        u = self._design[trial.number]
        return {n: _to_param(self.search_space[n], float(u[i])) for i, n in enumerate(self._names)}


class HyperuniformInitSampler(HyperuniformSampler):
    """Hyperuniform starting points, then a Bayesian sampler (TPE unless ``base_sampler`` is given).

    ``n_init`` is part of the ``n_trials`` given to ``study.optimize``, just like ``n_startup_trials``
    in Optuna's own samplers. With parallel workers, leave ``seed`` out or give each worker its own.
    """

    def __init__(
        self,
        search_space: dict[str, Any],
        n_init: int = 16,
        base_sampler: BaseSampler | None = None,
        chi: float = 0.4,
        seed: int | None = None,
    ) -> None:
        super().__init__(search_space, n_init, chi, seed)
        # n_startup_trials=1 switches off TPE's own random phase, which our points replace.
        self._base = base_sampler or TPESampler(n_startup_trials=1, seed=seed)

    def _initial(self, trial: Any) -> bool:
        return trial.number < len(self._design)

    def before_trial(self, study: Any, trial: Any) -> None:
        super().before_trial(study, trial)
        self._base.before_trial(study, trial)

    def infer_relative_search_space(self, study: Any, trial: Any) -> dict[str, Any]:
        if self._initial(trial):
            return self.search_space
        return self._base.infer_relative_search_space(study, trial)

    def sample_relative(
        self, study: Any, trial: Any, search_space: dict[str, Any]
    ) -> dict[str, Any]:
        if self._initial(trial):
            return super().sample_relative(study, trial, search_space)
        return self._base.sample_relative(study, trial, search_space)

    def sample_independent(
        self, study: Any, trial: Any, param_name: str, param_distribution: Any
    ) -> Any:
        # Optuna only asks for this if the hyperuniform value lies outside the objective's own range.
        if self._initial(trial) and param_name in self.search_space:
            raise ValueError(
                f"Range of '{param_name}' differs: the sampler has {self.search_space[param_name]}, "
                f"the objective has {param_distribution}. Use the same range in both."
            )
        return self._base.sample_independent(study, trial, param_name, param_distribution)

    def after_trial(self, study: Any, trial: Any, state: Any, values: Any) -> None:
        self._base.after_trial(study, trial, state, values)

    def reseed_rng(self) -> None:
        self._base.reseed_rng()
