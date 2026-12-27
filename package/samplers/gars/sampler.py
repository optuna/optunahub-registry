"""Optuna sampler backed by ``gars`` Rust ask-tell solvers."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import Any

from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.study import Study
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial
from optuna.trial import TrialState

from gars import ContinuousConfig
from gars import ContinuousGA
from gars import DiscreteConfig
from gars import DiscreteGA
from gars import MixedConfig
from gars import MixedGA


_CONSTRAINTS_KEY = "constraints"
_MAX_DISCRETE_INT_SPAN = 10_000


@dataclass
class _ParamSpec:
    name: str
    kind: str  # "discrete" or "continuous"
    domain: list[int] | tuple[float, float]
    decode: Callable[[int | float], Any]
    encode: Callable[[Any], int | float]


def _build_param_spec(name: str, dist: BaseDistribution) -> _ParamSpec:
    if isinstance(dist, CategoricalDistribution):
        choices = tuple(dist.choices)
        if not choices:
            raise ValueError(f"Categorical distribution {name!r} has empty choices")
        return _ParamSpec(
            name=name,
            kind="discrete",
            domain=list(range(len(choices))),
            decode=lambda g: choices[round(float(g))],
            encode=lambda v: int(choices.index(v)),
        )

    if isinstance(dist, IntDistribution):
        ilow = int(dist.low)
        ihigh = int(dist.high)
        istep = int(dist.step)
        if ilow == ihigh:
            return _ParamSpec(
                name=name,
                kind="discrete",
                domain=[ilow],
                decode=lambda _g: ilow,
                encode=lambda _v: ilow,
            )
        if dist.log:
            lo_l, hi_l = math.log(ilow), math.log(ihigh)
            return _ParamSpec(
                name=name,
                kind="continuous",
                domain=(lo_l, hi_l),
                decode=lambda g: min(ihigh, max(ilow, round(math.exp(float(g))))),
                encode=lambda v: math.log(max(float(ilow), min(float(ihigh), float(v)))),
            )
        if (ihigh - ilow) // istep <= _MAX_DISCRETE_INT_SPAN:
            vals = list(range(ilow, ihigh + 1, istep))
            return _ParamSpec(
                name=name,
                kind="discrete",
                domain=vals,
                decode=lambda g: round(float(g)),
                encode=lambda v: min(
                    ihigh,
                    max(ilow, ilow + round((int(v) - ilow) / istep) * istep),
                ),
            )
        return _ParamSpec(
            name=name,
            kind="continuous",
            domain=(float(ilow), float(ihigh)),
            decode=lambda g: min(
                ihigh,
                max(ilow, ilow + round((float(g) - ilow) / istep) * istep),
            ),
            encode=lambda v: float(min(ihigh, max(ilow, int(v)))),
        )

    if isinstance(dist, FloatDistribution):
        flow = float(dist.low)
        fhigh = float(dist.high)
        if flow == fhigh:
            return _ParamSpec(
                name=name,
                kind="discrete",
                domain=[0],
                decode=lambda _g: flow,
                encode=lambda _v: 0,
            )
        if dist.log:
            lo_l, hi_l = math.log(flow), math.log(fhigh)
            return _ParamSpec(
                name=name,
                kind="continuous",
                domain=(lo_l, hi_l),
                decode=lambda g: min(fhigh, max(flow, math.exp(float(g)))),
                encode=lambda v: math.log(max(flow, min(fhigh, float(v)))),
            )
        if dist.step is not None:
            fstep = float(dist.step)
            return _ParamSpec(
                name=name,
                kind="continuous",
                domain=(flow, fhigh),
                decode=lambda g: min(
                    fhigh, max(flow, flow + round((float(g) - flow) / fstep) * fstep)
                ),
                encode=lambda v: min(fhigh, max(flow, float(v))),
            )
        return _ParamSpec(
            name=name,
            kind="continuous",
            domain=(flow, fhigh),
            decode=lambda g: float(g),
            encode=lambda v: min(fhigh, max(flow, float(v))),
        )

    raise TypeError(f"Unsupported Optuna distribution for {name!r}: {dist!r}")


def _sample_independent_dist(rng: random.Random, dist: BaseDistribution) -> Any:
    if isinstance(dist, CategoricalDistribution):
        choices = tuple(dist.choices)
        if not choices:
            raise ValueError("Categorical distribution has empty choices")
        return choices[rng.randrange(len(choices))]
    if isinstance(dist, IntDistribution):
        ilow, ihigh = int(dist.low), int(dist.high)
        if ilow == ihigh:
            return ilow
        if dist.log:
            u = rng.uniform(math.log(ilow), math.log(ihigh))
            return min(ihigh, max(ilow, round(math.exp(u))))
        istep = int(dist.step)
        n_steps = (ihigh - ilow) // istep
        return ilow + rng.randint(0, n_steps) * istep
    if isinstance(dist, FloatDistribution):
        flow, fhigh = float(dist.low), float(dist.high)
        if flow == fhigh:
            return flow
        if dist.log:
            return min(fhigh, max(flow, math.exp(rng.uniform(math.log(flow), math.log(fhigh)))))
        if dist.step is not None:
            fstep = float(dist.step)
            n_steps = round((fhigh - flow) / fstep)
            return min(fhigh, max(flow, flow + rng.randint(0, max(0, n_steps)) * fstep))
        return rng.uniform(flow, fhigh)
    raise TypeError(f"Unsupported Optuna distribution: {dist!r}")


class _BatchRuntime:
    def __init__(
        self,
        specs: list[_ParamSpec],
        engine: Any,
        maximize_flags: list[bool],
    ) -> None:
        self.specs = specs
        self.engine = engine
        self.maximize_flags = maximize_flags
        self.is_multi = len(maximize_flags) > 1
        self.batch_candidates: list[list[Any]] = list(engine.ask())
        self.next_cursor = 0
        self.gen_id = 0
        self.pending_map: dict[int, tuple[int, int]] = {}
        self.recorded_objs: list[Any] = [None] * len(self.batch_candidates)
        self.recorded_cvs: list[float] = [0.0] * len(self.batch_candidates)
        self.has_any_cv = False
        self.completed_slots = 0

    def next_params(self, trial_number: int, rng: random.Random) -> dict[str, Any]:
        if self.next_cursor < len(self.batch_candidates):
            slot = self.next_cursor
            self.next_cursor += 1
            self.pending_map[trial_number] = (self.gen_id, slot)
            raw = self.batch_candidates[slot]
        else:
            raw = self.batch_candidates[rng.randrange(len(self.batch_candidates))]
        return {spec.name: spec.decode(g) for spec, g in zip(self.specs, raw)}

    def record_result(
        self,
        trial_number: int,
        values: Sequence[float] | None,
        cv: float | None,
    ) -> None:
        entry = self.pending_map.pop(trial_number, None)
        if entry is None or entry[0] != self.gen_id:
            return
        slot = entry[1]
        if self.recorded_objs[slot] is not None:
            return

        if values is None:
            self.recorded_objs[slot] = (
                [float("nan")] * len(self.maximize_flags) if self.is_multi else float("nan")
            )
        elif self.is_multi:
            self.recorded_objs[slot] = [
                -float(v) if is_max else float(v) for v, is_max in zip(values, self.maximize_flags)
            ]
        else:
            v0 = float(values[0])
            self.recorded_objs[slot] = -v0 if self.maximize_flags[0] else v0

        if cv is not None:
            self.has_any_cv = True
            self.recorded_cvs[slot] = cv

        self.completed_slots += 1
        if self.completed_slots == len(self.batch_candidates):
            cvs_arg = self.recorded_cvs if self.has_any_cv else None
            self.engine.tell(self.recorded_objs, cvs_arg)
            self.batch_candidates = list(self.engine.ask())
            self.next_cursor = 0
            self.gen_id += 1
            self.pending_map.clear()
            self.recorded_objs = [None] * len(self.batch_candidates)
            self.recorded_cvs = [0.0] * len(self.batch_candidates)
            self.has_any_cv = False
            self.completed_slots = 0


class GarsSampler(BaseSampler):
    """Optuna sampler backed by ``gars``'s Rust ask-tell solvers.

    Selects an underlying solver based on the study's parameter types and
    number of objectives:

    - Continuous single-objective: ``"cmaes"`` (default), ``"sep-cmaes"``,
      ``"pso"`` (``"gbest"`` or ``"lbest"``), or ``"ga"``.
    - Discrete / categorical single-objective: integer genetic algorithm.
    - Mixed discrete and continuous: joint ``MixedAskTell`` solver.
    - Multi-objective (2+ directions): ``"nsga2"`` (default), ``"nsga3"``,
      or ``"moead"``.
    - Constraints: ``constraints_func``, Optuna 5.0 ``trial.set_constraint``,
      or ``system_attrs["constraints"]`` (values ``<= 0`` are feasible).
    """

    def __init__(
        self,
        *,
        search_space: dict[str, BaseDistribution] | None = None,
        n_pop: int | None = None,
        n_breed: int | None = None,
        n_mutate: int | None = None,
        algorithm: str = "cmaes",
        moo_algorithm: str = "nsga2",
        n_partitions: int = 12,
        crossover: str | None = None,
        mutation: str = "gaussian",
        mutation_sigma: float | None = None,
        pso_topology: str = "gbest",
        seed: int | None = None,
        constraints_func: Callable[[FrozenTrial], Sequence[float]] | None = None,
        eliminate_duplicates: bool = False,
    ) -> None:
        if n_pop is not None and n_pop < 2:
            raise ValueError("n_pop must be >= 2")
        self._explicit_search_space = dict(search_space) if search_space is not None else None
        self._n_pop = n_pop
        self._n_breed = n_breed
        self._n_mutate = n_mutate
        self._algorithm = algorithm
        self._moo_algorithm = moo_algorithm
        self._n_partitions = n_partitions
        self._crossover = crossover
        self._mutation = mutation
        self._mutation_sigma = mutation_sigma
        self._pso_topology = pso_topology
        self._seed = seed
        self._rng = random.Random(seed)
        self._constraints_func = constraints_func
        self._eliminate_duplicates = eliminate_duplicates
        self._runtime: _BatchRuntime | None = None
        self._last_space: dict[str, BaseDistribution] | None = None
        self._cached_study_id: int | None = None
        self._cached_cursor: int = 0
        self._cached_common: dict[str, BaseDistribution] | None = None

    def reseed_rng(self) -> None:
        """Reseed the internal RNG and reset active batch generation state."""
        self._rng.seed()
        self._seed = self._rng.randrange(1 << 63)
        self._runtime = None
        self._last_space = None

    def infer_relative_search_space(
        self,
        study: Study,
        trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        """Infer the fixed intersection search space across finished trials."""
        del trial
        if self._explicit_search_space is not None:
            return dict(self._explicit_search_space)
        trials = study.get_trials(deepcopy=False)
        sid = id(study)
        if sid != self._cached_study_id:
            self._cached_study_id = sid
            self._cached_cursor = 0
            self._cached_common = None
        common = self._cached_common
        idx = self._cached_cursor
        n_total = len(trials)
        while idx < n_total:
            t = trials[idx]
            if t.state in (TrialState.RUNNING, TrialState.WAITING):
                break
            idx += 1
            if t.state not in (TrialState.COMPLETE, TrialState.PRUNED):
                continue
            dists = t.distributions
            if not dists:
                continue
            if common is None:
                common = dict(dists)
            else:
                common = {k: v for k, v in common.items() if k in dists and dists[k] == v}
        self._cached_cursor = idx
        self._cached_common = common
        return dict(common) if common is not None else {}

    def _study_maximize_flags(self, study: Study) -> list[bool]:
        return [d == StudyDirection.MAXIMIZE for d in study.directions]

    def _resolve_pop_counts(
        self,
        specs: list[_ParamSpec],
        is_multi: bool,
    ) -> tuple[int, int, int]:
        if self._n_pop is not None:
            eff_pop = self._n_pop
        elif (
            not is_multi
            and self._algorithm in ("cmaes", "sep-cmaes")
            and all(s.kind == "continuous" for s in specs)
        ):
            eff_pop = max(4, 4 + int(3.0 * math.log(max(1, len(specs)))))
        else:
            eff_pop = 24
        eff_breed = self._n_breed if self._n_breed is not None else max(2, eff_pop // 2)
        eff_mutate = self._n_mutate if self._n_mutate is not None else max(2, eff_pop // 2)
        return eff_pop, eff_breed, eff_mutate

    def _create_engine(
        self,
        specs: list[_ParamSpec],
        is_multi: bool,
        seed_rows: list[list[Any]] | None,
        eff_pop: int,
        eff_breed: int,
        eff_mutate: int,
    ) -> Any:
        kinds = {s.kind for s in specs}
        next_seed = self._rng.randrange(1 << 63)
        if kinds == {"discrete"}:
            slots: list[list[int]] = [list(s.domain) for s in specs]  # type: ignore[arg-type]
            d_xover = (
                self._crossover
                if self._crossover in ("uniform", "one_point", "two_point")
                else "uniform"
            )
            d_cfg = DiscreteConfig(
                n_pop=eff_pop,
                n_breed=eff_breed,
                n_mutate=eff_mutate,
                crossover=d_xover,
                minimize=True,
                seed=next_seed,
                eliminate_duplicates=self._eliminate_duplicates,
            )
            d_ga = DiscreteGA(slots, d_cfg)
            int_seeds = [[int(v) for v in row] for row in seed_rows] if seed_rows else None
            if is_multi:
                return d_ga.ask_tell_multi(
                    algorithm=self._moo_algorithm,
                    n_partitions=self._n_partitions,
                    initial_population=int_seeds,
                )
            return d_ga.ask_tell(initial_population=int_seeds)

        c_xover = self._crossover if self._crossover is not None else "sbx"
        if kinds == {"continuous"}:
            bounds: list[tuple[float, float]] = [
                (float(s.domain[0]), float(s.domain[1])) for s in specs
            ]
            eff_c_sigma = (
                self._mutation_sigma
                if self._mutation_sigma is not None
                else (
                    0.15 if (not is_multi and self._algorithm in ("cmaes", "sep-cmaes")) else 0.2
                )
            )
            c_cfg = ContinuousConfig(
                n_pop=eff_pop,
                n_breed=eff_breed,
                n_mutate=eff_mutate,
                crossover=c_xover,
                mutation=self._mutation,
                mutation_sigma=eff_c_sigma,
                algorithm=self._algorithm,
                pso_topology=self._pso_topology,
                minimize=True,
                seed=next_seed,
                eliminate_duplicates=self._eliminate_duplicates,
            )
            c_ga = ContinuousGA(bounds, c_cfg)
            flt_seeds = [[float(v) for v in row] for row in seed_rows] if seed_rows else None
            if is_multi:
                return c_ga.ask_tell_multi(
                    algorithm=self._moo_algorithm,
                    n_partitions=self._n_partitions,
                    initial_population=flt_seeds,
                )
            cma_seeds = (
                None
                if self._algorithm in ("cmaes", "sep-cmaes")
                and (flt_seeds is None or len(flt_seeds) <= 1)
                else flt_seeds
            )
            return c_ga.ask_tell(initial_population=cma_seeds)

        variables: list[tuple[float, float] | list[int]] = [
            (float(s.domain[0]), float(s.domain[1])) if s.kind == "continuous" else list(s.domain)  # type: ignore[arg-type]
            for s in specs
        ]
        eff_m_sigma = self._mutation_sigma if self._mutation_sigma is not None else 0.2
        m_cfg = MixedConfig(
            n_pop=eff_pop,
            n_breed=eff_breed,
            n_mutate=eff_mutate,
            crossover=c_xover,
            mutation=self._mutation,
            mutation_sigma=eff_m_sigma,
            minimize=True,
            seed=next_seed,
            eliminate_duplicates=self._eliminate_duplicates,
        )
        m_ga = MixedGA(variables, m_cfg)
        if is_multi:
            return m_ga.ask_tell_multi(
                algorithm=self._moo_algorithm,
                n_partitions=self._n_partitions,
                initial_population=seed_rows or None,
            )
        return m_ga.ask_tell(initial_population=seed_rows or None)

    def _collect_warm_start_rows(
        self,
        study: Study,
        specs: list[_ParamSpec],
        max_rows: int,
    ) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for t in study.get_trials(deepcopy=False):
            if t.state != TrialState.COMPLETE:
                continue
            params = t.params
            if all(s.name in params for s in specs):
                rows.append([s.encode(params[s.name]) for s in specs])
                if len(rows) >= max_rows:
                    break
        return rows

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        """Sample joint parameter dictionary from the active ``gars`` ask-tell batch."""
        if not search_space:
            return {}
        max_flags = self._study_maximize_flags(study)
        if (
            self._runtime is None
            or self._last_space != search_space
            or self._runtime.maximize_flags != max_flags
        ):
            names = sorted(search_space.keys())
            specs = [_build_param_spec(k, search_space[k]) for k in names]
            is_multi = len(max_flags) > 1
            eff_pop, eff_breed, eff_mutate = self._resolve_pop_counts(specs, is_multi)
            warm_rows = self._collect_warm_start_rows(study, specs, eff_pop)
            engine = self._create_engine(
                specs, is_multi, warm_rows, eff_pop, eff_breed, eff_mutate
            )
            self._runtime = _BatchRuntime(specs, engine, max_flags)
            self._last_space = dict(search_space)

        return self._runtime.next_params(trial.number, self._rng)

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        """Fallback independent sampler for Trial-0 discovery or dynamic parameters."""
        del study, trial, param_name
        return _sample_independent_dist(self._rng, param_distribution)

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        """Record completed trial objective(s) and Optuna v4/v5 constraints into ``gars``."""
        is_complete = state == TrialState.COMPLETE
        cv: float | None = None
        if is_complete and self._constraints_func is not None:
            c_vals = [float(v) for v in self._constraints_func(trial)]
            study._storage.set_trial_system_attr(trial._trial_id, _CONSTRAINTS_KEY, c_vals)
            cv = sum(max(0.0, v) for v in c_vals)
        elif is_complete:
            c_map = getattr(trial, "constraints", None)
            if isinstance(c_map, dict) and c_map:
                cv = sum(max(0.0, float(v)) for v in c_map.values())
            else:
                sys_attrs = trial.system_attrs
                if _CONSTRAINTS_KEY in sys_attrs:
                    cv = sum(max(0.0, float(v)) for v in sys_attrs[_CONSTRAINTS_KEY])
                else:
                    prefixed = [
                        float(v)
                        for k, v in sys_attrs.items()
                        if isinstance(k, str) and k.startswith("constraints:")
                    ]
                    if prefixed:
                        cv = sum(max(0.0, v) for v in prefixed)

        if self._runtime is None:
            return
        eff_vals = values if is_complete else None
        self._runtime.record_result(trial.number, eff_vals, cv)
