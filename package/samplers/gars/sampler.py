"""Optuna sampler backed by ``gars`` Rust ask-tell solvers."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
import threading
from typing import Any
import warnings

import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
from optuna.samplers import BaseSampler
from optuna.samplers import RandomSampler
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


_logger = optuna.logging.get_logger(__name__)

_CONSTRAINTS_KEY = "constraints"
_MAX_DISCRETE_INT_SPAN = 10_000
_VALID_ALGORITHMS = ("cmaes", "sep-cmaes", "pso", "ga")
_VALID_MOO_ALGORITHMS = ("nsga2", "nsga3", "moead")
_DISCRETE_CROSSOVERS = ("uniform", "one_point", "two_point")
_CONTINUOUS_CROSSOVERS = ("sbx", "blx_alpha", "blend", "uniform", "de")
_VALID_CROSSOVERS = _CONTINUOUS_CROSSOVERS + ("one_point", "two_point")
_VALID_MUTATIONS = ("gaussian", "polynomial")
_VALID_PSO_TOPOLOGIES = ("gbest", "lbest")


def _validate_int_min(val: int | None, name: str, minimum: int) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ValueError(f"`{name}` must be an int >= {minimum}, got {val!r}.")


def _validate_distribution(name: str, dist: BaseDistribution) -> None:
    if isinstance(dist, CategoricalDistribution):
        if not dist.choices:
            raise ValueError(f"Categorical distribution {name!r} has empty choices.")
        return
    if isinstance(dist, (IntDistribution, FloatDistribution)):
        return
    raise TypeError(f"Unsupported Optuna distribution for {name!r}: {dist!r}")


def _compute_constraint_violation(values: Sequence[Any]) -> float:
    total = 0.0
    for raw in values:
        val = float(raw)
        if math.isnan(val):
            raise ValueError("Constraint values cannot be NaN.")
        if val > 0.0:
            total += val
    return total


def _extract_stored_trial_cv(trial: FrozenTrial) -> float | None:
    c_map = getattr(trial, "constraints", None)
    if isinstance(c_map, dict) and c_map:
        return _compute_constraint_violation(list(c_map.values()))
    sys_attrs = trial.system_attrs
    if _CONSTRAINTS_KEY in sys_attrs and sys_attrs[_CONSTRAINTS_KEY] is not None:
        return _compute_constraint_violation(sys_attrs[_CONSTRAINTS_KEY])
    prefixed = [
        v for k, v in sys_attrs.items() if isinstance(k, str) and k.startswith("constraints:")
    ]
    if prefixed:
        return _compute_constraint_violation(prefixed)
    return None


def _study_key(study: Study) -> tuple[int, str]:
    return (int(getattr(study, "_study_id", 0)), study.study_name)


@dataclass
class _ParamSpec:
    name: str
    dist: BaseDistribution
    kind: str  # "discrete" or "continuous"
    domain: list[int] | tuple[float, float]

    def decode(self, gene: int | float) -> Any:
        dist = self.dist
        if isinstance(dist, CategoricalDistribution):
            choices = dist.choices
            idx = min(len(choices) - 1, max(0, round(float(gene))))
            return choices[idx]
        if isinstance(dist, IntDistribution):
            ilow, ihigh, istep = int(dist.low), int(dist.high), int(dist.step)
            if ilow == ihigh:
                return ilow
            if dist.log:
                return min(ihigh, max(ilow, round(math.exp(float(gene)))))
            return min(
                ihigh,
                max(ilow, ilow + round((float(gene) - ilow) / istep) * istep),
            )
        assert isinstance(dist, FloatDistribution)
        flow, fhigh = float(dist.low), float(dist.high)
        if flow == fhigh:
            return flow
        if dist.log:
            return min(fhigh, max(flow, math.exp(float(gene))))
        if dist.step is not None:
            fstep = float(dist.step)
            return min(
                fhigh,
                max(flow, flow + round((float(gene) - flow) / fstep) * fstep),
            )
        return min(fhigh, max(flow, float(gene)))

    def encode(self, value: Any) -> int | float:
        dist = self.dist
        if isinstance(dist, CategoricalDistribution):
            return int(dist.choices.index(value))
        if isinstance(dist, IntDistribution):
            ilow, ihigh, istep = int(dist.low), int(dist.high), int(dist.step)
            if ilow == ihigh:
                return ilow
            if dist.log:
                return math.log(max(float(ilow), min(float(ihigh), float(value))))
            if self.kind == "discrete":
                return min(
                    ihigh,
                    max(ilow, ilow + round((int(value) - ilow) / istep) * istep),
                )
            return float(min(ihigh, max(ilow, int(value))))
        assert isinstance(dist, FloatDistribution)
        flow, fhigh = float(dist.low), float(dist.high)
        if flow == fhigh:
            return 0
        if dist.log:
            return math.log(max(flow, min(fhigh, float(value))))
        return min(fhigh, max(flow, float(value)))


def _build_param_spec(name: str, dist: BaseDistribution) -> _ParamSpec:
    _validate_distribution(name, dist)
    if isinstance(dist, CategoricalDistribution):
        return _ParamSpec(
            name=name,
            dist=dist,
            kind="discrete",
            domain=list(range(len(dist.choices))),
        )

    if isinstance(dist, IntDistribution):
        ilow, ihigh, istep = int(dist.low), int(dist.high), int(dist.step)
        if ilow == ihigh:
            return _ParamSpec(name=name, dist=dist, kind="discrete", domain=[ilow])
        if dist.log:
            return _ParamSpec(
                name=name,
                dist=dist,
                kind="continuous",
                domain=(math.log(ilow - 0.5), math.log(ihigh + 0.5)),
            )
        if (ihigh - ilow) // istep <= _MAX_DISCRETE_INT_SPAN:
            return _ParamSpec(
                name=name,
                dist=dist,
                kind="discrete",
                domain=list(range(ilow, ihigh + 1, istep)),
            )
        half = 0.5 * float(istep)
        return _ParamSpec(
            name=name,
            dist=dist,
            kind="continuous",
            domain=(float(ilow) - half, float(ihigh) + half),
        )

    assert isinstance(dist, FloatDistribution)
    flow, fhigh = float(dist.low), float(dist.high)
    if flow == fhigh:
        return _ParamSpec(name=name, dist=dist, kind="discrete", domain=[0])
    if dist.log:
        return _ParamSpec(
            name=name,
            dist=dist,
            kind="continuous",
            domain=(math.log(flow), math.log(fhigh)),
        )
    if dist.step is not None:
        half = 0.5 * float(dist.step)
        return _ParamSpec(
            name=name,
            dist=dist,
            kind="continuous",
            domain=(flow - half, fhigh + half),
        )
    return _ParamSpec(
        name=name,
        dist=dist,
        kind="continuous",
        domain=(flow, fhigh),
    )


def _single_dist_value(dist: BaseDistribution) -> Any:
    if isinstance(dist, CategoricalDistribution):
        return dist.choices[0]
    if isinstance(dist, IntDistribution):
        return int(dist.low)
    assert isinstance(dist, FloatDistribution)
    return float(dist.low)


class _BatchRuntime:
    def __init__(
        self,
        specs: list[_ParamSpec],
        engine: Any,
        maximize_flags: list[bool],
        prefilled_evals: list[tuple[Sequence[float], float | None]] | None = None,
    ) -> None:
        self.specs = specs
        self.engine = engine
        self.maximize_flags = maximize_flags
        self.is_multi = len(maximize_flags) > 1
        self.batch_candidates: list[list[Any]] = list(engine.ask())
        self.next_cursor = 0
        self.gen_id = 0
        self.pending_map: dict[int, tuple[int, int]] = {}
        self.overflow_trials: set[int] = set()
        self.recorded_objs: list[Any] = [None] * len(self.batch_candidates)
        self.recorded_cvs: list[float] = [0.0] * len(self.batch_candidates)
        self.has_any_cv = False
        self.completed_slots = 0

        if prefilled_evals:
            n_pre = min(len(prefilled_evals), len(self.batch_candidates))
            for slot in range(n_pre):
                vals, cv = prefilled_evals[slot]
                self._write_slot(slot, vals, cv)
            self.next_cursor = n_pre
            if self.completed_slots == len(self.batch_candidates):
                self._advance_generation()

    def _write_slot(
        self,
        slot: int,
        values: Sequence[float] | None,
        cv: float | None,
    ) -> None:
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

    def _advance_generation(self) -> None:
        cvs_arg = self.recorded_cvs if self.has_any_cv else None
        self.engine.tell(self.recorded_objs, cvs_arg)
        self.batch_candidates = list(self.engine.ask())
        self.next_cursor = 0
        self.gen_id += 1
        self.pending_map.clear()
        self.overflow_trials.clear()
        self.recorded_objs = [None] * len(self.batch_candidates)
        self.recorded_cvs = [0.0] * len(self.batch_candidates)
        self.has_any_cv = False
        self.completed_slots = 0

    def next_params(self, trial_number: int) -> dict[str, Any] | None:
        if self.next_cursor >= len(self.batch_candidates):
            self.overflow_trials.add(trial_number)
            return None
        slot = self.next_cursor
        self.next_cursor += 1
        self.pending_map[trial_number] = (self.gen_id, slot)
        raw = self.batch_candidates[slot]
        return {spec.name: spec.decode(g) for spec, g in zip(self.specs, raw)}

    def record_result(
        self,
        trial_number: int,
        values: Sequence[float] | None,
        cv: float | None,
    ) -> None:
        self.overflow_trials.discard(trial_number)
        entry = self.pending_map.pop(trial_number, None)
        if entry is None or entry[0] != self.gen_id:
            return
        slot = entry[1]
        if self.recorded_objs[slot] is not None:
            return
        self._write_slot(slot, values, cv)
        if self.completed_slots == len(self.batch_candidates):
            self._advance_generation()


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
        independent_sampler: BaseSampler | None = None,
        warn_independent_sampling: bool = True,
    ) -> None:
        _validate_int_min(n_pop, "n_pop", 2)
        _validate_int_min(n_breed, "n_breed", 1)
        _validate_int_min(n_mutate, "n_mutate", 1)
        _validate_int_min(n_partitions, "n_partitions", 1)
        if algorithm not in _VALID_ALGORITHMS:
            raise ValueError(f"`algorithm` must be one of {_VALID_ALGORITHMS}, got {algorithm!r}.")
        if moo_algorithm not in _VALID_MOO_ALGORITHMS:
            raise ValueError(
                f"`moo_algorithm` must be one of {_VALID_MOO_ALGORITHMS}, got {moo_algorithm!r}."
            )
        if crossover is not None and crossover not in _VALID_CROSSOVERS:
            raise ValueError(
                f"`crossover` must be one of {_VALID_CROSSOVERS} or None, got {crossover!r}."
            )
        if mutation not in _VALID_MUTATIONS:
            raise ValueError(f"`mutation` must be one of {_VALID_MUTATIONS}, got {mutation!r}.")
        if pso_topology not in _VALID_PSO_TOPOLOGIES:
            raise ValueError(
                f"`pso_topology` must be one of {_VALID_PSO_TOPOLOGIES}, got {pso_topology!r}."
            )
        if mutation_sigma is not None and (
            isinstance(mutation_sigma, bool)
            or not isinstance(mutation_sigma, (int, float))
            or not math.isfinite(float(mutation_sigma))
            or float(mutation_sigma) <= 0.0
        ):
            raise ValueError(
                f"`mutation_sigma` must be a finite float > 0, got {mutation_sigma!r}."
            )
        if independent_sampler is not None and not isinstance(independent_sampler, BaseSampler):
            raise TypeError(
                f"`independent_sampler` must be an optuna BaseSampler, got {independent_sampler!r}."
            )
        if search_space is not None:
            for name, dist in search_space.items():
                _validate_distribution(name, dist)

        self._explicit_search_space = dict(search_space) if search_space is not None else None
        self._n_pop = n_pop
        self._n_breed = n_breed
        self._n_mutate = n_mutate
        self._algorithm = algorithm
        self._moo_algorithm = moo_algorithm
        self._n_partitions = n_partitions
        self._crossover = crossover
        self._mutation = mutation
        self._mutation_sigma = float(mutation_sigma) if mutation_sigma is not None else None
        self._pso_topology = pso_topology
        self._seed = seed
        self._rng = random.Random(seed)
        self._constraints_func = constraints_func
        self._eliminate_duplicates = bool(eliminate_duplicates)
        self._independent_sampler: BaseSampler = (
            independent_sampler if independent_sampler is not None else RandomSampler(seed=seed)
        )
        self._warn_independent_sampling = bool(warn_independent_sampling)
        self._lock = threading.RLock()
        self._runtime: _BatchRuntime | None = None
        self._runtime_study_key: tuple[int, str] | None = None
        self._last_space: dict[str, BaseDistribution] | None = None
        self._cached_study_key: tuple[int, str] | None = None
        self._cached_cursor: int = 0
        self._cached_common: dict[str, BaseDistribution] | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def reseed_rng(self) -> None:
        """Reseed the internal RNG and reset active batch generation state."""
        with self._lock:
            self._rng.seed()
            self._seed = self._rng.randrange(1 << 63)
            self._independent_sampler.reseed_rng()
            self._runtime = None
            self._runtime_study_key = None
            self._last_space = None

    def infer_relative_search_space(
        self,
        study: Study,
        trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        """Infer the fixed intersection search space across finished trials."""
        del trial
        with self._lock:
            if self._explicit_search_space is not None:
                return dict(self._explicit_search_space)
            trials = study.get_trials(deepcopy=False)
            skey = _study_key(study)
            n_total = len(trials)
            if skey != self._cached_study_key or n_total < self._cached_cursor:
                self._cached_study_key = skey
                self._cached_cursor = 0
                self._cached_common = None

            prefix_common = self._cached_common
            prefix_cursor = self._cached_cursor
            can_advance_prefix = True
            common = prefix_common

            for idx in range(self._cached_cursor, n_total):
                t = trials[idx]
                if t.state in (TrialState.RUNNING, TrialState.WAITING):
                    can_advance_prefix = False
                    continue
                if t.state in (TrialState.COMPLETE, TrialState.PRUNED) and t.distributions:
                    dists = t.distributions
                    if common is None:
                        common = dict(dists)
                    else:
                        common = {k: v for k, v in common.items() if k in dists and dists[k] == v}
                if can_advance_prefix:
                    prefix_cursor = idx + 1
                    prefix_common = common

            self._cached_cursor = prefix_cursor
            self._cached_common = prefix_common
            if common is None:
                return {}
            return {k: v for k, v in common.items() if not v.single()}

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
        eff_breed = self._n_breed if self._n_breed is not None else max(1, eff_pop // 2)
        eff_mutate = self._n_mutate if self._n_mutate is not None else max(1, eff_pop // 2)
        return eff_pop, eff_breed, eff_mutate

    def _resolve_crossover(self, discrete_only: bool) -> str:
        if discrete_only:
            if self._crossover is None:
                return "uniform"
            if self._crossover in _DISCRETE_CROSSOVERS:
                return self._crossover
            warnings.warn(
                f"crossover={self._crossover!r} is not supported on pure discrete spaces; "
                "falling back to 'uniform'.",
                UserWarning,
                stacklevel=3,
            )
            return "uniform"
        if self._crossover is None:
            return "sbx"
        if self._crossover in _CONTINUOUS_CROSSOVERS:
            return "blend" if self._crossover == "blx_alpha" else self._crossover
        warnings.warn(
            f"crossover={self._crossover!r} is only supported on pure discrete spaces; "
            "falling back to 'sbx'.",
            UserWarning,
            stacklevel=3,
        )
        return "sbx"

    def _create_engine(
        self,
        specs: list[_ParamSpec],
        is_multi: bool,
        seed_rows: list[list[Any]],
        eff_pop: int,
        eff_breed: int,
        eff_mutate: int,
    ) -> tuple[Any, int]:
        kinds = {s.kind for s in specs}
        if self._algorithm != "cmaes" and (is_multi or kinds != {"continuous"}):
            chosen = (
                f"moo_algorithm={self._moo_algorithm!r}"
                if is_multi
                else ("discrete GA" if kinds == {"discrete"} else "mixed GA")
            )
            warnings.warn(
                f"algorithm={self._algorithm!r} only applies to pure continuous "
                f"single-objective studies; using {chosen} instead.",
                UserWarning,
                stacklevel=3,
            )

        next_seed = self._rng.randrange(1 << 63)
        if kinds == {"discrete"}:
            slots: list[list[int]] = [list(s.domain) for s in specs]  # type: ignore[arg-type]
            d_xover = self._resolve_crossover(discrete_only=True)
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
            used = len(int_seeds) if int_seeds else 0
            if is_multi:
                return (
                    d_ga.ask_tell_multi(
                        algorithm=self._moo_algorithm,
                        n_partitions=self._n_partitions,
                        initial_population=int_seeds,
                    ),
                    used,
                )
            return d_ga.ask_tell(initial_population=int_seeds), used

        c_xover = self._resolve_crossover(discrete_only=False)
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
                used = len(flt_seeds) if flt_seeds else 0
                return (
                    c_ga.ask_tell_multi(
                        algorithm=self._moo_algorithm,
                        n_partitions=self._n_partitions,
                        initial_population=flt_seeds,
                    ),
                    used,
                )
            cma_seeds = (
                None
                if self._algorithm in ("cmaes", "sep-cmaes")
                and (flt_seeds is None or len(flt_seeds) <= 1)
                else flt_seeds
            )
            used = len(cma_seeds) if cma_seeds else 0
            return c_ga.ask_tell(initial_population=cma_seeds), used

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
        mix_seeds = seed_rows or None
        used = len(mix_seeds) if mix_seeds else 0
        if is_multi:
            return (
                m_ga.ask_tell_multi(
                    algorithm=self._moo_algorithm,
                    n_partitions=self._n_partitions,
                    initial_population=mix_seeds,
                ),
                used,
            )
        return m_ga.ask_tell(initial_population=mix_seeds), used

    def _collect_warm_start_trials(
        self,
        study: Study,
        specs: list[_ParamSpec],
        max_rows: int,
        n_objectives: int,
    ) -> tuple[list[list[Any]], list[tuple[Sequence[float], float | None]]]:
        candidates: list[tuple[list[Any], tuple[Sequence[float], float | None]]] = []
        seen_rows: set[tuple[Any, ...]] = set()
        for t in study.get_trials(deepcopy=False):
            if t.state != TrialState.COMPLETE or t.values is None or len(t.values) != n_objectives:
                continue
            params = t.params
            if not all(s.name in params for s in specs):
                continue
            if any(
                isinstance(s.dist, CategoricalDistribution)
                and params[s.name] not in s.dist.choices
                for s in specs
            ):
                continue
            row = [s.encode(params[s.name]) for s in specs]
            if self._eliminate_duplicates:
                row_key = tuple(row)
                if row_key in seen_rows:
                    continue
                seen_rows.add(row_key)
            cv = _extract_stored_trial_cv(t)
            candidates.append((row, (t.values, cv)))

        selected = candidates[-max_rows:] if max_rows > 0 else []
        rows = [item[0] for item in selected]
        evals = [item[1] for item in selected]
        return rows, evals

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        """Sample joint parameter dictionary from the active ``gars`` ask-tell batch."""
        if not search_space:
            return {}
        for name, dist in search_space.items():
            _validate_distribution(name, dist)

        fixed_params = trial.system_attrs.get("fixed_params")
        if isinstance(fixed_params, dict) and any(k in search_space for k in fixed_params):
            return {}

        with self._lock:
            fixed_constants = {
                k: _single_dist_value(d) for k, d in search_space.items() if d.single()
            }
            active_space = {k: d for k, d in search_space.items() if not d.single()}
            if not active_space:
                return fixed_constants

            skey = _study_key(study)
            max_flags = self._study_maximize_flags(study)
            if (
                self._runtime is None
                or self._runtime_study_key != skey
                or self._last_space != active_space
                or self._runtime.maximize_flags != max_flags
            ):
                names = sorted(active_space.keys())
                specs = [_build_param_spec(k, active_space[k]) for k in names]
                is_multi = len(max_flags) > 1
                eff_pop, eff_breed, eff_mutate = self._resolve_pop_counts(specs, is_multi)
                warm_rows, warm_evals = self._collect_warm_start_trials(
                    study, specs, eff_pop, len(max_flags)
                )
                engine, used_seeds = self._create_engine(
                    specs, is_multi, warm_rows, eff_pop, eff_breed, eff_mutate
                )
                self._runtime = _BatchRuntime(
                    specs,
                    engine,
                    max_flags,
                    prefilled_evals=warm_evals[:used_seeds] if used_seeds > 0 else None,
                )
                self._runtime_study_key = skey
                self._last_space = dict(active_space)

            sampled = self._runtime.next_params(trial.number)
            if sampled is None:
                sampled = {
                    spec.name: self._independent_sampler.sample_independent(
                        study, trial, spec.name, spec.dist
                    )
                    for spec in self._runtime.specs
                }
            if fixed_constants:
                sampled.update(fixed_constants)
            return sampled

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        """Fallback independent sampler for Trial-0 discovery, overflow, or dynamic parameters."""
        _validate_distribution(param_name, param_distribution)
        with self._lock:
            if (
                self._warn_independent_sampling
                and self._runtime is not None
                and self._runtime_study_key == _study_key(study)
                and not param_distribution.single()
                and param_name not in (self._last_space or {})
                and trial.number not in self._runtime.overflow_trials
                and "fixed_params" not in trial.system_attrs
            ):
                _logger.warning(
                    f"The parameter '{param_name}' in trial#{trial.number} is sampled "
                    f"independently by using `{self._independent_sampler.__class__.__name__}` "
                    "instead of `GarsSampler` (optimization performance may be degraded). "
                    "You can suppress this warning by setting `warn_independent_sampling=False` "
                    "in the constructor of `GarsSampler`, if this independent sampling is "
                    "intended behavior."
                )
            return self._independent_sampler.sample_independent(
                study, trial, param_name, param_distribution
            )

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
        if (
            state in (TrialState.COMPLETE, TrialState.PRUNED)
            and self._constraints_func is not None
        ):
            stored_constraints: tuple[float, ...] | None = None
            try:
                c_vals = tuple(float(v) for v in self._constraints_func(trial))
                cv = _compute_constraint_violation(c_vals)
                stored_constraints = c_vals
            finally:
                study._storage.set_trial_system_attr(
                    trial._trial_id, _CONSTRAINTS_KEY, stored_constraints
                )
        elif is_complete:
            cv = _extract_stored_trial_cv(trial)

        with self._lock:
            if self._runtime is not None and self._runtime_study_key == _study_key(study):
                eff_vals = values if is_complete else None
                self._runtime.record_result(trial.number, eff_vals, cv)
            self._independent_sampler.after_trial(study, trial, state, values)
