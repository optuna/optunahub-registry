---
author: Kengo Arao
title: GARS Sampler
description: An Optuna sampler backed by gars (Rust), supporting CMA-ES, SEP-CMA-ES, PSO, GA, NSGA-II, NSGA-III, and MOEA/D.
tags: [sampler, Evolutionary algorithms, CMA-ES, Multi-objective optimization, Mixed-variable optimization]
optuna_versions: [4.0.0, 5.0.0]
license: MIT License
---

## Abstract

`samplers/gars` wraps the Rust optimization library [`gars`](https://github.com/KengoA/gars) as an Optuna sampler (`GarsSampler`). It picks an ask-tell solver automatically based on your study's parameter types and number of objectives:

- **Continuous single-objective**: IPOP `cmaes` (default), diagonal `sep-cmaes`, `pso` (`gbest` or `lbest` ring topology), and real-coded `ga` (SBX, BLX-alpha / blend, DE, or uniform crossover; Gaussian or polynomial mutation).
- **Discrete and categorical**: integer genetic algorithm with elitist selection.
- **Mixed search spaces**: evolves categorical, integer, log-scale, stepped, and float parameters together without one-hot encoding.
- **Multi-objective**: `nsga2` (default), `nsga3`, and `moead` across discrete, continuous, and mixed spaces.
- **Constraints**: feasibility-first constraint handling (`<= 0` feasible) via Optuna 5.0 `trial.set_constraint` (including `optunahub.benchmarks.BaseProblem`), `constraints_func`, or `system_attrs["constraints"]`.

## Class or Function Names

- `GarsSampler`

## APIs

- `GarsSampler(*, search_space=None, n_pop=None, n_breed=None, n_mutate=None, algorithm="cmaes", moo_algorithm="nsga2", n_partitions=12, crossover=None, mutation="gaussian", mutation_sigma=None, pso_topology="gbest", seed=None, constraints_func=None, eliminate_duplicates=False, independent_sampler=None, warn_independent_sampling=True)`
  - `search_space`: Optional `dict[str, BaseDistribution]`. If omitted, the search space is inferred from completed trials.
  - `n_pop`: Population / batch size per generation (`>= 2`). Defaults to `4 + floor(3 * ln(d))` for single-objective `"cmaes"` / `"sep-cmaes"`, and `24` for other solvers.
  - `n_breed`: Number of bred offspring per generation (`>= 1`). Defaults to `max(1, n_pop // 2)`.
  - `n_mutate`: Number of mutated offspring per generation (`>= 1`). Defaults to `max(1, n_pop // 2)`.
  - `algorithm`: Single-objective continuous solver (`"cmaes"`, `"sep-cmaes"`, `"pso"`, or `"ga"`).
  - `moo_algorithm`: Multi-objective solver when optimizing 2 or more objectives (`"nsga2"`, `"nsga3"`, or `"moead"`).
  - `n_partitions`: Number of Das-Dennis reference partitions used by `"nsga3"` (`>= 1`).
  - `crossover`: Crossover method (`"sbx"`, `"blx_alpha"`, `"blend"`, `"de"`, `"uniform"`, `"one_point"`, or `"two_point"`).
  - `mutation`: Continuous mutation method (`"gaussian"` or `"polynomial"`).
  - `mutation_sigma`: Step size / initial CMA-ES sigma normalized to `[0, 1]^d`. Defaults to `0.15` for `"cmaes"` / `"sep-cmaes"` and `0.2` otherwise.
  - `pso_topology`: PSO neighborhood topology (`"gbest"` or `"lbest"`).
  - `seed`: Random seed. Defaults to `None`.
  - `constraints_func`: Optional callable taking a `FrozenTrial` and returning a sequence of floats (`<= 0.0` means feasible).
  - `eliminate_duplicates`: If `True`, resamples duplicate candidates within a generation.
  - `independent_sampler`: Optional `BaseSampler` used for Trial 0, conditional parameters outside the shared search space, and excess parallel trials when `n_jobs > n_pop`. Defaults to `RandomSampler(seed=seed)`.
  - `warn_independent_sampling`: If `True`, logs a warning when conditional parameters fall back to `independent_sampler`.

## Installation

Requires Python `>= 3.11` (prebuilt wheels are published on PyPI for Linux `x86_64`, macOS `arm64`, and Windows `amd64`; other platforms build from source via Cargo):

```bash
pip install "gars>=0.12.2" optuna optunahub
```

Or from the OptunaHub requirements URL once published:

```bash
pip install -r https://hub.optuna.org/samplers/gars/requirements.txt
```

## Example

### Continuous Optimization (`cmaes`, `sep-cmaes`, `pso`, `ga`)

```python
import optuna
import optunahub


mod = optunahub.load_module(package="samplers/gars")


def rosenbrock(trial: optuna.Trial) -> float:
    xs = [trial.suggest_float(f"x{i}", -5.0, 10.0) for i in range(10)]
    return sum(100.0 * (xs[i + 1] - xs[i] ** 2) ** 2 + (1.0 - xs[i]) ** 2 for i in range(9))


# Default IPOP CMA-ES (or pass algorithm="sep-cmaes" for 50D+, "pso", or "ga")
study = optuna.create_study(
    direction="minimize",
    sampler=mod.GarsSampler(algorithm="cmaes", seed=42),
)
study.optimize(rosenbrock, n_trials=300)
print(study.best_value, study.best_params)

# Particle Swarm Optimization with ring (lbest) topology
pso_study = optuna.create_study(
    direction="minimize",
    sampler=mod.GarsSampler(algorithm="pso", pso_topology="lbest", n_pop=24, seed=42),
)
pso_study.optimize(rosenbrock, n_trials=300)
```

### Discrete, Mixed-Variable & Constrained Optimization

When a study mixes `suggest_int`, `suggest_categorical`, and `suggest_float`, `GarsSampler` automatically selects its joint integer/float genetic algorithm (or pure integer GA when all parameters are discrete). Constraints (`<= 0.0` means feasible) work with Optuna 5.0 `trial.set_constraint` as well as `constraints_func`:

```python
import optuna
import optunahub


mod = optunahub.load_module(package="samplers/gars")


def design_objective(trial: optuna.Trial) -> float:
    layers = trial.suggest_int("layers", 1, 8)
    activation = trial.suggest_categorical("activation", ["relu", "gelu", "silu"])
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    width = trial.suggest_float("width", 16.0, 128.0, step=16.0)

    # Feasibility constraint: layers * width <= 384 (values <= 0.0 are feasible)
    trial.set_constraint("memory_budget", layers * width - 384.0)

    act_bonus = 0.2 if activation == "gelu" else 0.0
    return (lr - 3e-3) ** 2 - 0.01 * layers * (width / 64.0) - act_bonus


# On Optuna 4.x, pass constraints_func=lambda t: [t.params["layers"] * t.params["width"] - 384.0]
study = optuna.create_study(
    direction="minimize",
    sampler=mod.GarsSampler(n_pop=24, seed=42),
)
study.optimize(design_objective, n_trials=120)
print(study.best_value, study.best_params)
```

### Multi-Objective Optimization (`nsga2`, `nsga3`, `moead`)

For studies with two or more objectives, pass `moo_algorithm="nsga2"` (default), `"nsga3"` (with `n_partitions`), or `"moead"`:

```python
import math
import optuna
import optunahub


mod = optunahub.load_module(package="samplers/gars")


def zdt1(trial: optuna.Trial) -> tuple[float, float]:
    xs = [trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(6)]
    f1 = xs[0]
    g = 1.0 + 9.0 * sum(xs[1:]) / 5.0
    f2 = g * (1.0 - math.sqrt(f1 / g))
    return f1, f2


study = optuna.create_study(
    directions=["minimize", "minimize"],
    sampler=mod.GarsSampler(moo_algorithm="nsga2", n_pop=32, seed=42),
)
study.optimize(zdt1, n_trials=256)
print(f"Pareto front size: {len(study.best_trials)}")
```

### Parallel Trials (`n_jobs`) & Checkpointing (`pickle`)

`GarsSampler` is thread-safe under multi-threaded `study.optimize(..., n_jobs=...)` and can be checkpointed mid-study with `pickle`:

```python
import pickle
import optuna
import optunahub


mod = optunahub.load_module(package="samplers/gars")
sampler = mod.GarsSampler(algorithm="cmaes", n_pop=12, seed=42)

study = optuna.create_study(direction="minimize", sampler=sampler)
study.optimize(
    lambda t: sum(t.suggest_float(f"x{i}", -5.0, 5.0) ** 2 for i in range(4)),
    n_trials=48,
    n_jobs=4,
)

# Save and restore active sampler state (including Rust population / covariance state)
checkpoint = pickle.dumps(sampler)
study.sampler = pickle.loads(checkpoint)
study.optimize(
    lambda t: sum(t.suggest_float(f"x{i}", -5.0, 5.0) ** 2 for i in range(4)),
    n_trials=24,
)
```

## Others

### Benchmark vs. Matched Built-in Optuna Samplers

The table below compares each algorithm in `GarsSampler` head-to-head against the corresponding built-in implementation in `optuna.samplers` with matched population sizes and reference partitions across 5 seeds (`100..104`, Optuna 5.0, Python 3.12, Linux x86_64). Each cell reports mean end-to-end `study.optimize(...)` runtime (including `InMemoryStorage`), mean best objective / feasible value / hypervolume, and the sampler call used:

| Algorithm Pair (matched settings, `runs=5`) | Workload                                                                   | `GarsSampler`                                                                      | Matched `optuna.samplers` (built-in)                                            | Speedup  |
| ------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | -------- |
| **CMA-ES** (`pop=10`)                       | **10D Rosenbrock** (min, `n_trials=300`)                                   | `117 ms` (`187.8`, `GarsSampler(algorithm="cmaes")`)                               | `526 ms` (`144.4`, `CmaEsSampler()`)                                            | **4.5x** |
| **CMA-ES** (`pop=10`)                       | **10D Rosenbrock** (min, `n_trials=1000`)                                  | `356 ms` (`39.3`, `GarsSampler(algorithm="cmaes")`)                                | `1877 ms` (`7.7`, `CmaEsSampler()`)                                             | **5.3x** |
| **sep-CMA-ES** (`pop=15`)                   | **50D Rosenbrock** (min, `n_trials=500`)                                   | `745 ms` (`30459.3`, `GarsSampler(algorithm="sep-cmaes")`)                         | `1736 ms` (`23175.8`, `CmaEsSampler(use_separable_cma=True)`)                   | **2.3x** |
| **Real-coded GA** (`pop=50`)                | **10D Rastrigin** (min, `n_trials=500`)                                    | `184 ms` (`28.2`, `GarsSampler(algorithm="ga", n_pop=50)`)                         | `551 ms` (`26.7`, `NSGAIISampler(population_size=50)`)                          | **3.0x** |
| **Constrained Discrete GA** (`pop=50`)      | **OptunaHub Multidim. Knapsack** (50 bin, 3 constr, max, `n_trials=500`)   | `1186 ms` (`1584.2`, `GarsSampler(n_pop=50)`, auto discrete GA)                    | `1997 ms` (`1613.6`, `NSGAIISampler(population_size=50)`)                       | **1.7x** |
| **Constrained Mixed GA** (`pop=50`)         | **Mixed Pressure Vessel** (2 int + 2 float, 3 constr, min, `n_trials=500`) | `111 ms` (`9633.0`, `GarsSampler(n_pop=50, constraints_func=...)`, auto mixed GA)  | `403 ms` (`10561.4`, `NSGAIISampler(population_size=50, constraints_func=...)`) | **3.6x** |
| **NSGA-II** (`pop=50`)                      | **10D ZDT1 2-Obj** (HV `ref=[1.1, 5.0]`, `n_trials=1000`)                  | `360 ms` (`4.950`, `GarsSampler(moo_algorithm="nsga2", n_pop=50)`)                 | `1139 ms` (`4.638`, `NSGAIISampler(population_size=50)`)                        | **3.2x** |
| **NSGA-III** (`pop=50, div=3`)              | **10D DTLZ2 3-Obj** (HV `ref=[1.5]^3`, `n_trials=500`)                     | `186 ms` (`2.363`, `GarsSampler(moo_algorithm="nsga3", n_pop=50, n_partitions=3)`) | `562 ms` (`2.367`, `NSGAIIISampler(population_size=50, dividing_parameter=3)`)  | **3.0x** |

`GarsSampler` also provides algorithms that do not have a built-in `optuna.samplers` counterpart, including `GarsSampler(algorithm="pso", pso_topology="gbest" | "lbest")` for continuous single-objective search and `GarsSampler(moo_algorithm="moead")` for decomposition-based multi-objective optimization.

Caveats: when each trial is expensive and the budget is small (`<= 50-100` trials), built-in surrogate samplers (`TPESampler`, `GPSampler`) are usually more sample-efficient; and on longer unconstrained 10D runs (`1000` trials), built-in `CmaEsSampler` reaches a lower final value (`7.7` vs `39.3`) at ~5x the runtime.

### Test

```bash
pip install "gars>=0.12.2" optuna optunahub pytest
pytest package/samplers/gars
```

### Reference

- Repository: [https://github.com/KengoA/gars](https://github.com/KengoA/gars)
- PyPI: [https://pypi.org/project/gars/](https://pypi.org/project/gars/)
