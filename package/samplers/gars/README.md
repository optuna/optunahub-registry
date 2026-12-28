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

Each algorithm in `GarsSampler` is compared against the closest built-in sampler in `optuna.samplers`, with the same population size (and reference partitions for NSGA-III). Every pair was run on the same 20 seeds (`0..19`), so the two samplers can be compared seed by seed.

How to read the tables:

- **Median [IQR]** is the best value at the end of the run (lower is better for minimization, higher is better for maximization and hypervolume). For constrained problems it is the best feasible value.
- **Wins** counts the seeds where `GarsSampler` finished with the better result.
- **p** is a two-sided paired Wilcoxon signed-rank test over the 20 seeds. Values below 0.05 mean the difference is unlikely to be noise. Larger values mean the two samplers are statistically tied.
- **Runtime** is the mean wall-clock time of `study.optimize(...)` with `InMemoryStorage`, so it includes Optuna's own overhead.

Environment: Optuna 5.0, Python 3.12, `gars==0.12.2`, Linux x86_64.

#### Continuous, single-objective

| Algorithm                   | Workload                    | `GarsSampler`                                                                   | Built-in                               | Gars median [IQR]    | Built-in median [IQR] | Gars wins | p       | Runtime (Gars vs built-in) |
| --------------------------- | --------------------------- | ------------------------------------------------------------------------------- | -------------------------------------- | -------------------- | --------------------- | --------- | ------- | -------------------------- |
| CMA-ES                      | 10D Rosenbrock, 300 trials  | `GarsSampler(algorithm="cmaes")`                                                | `CmaEsSampler()`                       | 103.1 [62.1, 202.1]  | 88.1 [73.9, 215.3]    | 10 / 20   | 0.784   | 138 vs 553 ms (4.0x)       |
| CMA-ES                      | 10D Rosenbrock, 1000 trials | `GarsSampler(algorithm="cmaes")`                                                | `CmaEsSampler()`                       | 8.30 [7.11, 9.94]    | 8.22 [7.35, 8.67]     | 11 / 20   | 0.674   | 414 vs 2042 ms (4.9x)      |
| sep-CMA-ES                  | 50D Rosenbrock, 500 trials  | `GarsSampler(algorithm="sep-cmaes")`                                            | `CmaEsSampler(use_separable_cma=True)` | 35546 [28966, 49434] | 26588 [17704, 32951]  | 7 / 20    | 0.008   | 836 vs 1894 ms (2.3x)      |
| Real-coded GA (Gaussian)    | 10D Rastrigin, 500 trials   | `GarsSampler(algorithm="ga", n_pop=50)`                                         | `NSGAIISampler(population_size=50)`    | 23.2 [20.5, 28.2]    | 40.5 [34.1, 42.1]     | 18 / 20   | < 0.001 | 199 vs 605 ms (3.0x)       |
| Real-coded GA (SBX + poly.) | 10D Rastrigin, 500 trials   | `GarsSampler(algorithm="ga", crossover="sbx", mutation="polynomial", n_pop=50)` | `NSGAIISampler(population_size=50)`    | 28.3 [22.4, 31.8]    | 40.5 [34.1, 42.1]     | 18 / 20   | 0.002   | 207 vs 620 ms (3.0x)       |

#### Constrained

| Algorithm   | Workload                                                                  | `GarsSampler`           | Built-in                            | Gars median [IQR]       | Built-in median [IQR]     | Gars wins | p     | Runtime (Gars vs built-in) |
| ----------- | ------------------------------------------------------------------------- | ----------------------- | ----------------------------------- | ----------------------- | ------------------------- | --------- | ----- | -------------------------- |
| Discrete GA | OptunaHub multidimensional knapsack (50 items, 3 constraints), 500 trials | `GarsSampler(n_pop=50)` | `NSGAIISampler(population_size=50)` | 1603.5 [1546.2, 1660.0] | 1612.0 [1570.5, 1636.2]   | 10 / 20   | 0.985 | 1257 vs 1950 ms (1.6x)     |
| Mixed GA    | Pressure vessel (2 int + 2 float, 3 constraints), 500 trials              | `GarsSampler(n_pop=50)` | `NSGAIISampler(population_size=50)` | 8898.1 [7788.8, 9849.0] | 10666.9 [9564.0, 11756.5] | 17 / 20   | 0.002 | 132 vs 411 ms (3.1x)       |

Both constrained problems report constraints with `trial.set_constraint(...)`, so neither sampler needs `constraints_func`. The knapsack runtime is dominated by the benchmark's own evaluation and storage, which is why the speedup is smaller there.

#### Multi-objective (hypervolume)

| Algorithm | Workload                                                   | `GarsSampler`                                                  | Built-in                                                   | Gars median [IQR]    | Built-in median [IQR] | Gars wins | p       | Runtime (Gars vs built-in) |
| --------- | ---------------------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------- | -------------------- | --------------------- | --------- | ------- | -------------------------- |
| NSGA-II   | 10D ZDT1, 2 objectives, 1000 trials, ref `[1.1, 5.0]`      | `GarsSampler(moo_algorithm="nsga2", n_pop=50)`                 | `NSGAIISampler(population_size=50)`                        | 4.982 [4.930, 5.027] | 4.640 [4.607, 4.690]  | 20 / 20   | < 0.001 | 424 vs 1285 ms (3.0x)      |
| NSGA-III  | 10D DTLZ2, 3 objectives, 500 trials, ref `[1.5, 1.5, 1.5]` | `GarsSampler(moo_algorithm="nsga3", n_pop=50, n_partitions=3)` | `NSGAIIISampler(population_size=50, dividing_parameter=3)` | 2.378 [2.324, 2.475] | 2.333 [2.289, 2.398]  | 13 / 20   | 0.064   | 225 vs 683 ms (3.0x)       |

#### Algorithms without a built-in counterpart

PSO and MOEA/D have no direct equivalent in `optuna.samplers`, so they are shown next to `RandomSampler` on the same workloads and seeds. The `TPESampler` row is there as a reference point for the CMA-ES results above.

| Sampler                                                        | Workload                   | Median [IQR]         | Runtime |
| -------------------------------------------------------------- | -------------------------- | -------------------- | ------- |
| `GarsSampler(algorithm="pso", pso_topology="lbest", n_pop=24)` | 10D Rastrigin, 500 trials  | 78.3 [72.0, 84.4]    | 229 ms  |
| `RandomSampler()`                                              | 10D Rastrigin, 500 trials  | 96.0 [86.3, 101.3]   | 400 ms  |
| `GarsSampler(moo_algorithm="moead", n_pop=50)`                 | 10D ZDT1, 1000 trials (HV) | 4.649 [4.600, 4.718] | 431 ms  |
| `RandomSampler()`                                              | 10D ZDT1, 1000 trials (HV) | 3.230 [3.131, 3.281] | 819 ms  |
| `GarsSampler(moo_algorithm="moead", n_pop=50)`                 | 10D DTLZ2, 500 trials (HV) | 2.309 [2.197, 2.368] | 218 ms  |
| `TPESampler()`                                                 | 10D Rosenbrock, 300 trials | 246.9 [160.6, 620.2] | 3208 ms |

#### Summary and caveats

- On most workloads `GarsSampler` is about 2 to 5 times faster than the matched built-in sampler, and the final result is either statistically tied (CMA-ES, knapsack, NSGA-III) or better (GA on Rastrigin, pressure vessel, NSGA-II on ZDT1).
- The one case where the built-in sampler is clearly better is sep-CMA-ES on 50D Rosenbrock with 500 trials (p = 0.008). If you rely on sep-CMA-ES in high dimensions with a short budget, `CmaEsSampler(use_separable_cma=True)` is the safer choice for now.
- When each trial is expensive and the budget is small (roughly 100 trials or fewer), surrogate-based samplers such as `TPESampler` and `GPSampler` are usually more sample-efficient than any evolutionary method, including these.

### Test

```bash
pip install "gars>=0.12.2" optuna optunahub pytest
pytest package/samplers/gars
```

### Reference

- Repository: [https://github.com/KengoA/gars](https://github.com/KengoA/gars)
- PyPI: [https://pypi.org/project/gars/](https://pypi.org/project/gars/)
