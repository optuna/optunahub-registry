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

- **Continuous single-objective**: IPOP `cmaes` (default), diagonal `sep-cmaes`, `pso` (`gbest` or `lbest` ring topology), and real-coded `ga` (SBX or BLX-alpha crossover, Gaussian or polynomial mutation).
- **Discrete and categorical**: integer genetic algorithm with tournament or roulette selection.
- **Mixed search spaces**: evolves categorical, integer, log-scale, stepped, and float parameters together without one-hot encoding.
- **Multi-objective**: `nsga2` (default), `nsga3`, and `moead` across discrete, continuous, and mixed spaces.
- **Constraints**: feasibility-first constraint handling (`<= 0` feasible) via `constraints_func`, Optuna 5.0 `trial.set_constraint` (including `optunahub.benchmarks.BaseProblem`), or `system_attrs["constraints"]`.

## Class or Function Names

- `GarsSampler`

## APIs

- `GarsSampler(*, search_space=None, n_pop=None, n_breed=None, n_mutate=None, algorithm="cmaes", moo_algorithm="nsga2", n_partitions=12, crossover=None, mutation="gaussian", mutation_sigma=None, pso_topology="gbest", seed=None, constraints_func=None, eliminate_duplicates=False)`
  - `search_space`: Optional `dict[str, BaseDistribution]`. If omitted, the search space is inferred from completed trials.
  - `n_pop`: Population / batch size per generation (`>= 2`). Defaults to `4 + floor(3 * ln(d))` for single-objective `"cmaes"` / `"sep-cmaes"`, and `24` for other solvers.
  - `algorithm`: Single-objective continuous solver (`"cmaes"`, `"sep-cmaes"`, `"pso"`, or `"ga"`).
  - `moo_algorithm`: Multi-objective solver when optimizing 2 or more objectives (`"nsga2"`, `"nsga3"`, or `"moead"`).
  - `n_partitions`: Number of Das-Dennis reference partitions used by `"nsga3"`.
  - `crossover`: Crossover method (`"sbx"`, `"blx_alpha"`, `"uniform"`, `"one_point"`, or `"two_point"`).
  - `mutation`: Continuous mutation method (`"gaussian"` or `"polynomial"`).
  - `mutation_sigma`: Step size / initial CMA-ES sigma normalized to `[0, 1]^d`. Defaults to `0.15` for `"cmaes"` / `"sep-cmaes"` and `0.2` otherwise.
  - `pso_topology`: PSO neighborhood topology (`"gbest"` or `"lbest"`).
  - `seed`: Random seed. Defaults to `None`.
  - `constraints_func`: Optional callable taking a `FrozenTrial` and returning a sequence of floats (`<= 0.0` means feasible).
  - `eliminate_duplicates`: If `True`, resamples duplicate candidates within a generation.

## Installation

```bash
pip install "gars>=0.12.1" optuna optunahub
```

Or from the OptunaHub requirements URL once published:

```bash
pip install -r https://hub.optuna.org/samplers/gars/requirements.txt
```

## Example

```python
import optuna
import optunahub


def objective(trial: optuna.Trial) -> float:
    xs = [trial.suggest_float(f"x{i}", -5.0, 10.0) for i in range(6)]
    return sum(100.0 * (xs[i + 1] - xs[i] ** 2) ** 2 + (1.0 - xs[i]) ** 2 for i in range(5))


mod = optunahub.load_module(package="samplers/gars")
sampler = mod.GarsSampler(seed=42)
study = optuna.create_study(direction="minimize", sampler=sampler)
study.optimize(objective, n_trials=200)
print(study.best_value, study.best_params)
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
pip install "gars>=0.12.1" optuna optunahub pytest
pytest package/samplers/gars
```

### Reference

- Repository: [https://github.com/KengoA/gars](https://github.com/KengoA/gars)
- PyPI: [https://pypi.org/project/gars/](https://pypi.org/project/gars/)
