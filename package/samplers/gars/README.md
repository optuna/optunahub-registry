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

### Benchmark vs. Optuna Built-in Samplers

The table below compares `GarsSampler` against Optuna's built-in samplers from `optuna.samplers` (`CmaEsSampler`, `NSGAIISampler`, `NSGAIIISampler`, `TPESampler`, and `RandomSampler`) using the same `study.optimize(...)` loop across 5 seeds (`100..104`, Optuna 5.0, Python 3.12, Linux x86_64). Each cell reports mean end-to-end study runtime (including `InMemoryStorage`) and mean best value (or feasible value / hypervolume):

| Workload (`runs=5`, Optuna 5.0)                                               | `GarsSampler`                | `optuna.samplers.CmaEsSampler` | `optuna.samplers.NSGAIISampler` | `optuna.samplers.NSGAIIISampler` | `optuna.samplers.TPESampler` | `optuna.samplers.RandomSampler` |
| ----------------------------------------------------------------------------- | ---------------------------- | ------------------------------ | ------------------------------- | -------------------------------- | ---------------------------- | ------------------------------- |
| **10D Rosenbrock** (min, `n_trials=300`, `cmaes`)                             | `103 ms` (`187.8`)           | `527 ms` (`144.4`)             | `316 ms` (`4974.0`)             | —                                | `2765 ms` (`142.9`)          | `233 ms` (`55141.3`)            |
| **10D Rosenbrock** (min, `n_trials=1000`, `cmaes`)                            | `371 ms` (`39.3`)            | `1842 ms` (`7.7`)              | `1094 ms` (`342.5`)             | —                                | `16086 ms` (`83.4`)          | `737 ms` (`38116.9`)            |
| **10D Rastrigin** (multimodal min, `n_trials=500`, `ga`)                      | `174 ms` (`30.3`)            | `950 ms` (`51.9`)              | `565 ms` (`21.7`)               | —                                | `5788 ms` (`64.8`)           | `414 ms` (`94.7`)               |
| **50D Rosenbrock** (high-D min, `n_trials=500`, `sep-cmaes`)                  | `704 ms` (`14688.3`)         | `2746 ms` (`22746.6`)          | `1720 ms` (`326206.6`)          | —                                | `20783 ms` (`449570.8`)      | `1752 ms` (`2343256.5`)         |
| **OptunaHub Multidim. Knapsack** (50 bin, 3 constr, max, `n_trials=500`)      | `1201 ms` (`1596.8`)         | —                              | `2043 ms` (`1558.4`)            | —                                | `14717 ms` (`1526.0`)        | `1962 ms` (`1302.8`)            |
| **Mixed Pressure Vessel** (2 int + 2 float, 3 constr, min, `n_trials=300`)    | `92 ms` (`9447.4`)           | —                              | `283 ms` (`12671.7`)            | —                                | `2515 ms` (`7969.8`)         | `128 ms` (`18613.1`)            |
| **Mixed Pressure Vessel** (2 int + 2 float, 3 constr, min, `n_trials=1000`)   | `217 ms` (`7426.3`)          | —                              | `830 ms` (`7614.3`)             | —                                | —                            | `420 ms` (`15765.3`)            |
| **10D ZDT1 2-Obj MOO** (HV `ref=[1.1, 5.0]`, `n_trials=300`, `nsga2`)         | `164 ms` (`3.915`)           | —                              | `373 ms` (`4.087`)              | `378 ms` (`4.021`)               | `9627 ms` (`4.074`)          | `266 ms` (`2.890`)              |
| **10D ZDT1 2-Obj MOO** (HV `ref=[1.1, 5.0]`, `n_trials=1000`, `nsga2`)        | `351 ms` (`4.823`)           | —                              | `1091 ms` (`4.799`)             | `1126 ms` (`4.806`)              | —                            | `935 ms` (`3.072`)              |
| **10D DTLZ2 3-Obj MOO** (HV `ref=[1.5]^3`, `n_trials=500`, `nsga3` / `moead`) | `270 ms` (`2.403` / `2.358`) | —                              | `690 ms` (`2.408`)              | `694 ms` (`2.482`)               | —                            | `496 ms` (`1.951`)              |

`GarsSampler` returns all parameters at once via `sample_relative` rather than calling `sample_independent` per parameter in Python, so it finishes faster than `RandomSampler` while still running full population updates in Rust.

If each trial takes minutes (for example, training a large model with `<= 100` trials), Optuna's built-in `TPESampler` or `GPSampler` is usually a better fit. `GarsSampler` is meant for cheaper objectives and larger trial budgets (hundreds to tens of thousands of trials) where Python sampler overhead starts to dominate.

### Test

```bash
pip install "gars>=0.12.1" optuna optunahub pytest
pytest package/samplers/gars
```

### Reference

- Repository: [https://github.com/KengoA/gars](https://github.com/KengoA/gars)
- PyPI: [https://pypi.org/project/gars/](https://pypi.org/project/gars/)
