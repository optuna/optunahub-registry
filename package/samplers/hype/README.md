---
author: Hiroaki Natsume
title: HypE Sampler
description: A HypE sampler for many-objective optimization that estimates hypervolume contributions with Sobol sampling. It supports constraints and warm starts.
tags: [Sampler, Multi-Objective, Many-Objective, GA, Warmstart]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

HypE (Hypervolume Estimation Algorithm) is a hypervolume-based evolutionary algorithm designed for many-objective optimization. The sampler ranks trials by dominance, accounting for constraints when specified, and fills the next population starting with the highest-ranked front. When a front is too large to fit, it repeatedly removes the trial with the smallest hypervolume contribution until the front fits.

Exact hypervolume calculations can become costly as the number of objectives grows. By default, HypESampler computes contributions exactly for up to three objectives and estimates them with Sobol quasi-Monte Carlo sampling for more objectives.

When warm-starting from an existing study, completed trials are candidates for the initial population. Parent selection begins when that population reaches `population_size`.

## APIs

- `HypESampler(*, population_size=50, n_samples=4096, mutation=None, mutation_prob=None, crossover=None, crossover_prob=0.9, hypervolume_method="auto", seed=None)`
  - `population_size`: Size of the population for the evolutionary algorithm. Default is 50.
  - `n_samples`: Number of samples for hypervolume estimation using Quasi-Monte Carlo. Should be a power of 2 for optimal Sobol sequence performance. Default is 4096.
  - `hypervolume_method`: Method for hypervolume contribution calculation. If "auto", "exact" is used when the number of objectives is 3 or less, and "estimation" is used otherwise, following the original HypE paper. If "exact", exact hypervolume calculation is always used. If "estimation", Monte Carlo estimation is always used. Default is "auto".
  - Pass an Optuna `BaseMutation` instance as `mutation` to mutate selected numerical parameters. With `mutation=None`, Optuna resamples selected parameters independently. Selected categorical parameters are always resampled independently.
  - `mutation_prob`: Probability of mutation for each parameter. If `None`, it defaults to `1.0 / n_params`.
  - `crossover`: Crossover to be applied when creating child individuals. If `None`, `UniformCrossover` is selected.
  - `crossover_prob`: Probability of crossover. Default is 0.9.
  - `seed`: Random seed for reproducibility.

### Constraints

Record constraint values with [`Trial.set_constraint`](https://optuna.readthedocs.io/en/v5.1.0/reference/generated/optuna.trial.Trial.html#optuna.trial.Trial.set_constraint). Both survival and crossover parent selection prefer feasible trials and then prefer smaller total violation among infeasible trials. HypE uses hypervolume contributions when truncating a front that does not fit in the population. Record the same constraints on the initial trials when warm-starting a constrained study.

## Installation

```
pip install scipy
```

or

```
pip install -r https://hub.optuna.org/samplers/hype/requirements.txt
```

## Example

This example optimizes WFG1 with the constraint `x0 <= 1.5`.

```python
import optuna
from optuna.samplers.nsgaii import PolynomialMutation
import optunahub

n_objs = 4
seed = 42
population_size = 50
n_trials = 1000

wfg = optunahub.load_module("benchmarks/wfg")
wfg1 = wfg.Problem(function_id=1, n_objectives=n_objs, dimension=10)


def objective(trial: optuna.Trial):
    values = wfg1(trial)
    trial.set_constraint("x0_limit", trial.params["x0"] - 1.5)
    return values


mod = optunahub.load_module("samplers/hype")
mutation = PolynomialMutation()
crossover = optuna.samplers.nsgaii.SBXCrossover()

sampler = mod.HypESampler(
    population_size=population_size,
    n_samples=4096,
    hypervolume_method="auto",
    mutation=mutation,
    crossover=crossover,
    seed=seed,
)
study = optuna.create_study(
    sampler=sampler,
    study_name=f"{sampler.__class__.__name__}",
    directions=["minimize"] * n_objs,
)
study.optimize(objective, n_trials=n_trials)
```

## Using an older Optuna version

For Optuna v4 or v5.0, load the earlier sampler by pinning the registry commit with `ref`.

```python
import optunahub


module = optunahub.load_module(
    "samplers/hype",
    ref="e08a2d588fdbeb70978ce5f20c62af0a5c32835a",
)
sampler = module.HypESampler()
```

## Reference

Johannes Bader, Eckart Zitzler; HypE: An Algorithm for Fast Hypervolume-Based Many-Objective Optimization. Evol Comput 2011; 19 (1): 45–76. [DOI](https://doi.org/10.1162/EVCO_a_00009)

## Differences from the Original Paper

### 1. Quasi-Monte Carlo Sampling

This implementation uses Quasi-Monte Carlo (QMC) with Sobol sequences instead of standard Monte Carlo sampling:

| Aspect           | Original Paper              | This Implementation                |
| ---------------- | --------------------------- | ---------------------------------- |
| Sampling Method  | Monte Carlo (pseudo-random) | Quasi-Monte Carlo (Sobol sequence) |
| Convergence Rate | O(1/√N)                     | O(1/N)                             |
| Space Coverage   | Random                      | Low-discrepancy, more uniform      |

The use of QMC allows achieving equivalent estimation accuracy with fewer samples, resulting in faster execution while maintaining solution quality. For optimal QMC performance, `n_samples` should be a power of 2 (e.g., 1024, 2048, 4096).

The original paper recommends 10000 samples for Monte Carlo estimation. However, since QMC has a faster convergence rate (O(1/N) vs O(1/√N)), fewer samples are needed to achieve equivalent accuracy:

| Samples | Monte Carlo Relative Error | QMC (Sobol) Relative Error |
| ------- | -------------------------- | -------------------------- |
| 10000   | 1/√10000 = 0.01            | 1/10000 = 0.0001           |
| 4096    | 1/√4096 ≈ 0.0156           | 1/4096 ≈ 0.000244          |
| 1024    | 1/√1024 ≈ 0.0313           | 1/1024 ≈ 0.000977          |

The default of 4096 provides a conservative balance between accuracy and computational cost.

Note: The table above shows theoretical relative comparisons between sampling methods. The optimal number of samples depends on factors such as the number of objectives, the smoothness of the objective functions, and the shape of the Pareto front. For higher accuracy requirements, consider increasing `n_samples` (e.g., 8192 or 16384).

### 2. Configurable Hypervolume Calculation Method

The original paper automatically switches between exact hypervolume calculation (for 3 or fewer objectives) and Monte Carlo estimation (for 4 or more objectives). This implementation provides the `hypervolume_method` parameter to explicitly control this behavior:

| Value        | Behavior                                                                |
| ------------ | ----------------------------------------------------------------------- |
| "auto"       | Use exact calculation for ≤3 objectives, estimation otherwise (default) |
| "exact"      | Always use exact hypervolume calculation                                |
| "estimation" | Always use QMC-based estimation                                         |

This flexibility allows users to:

- Force exact calculation for higher accuracy when computational cost is acceptable
- Force estimation for faster execution with many low-dimensional problems
- Use the paper's recommended automatic switching (default)
