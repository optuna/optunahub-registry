---
author: Hiroaki Natsume
title: MOEA/D sampler
description: A MOEA/D sampler that optimizes weighted subproblems by sharing solutions with neighbors. It supports constrained optimization and warm starts.
tags: [Sampler, Multi-Objective Optimization, Evolutionary Algorithms]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

MOEA/D (Multi-Objective Evolutionary Algorithm based on Decomposition) solves a multi-objective problem as a collection of scalar subproblems. Each subproblem uses a weight vector to represent a different trade-off among the objectives. The sampler selects crossover parents from subproblems with nearby weights and compares their solutions when updating the representative for each subproblem.

The weight vectors are evenly spaced for two objectives and generated from normalized Sobol points for more objectives. The sampler supports Tchebycheff, weighted-sum, and penalty-based boundary intersection (PBI) scalarization.

When warm-starting from an existing study, completed trials are candidates for the initial parents. Once at least `population_size` trials are available, MOEA/D selects a parent for each weight vector by comparing total constraint violation and then the scalarized objective value.

It may not work well with multi-threading. Check results carefully.

## APIs

`MOEADSampler(*, population_size=100, n_neighbors=None, scalar_aggregation_func=tchebycheff, mutation=None, mutation_prob=None, crossover=None, crossover_prob=0.9, seed=None)`

- `n_neighbors` counts nearby weight vectors in addition to the subproblem itself. The default is `population_size // 10`, increased when necessary to provide enough parents for crossover.
- `scalar_aggregation_func` accepts a callable with the signature `(weight_vector, trial, ideal_point, nadir_point) -> float`. Lower scores are preferred. The package exports `tchebycheff` (the default), `weighted_sum`, and `pbi(theta=5.0)`, which returns a PBI callable.
- PBI scores normalized objective values as $d_1 + \theta d_2$, where $d_1$ is the distance along the weight direction and $d_2$ is the perpendicular distance. Its penalty coefficient `theta` must be positive and finite.
- `mutation` accepts an Optuna `BaseMutation` instance. With `mutation=None`, Optuna resamples selected parameters independently. Selected categorical parameters are always resampled independently.
- `crossover` accepts an Optuna `BaseCrossover` instance and defaults to `UniformCrossover(swapping_prob=0.5)`. Uniform crossover for categorical parameters uses a fixed swap probability of `0.5`.

### Constraints

Record constraint values with [`Trial.set_constraint`](https://optuna.readthedocs.io/en/v5.1.0/reference/generated/optuna.trial.Trial.html#optuna.trial.Trial.set_constraint). A trial is feasible when all constraint values are zero or less. Parent selection and neighborhood updates prefer feasible trials, then the trials with the smallest sum of positive violations. For equal violation, parent selection breaks ties randomly and neighborhood updates compare scalarized objective values.

Record the same constraints on the initial trials when warm-starting a constrained study.

## Installation

```
pip install scipy
```

or

```
pip install -r https://hub.optuna.org/samplers/moead/requirements.txt
```

## Example

```python
import optuna
from optuna.samplers.nsgaii import PolynomialMutation
import optunahub


def objective(trial: optuna.Trial) -> tuple[float, float]:
    x = trial.suggest_float("x", 0, 5)
    y = trial.suggest_float("y", 0, 3)
    trial.set_constraint("sum_limit", x + y - 5)

    v0 = 4 * x**2 + 4 * y**2
    v1 = (x - 5) ** 2 + (y - 5) ** 2
    return v0, v1


mod = optunahub.load_module("samplers/moead")
sampler = mod.MOEADSampler(
    population_size=100,
    scalar_aggregation_func=mod.pbi(theta=5.0),
    n_neighbors=20,
    mutation=PolynomialMutation(eta=20),
)
study = optuna.create_study(sampler=sampler, directions=["minimize", "minimize"])
study.optimize(objective, n_trials=1000)
```

## Using an older Optuna version

For Optuna v4 or v5.0, load the earlier sampler by pinning the registry commit with `ref`.

```python
import optunahub


module = optunahub.load_module(
    "samplers/moead",
    ref="e08a2d588fdbeb70978ce5f20c62af0a5c32835a",
)
sampler = module.MOEADSampler()
```

## Others

For more information, check out [Optuna's Medium article](https://medium.com/optuna/an-introduction-to-moea-d-and-examples-of-multi-objective-optimization-comparisons-8630565a4e89)

### Reference

Q. Zhang and H. Li,
"MOEA/D: A Multiobjective Evolutionary Algorithm Based on Decomposition," in IEEE Transactions on Evolutionary Computation, vol. 11, no. 6, pp. 712-731, Dec. 2007,
[doi: 10.1109/TEVC.2007.892759](https://doi.org/10.1109/TEVC.2007.892759).
