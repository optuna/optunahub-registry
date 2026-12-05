---
author: Hiroaki Natsume
title: SPEAII sampler
description: A SPEA-II sampler that maintains an archive of nondominated solutions using dominance strength and objective-space density. It supports constrained optimization and warm starts from completed trials.
tags: [Sampler, Multi-Objective, Warmstart, GA]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

SPEA-II (Strength Pareto Evolutionary Algorithm 2) maintains an external archive of solutions to use as parents for future generations. Its fitness measure combines dominance strength with an estimate of local density in objective space.

An individual's strength is the number of solutions it dominates. SPEA-II uses the strengths of the individuals that dominate a solution to calculate its raw fitness. The archive first retains nondominated solutions. It fills unused slots by fitness or removes solutions from crowded regions when it exceeds `archive_size`. In constrained optimization, dominance comparisons prioritize feasibility and smaller total constraint violations.

When warm-starting from an existing study, completed trials are eligible for the initial archive. Parent selection begins when the initial population reaches `population_size`. In parallel runs, trials already in progress can increase the size of the initial population.

## APIs

- `SPEAIISampler(*, population_size=50, archive_size=None, mutation=None, mutation_prob=None, crossover=None, crossover_prob=0.9, seed=None)`
  - `archive_size` sets the size of the external archive and defaults to `population_size`. It must be at least the number of parents required by the crossover operator.
  - Pass an Optuna `BaseMutation` instance as `mutation` to mutate selected numerical parameters. With `mutation=None`, Optuna resamples selected parameters independently. Selected categorical parameters are always resampled independently.
  - See the [Optuna NSGAIISampler reference](https://optuna.readthedocs.io/en/v5.1.0/reference/samplers/generated/optuna.samplers.NSGAIISampler.html) for the other arguments.

### Constraints

Record constraint values with [`Trial.set_constraint`](https://optuna.readthedocs.io/en/v5.1.0/reference/generated/optuna.trial.Trial.html#optuna.trial.Trial.set_constraint) in the objective. A trial is feasible if all its constraint values are zero or less. Both archive selection and crossover tournaments prefer feasible trials and then prefer smaller total violation among infeasible trials. Record the same constraints on the initial trials when warm-starting a constrained study.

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


module = optunahub.load_module(
    "samplers/speaii",
)
mutation = PolynomialMutation(eta=20)
sampler = module.SPEAIISampler(population_size=50, archive_size=50, mutation=mutation)

study = optuna.create_study(
    sampler=sampler,
    directions=["minimize", "minimize"],
)
study.optimize(objective, n_trials=1000)

optuna.visualization.plot_pareto_front(study).show()
```

## Using an older Optuna version

For Optuna v4 or v5.0, load the earlier sampler by pinning the registry commit with `ref`.

```python
import optunahub


module = optunahub.load_module(
    "samplers/speaii",
    ref="e08a2d588fdbeb70978ce5f20c62af0a5c32835a",
)
sampler = module.SPEAIISampler()
```

## Reference

Zitzler, E., Laumanns, M., and Thiele, L. (2001). [SPEA2: Improving the Strength Pareto Evolutionary Algorithm](https://www.research-collection.ethz.ch/items/f42ec779-578b-4233-82d6-4034fa9a44f4). TIK Report 103.
