---
author: Hiroaki Natsume
title: NSGAII sampler with Initial Trials
description: An NSGA-II sampler that warm-starts from completed trials in an existing study and uses nondominated sorting and crowding distance to select survivors.
tags: [Sampler, Multi-Objective, GA, Warmstart]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

NSGAIIwIT extends Optuna's NSGA-II sampler so a run can start from a study optimized with another sampler. Completed trials are candidates for the first parent population, so NSGA-II can build on promising solutions from earlier objective evaluations.

The initial population includes completed trials assigned to generation zero and those with no NSGAIIwIT generation assigned. If fewer than `population_size` trials are available, new evaluations fill the initial population. Once it reaches that size, subsequent trials can use the selected parents. With parallel optimization, trials already in progress can make the initial population larger than `population_size`.

After initialization, parent tournaments use dominance to choose individuals for crossover. Survivor selection uses nondominated sorting and crowding distance to retain competitive solutions and maintain diversity. For constrained studies, dominance comparisons favor feasible solutions and prefer smaller total violations among infeasible solutions.

## APIs

`NSGAIIwITSampler` accepts the same arguments as [Optuna's `NSGAIISampler`](https://optuna.readthedocs.io/en/v5.1.0/reference/samplers/generated/optuna.samplers.NSGAIISampler.html). For new constraints, set them in the objective with `Trial.set_constraint`.

Pass an Optuna `BaseMutation` instance as `mutation` to mutate selected numerical parameters. With `mutation=None`, Optuna resamples selected parameters independently. Selected categorical parameters are always resampled independently.

## Example

```python
import optuna
from optuna.samplers.nsgaii import PolynomialMutation
import optunahub


def objective(trial: optuna.Trial) -> tuple[float, float]:
    x = trial.suggest_float("x", 0, 5)
    y = trial.suggest_float("y", 0, 3)
    v0 = 4 * x**2 + 4 * y**2
    v1 = (x - 5) ** 2 + (y - 5) ** 2
    return v0, v1


storage = optuna.storages.InMemoryStorage()
study_name = "test"
directions = ["minimize", "minimize"]
seed = 42

# Evaluate the initial population with an enqueued point and the QMC sampler.
study = optuna.create_study(
    directions=directions,
    sampler=optuna.samplers.QMCSampler(seed=seed),
    study_name=study_name,
    storage=storage,
)
study.enqueue_trial(
    {
        "x": 0,
        "y": 0,
    }
)
study.optimize(objective, n_trials=128)

# Using sampling results as the initial generation
module = optunahub.load_module(
    "samplers/nsgaii_with_initial_trials",
)
mutation = PolynomialMutation(eta=20)
sampler = module.NSGAIIwITSampler(population_size=25, seed=seed, mutation=mutation)

study = optuna.create_study(
    directions=directions,
    sampler=sampler,
    study_name=study_name,
    storage=storage,
    load_if_exists=True,
)
study.optimize(objective, n_trials=100)

optuna.visualization.plot_pareto_front(study).show()
```

## Using an older Optuna version

For Optuna v4 or v5.0, load the earlier sampler by pinning the registry commit with `ref`.

```python
import optunahub


module = optunahub.load_module(
    "samplers/nsgaii_with_initial_trials",
    ref="e08a2d588fdbeb70978ce5f20c62af0a5c32835a",
)
sampler = module.NSGAIIwITSampler()
```

## Others

This sampler extends Optuna's NSGA-II implementation.

- [Mutation and crossover documentation](https://optuna.readthedocs.io/en/v5.1.0/reference/samplers/nsgaii.html)
- [License](https://github.com/optuna/optuna/blob/master/LICENSE)
