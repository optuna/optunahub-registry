---
author: Hiroaki Natsume
title: NSGAII sampler with Initial Trials
description: NSGA-II sampler with warm-start support.
tags: [Sampler, Multi-Objective, GA, Warmstart]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

NSGAIIwIT supports warm-starting NSGA-II with results from an existing study. Completed trials from any sampler are candidates for the first parent population.

The initial population consists of completed trials with generation zero or no NSGAIIwIT generation assigned. When the initial population reaches `population_size`, the next trial can use the selected parents. With parallel optimization, the initial population can exceed `population_size` while workers finish their trials.

Optuna 5.1 or a later 5.x release is required. The sampler uses Optuna's generation tracking after the initial population, and runs crossover and mutation with Optuna's operators.

Parent tournaments and elite selection follow Optuna's NSGA-II. Optuna uses dominance in parent tournaments and crowding distance in elite selection.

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
