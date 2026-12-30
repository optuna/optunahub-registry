---
author: Jakob Birkner Frederiksen, Jonathan Ortved Melcher, and Sune Halkjær
title: Stealthy hyperuniform sampler
description: Evenly spread but disordered starting points for Bayesian optimization, based on stealthy hyperuniform point patterns. Can also replace grid or random search on its own.
tags: [sampler, hyperuniform, initialization, warmstart, presampler, Bayesian optimization, parallel, hyperparameter optimization]
optuna_versions: [5.1.0]

license: MIT License
---

## Abstract

Most Bayesian samplers begin with a set of random trials. Random points can land almost on top of each other or leave large gaps. This package replaces them with a stealthy hyperuniform pattern, which spreads the points evenly without placing them on a grid. After the starting points, any other Optuna sampler takes over.

The pattern looks statistically the same in every direction. It therefore does not depend on whether the important directions of your problem line up with the parameter axes, which is rarely known in advance.

If you use this package, please [cite our paper](#citation).

## APIs

### `HyperuniformInitSampler`

Hyperuniform starting points, followed by another sampler.

`HyperuniformInitSampler(search_space, n_init=16, base_sampler=None, chi=0.4, seed=None)`

- `search_space`: A dictionary with the parameter names as keys and [their distributions](https://optuna.readthedocs.io/en/stable/reference/distributions.html) as values. The ranges must be the same as in your objective.
- `n_init`: Number of hyperuniform starting points. They count towards the `n_trials` you give to `study.optimize`, so `n_init=100` and `n_trials=200` gives 100 starting points and 100 trials from `base_sampler`.
- `base_sampler`: The sampler that takes over after the starting points. If `None`, it is `TPESampler(n_startup_trials=1)`. If you pass your own `TPESampler` or `GPSampler`, set `n_startup_trials=1` as well. Otherwise it may add random trials of its own.
- `chi`: How strongly the pattern is constrained. It must be above 0 and below 1/2 (below 1/3 with a single parameter). Higher values spread the points more evenly. See [Choosing `chi`](#choosing-chi).
- `seed`: Seed for the pattern and for the default `base_sampler`. With parallel workers, leave it out or give each worker a different seed. All workers still share one pattern, which is saved in the study.

### `HyperuniformSampler`

The pattern on its own, as a replacement for grid or random search.

`HyperuniformSampler(search_space, n_trials, chi=0.4, seed=0)`

- `n_trials`: Number of points in the pattern. Use the same number in `study.optimize`. Any further trials are random.
- `search_space`, `chi` and `seed`: As above.

## Installation

```shell
pip install scipy
```

or

```shell
pip install -r https://hub.optuna.org/samplers/hyperuniform/requirements.txt
```

## Example

This runs 100 hyperuniform trials, followed by 100 TPE trials.

```python
import optuna
import optunahub
 
space = {
    "x1": optuna.distributions.FloatDistribution(-5, 5),
    "x2": optuna.distributions.FloatDistribution(-5, 5),
}
 
def objective(trial):
    x1 = trial.suggest_float("x1", -5, 5)
    x2 = trial.suggest_float("x2", -5, 5)
    return x1**2 + x2**2 
 
n_init = 100
n_trials = 100
 
module = optunahub.load_module("samplers/hyperuniform")
base = optuna.samplers.TPESampler(n_startup_trials=1)  # or GPSampler
sampler = module.HyperuniformInitSampler(space, n_init=n_init, base_sampler=base, seed=42)
 
study = optuna.create_study(sampler=sampler)
study.optimize(objective, n_trials=n_init + n_trials)
```

## Others

### Choosing `chi`

The paper tests 0.3 and 0.4, and 0.4 was usually better. Only certain values can be reached for a given number of points and parameters, so the sampler uses the closest one below the limit. With few points and many parameters it can be far from what you asked for:

| Parameters | Points | `chi` used when you ask for 0.4 |
| ---------- | ------ | ------------------------------- |
| 2          | 16     | 0.400                           |
| 5          | 16     | 0.333                           |
| 5          | 100    | 0.335                           |
| 10         | 100    | 0.101                           |
| 20         | 1000   | 0.248                           |

### Limitations

- The number of starting points is fixed in advance. Failed or pruned trials leave gaps in the pattern.
- Start with a new study. The sampler raises an error if the study already has trials from another sampler.
- The paper covers 2 to 5 parameters. The sampler runs with more, but we have not tested how well it performs there.
- Categorical parameters have no natural order, so an even spread means less for them. If all your parameters are discrete and there are few combinations, a grid is the better choice.

### Citation

Lipiec, M. P., Steinhardt, C. L., Frederiksen, J. B., Halkjær, S., Melcher, J. O., & Morse, P. K. (2026). Stealthy hyperuniform sampling for hyperparameter optimisation. *Machine Learning: Science and Technology*, 7(5), 055044. [https://doi.org/10.1088/2632-2153/aeaf45](https://doi.org/10.1088/2632-2153/aeaf45)

```bibtex
@article{lipiec2026stealthy,
    title={Stealthy hyperuniform sampling for hyperparameter optimisation},
    author={Lipiec, Michal P. and Steinhardt, Charles L. and Frederiksen, Jakob B. and Halkj{\ae}r, Sune and Melcher, Jonathan O. and Morse, Peter K.},
    journal={Machine Learning: Science and Technology},
    volume={7},
    number={5},
    pages={055044},
    year={2026},
    doi={10.1088/2632-2153/aeaf45}
}
```
