---
author: Pawan Prabhashana
title: Cost-Aware Gaussian Process Sampler with Cost Cooling (CArBO)
description: A Gaussian process sampler that learns how expensive each configuration is, and optimizes the expected improvement per unit cost to find good parameters within a time budget.
tags: [sampler, Bayesian optimization, Gaussian process, cost-aware, time budget, hyperparameter optimization]
optuna_versions: [4.8.0, 4.9.0, 5.0.0, 5.1.0]
license: MIT License
---

## Abstract

Most samplers assume that every trial is equally expensive. In hyperparameter optimization, however, the training time can differ by orders of magnitude between configurations, e.g. between a random forest with 1 tree and one with 512 trees.

This package implements the sequential algorithm of [Cost-aware Bayesian Optimization](https://arxiv.org/abs/2003.10870) (CArBO) by Lee et al. on top of `optuna.samplers.GPSampler`. In addition to the objective, it models the cost of a trial, which is its duration by default, and uses it in two ways:

1. **Cost-effective initial design**: The first trials are chosen to be cheap and far from each other, so that more configurations can be evaluated before the Bayesian optimization starts.
1. **Cost cooling**: Afterwards, the sampler maximizes `EI(x) / cost(x)**alpha`, where `alpha = (budget - spent) / (budget - spent_on_initial_design)` decreases from 1 to 0. The sampler prefers cheap trials at first, and becomes the usual `GPSampler` when the budget is running out.

It supports everything `GPSampler` supports, including categorical parameters, parallel, constrained, and multi-objective optimization. The paper covers only single-objective optimization, so the last two are extensions: the cost term is applied to the acquisition function of `GPSampler` as is.

> [!NOTE]
> The unrelated `samplers/carbo` package implements *constrained adversarially robust* Bayesian optimization, which has the same abbreviation.

## APIs

- `CostAwareGPSampler(*, budget: float | None = None, cost_func: Callable[[FrozenTrial], float | None] | None = None, seed: int | None = None, independent_sampler: BaseSampler | None = None, n_startup_trials: int = 10, deterministic_objective: bool = False, constraints_func: Callable[[FrozenTrial], Sequence[float]] | None = None, warn_independent_sampling: bool = True)`
  - `budget`: Total cost to spend on the study, in the unit of `cost_func`, i.e. seconds by default. If `None`, `alpha` stays 1, which is the expected improvement per unit cost. The sampler does not stop the study, so please also set `timeout` in `study.optimize`.
  - `cost_func`: Function that returns the cost of a finished trial. The cost must be positive, or `None` if it is unknown. The duration of the trial in seconds is used by default.
  - `n_startup_trials`: Minimum number of completed trials in the initial design. If `budget` is given, the initial design also lasts until 1/8 of the budget is spent, which is the default of the paper.
  - The other arguments are the same as those of [`GPSampler`](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html).

Pruned and failed trials count towards the spent budget, but only completed trials are used to model the cost.

## Installation

```shell
$ pip install scipy torch
```

## Example

```python
import optuna
import optunahub


def objective(trial: optuna.Trial) -> float: ...


budget = 600  # seconds
module = optunahub.load_module("samplers/cost_aware_gp")
study = optuna.create_study(sampler=module.CostAwareGPSampler(budget=budget))
study.optimize(objective, timeout=budget)
```

The cost can be anything that is known after a trial, e.g. the price of the API calls:

```python
def objective(trial: optuna.Trial) -> float:
    ...
    trial.set_user_attr("price", price)
    return error_rate


sampler = module.CostAwareGPSampler(
    budget=20.0,  # dollars
    cost_func=lambda trial: trial.user_attrs.get("price"),
)
```

The duration of a trial includes the time to suggest its parameters. If the objective takes less than about a second, it is better to measure its runtime in the objective and pass it by `cost_func`.

See `example.py` for a complete example.

## Others

### Benchmark

Four scikit-learn and LightGBM classifiers (SVM, LightGBM, random forest, MLP) with 2 to 4 hyperparameters were tuned on two datasets (`digits` and one from `make_classification`). The validation loss and the CPU time of all the 342 to 1470 configurations per problem were measured in advance, so every sampler sees the same real training costs. The budget is 20 times the mean cost of a configuration. Each sampler was run with 20 seeds, which were not used during the development.

The table shows the mean rank of the best loss among the five samplers (lower is better) and its 95% bootstrap confidence interval over the seeds, after spending each fraction of the budget.

| Sampler                             | 25%               | 50%               | 75%               | 100%              |
| ----------------------------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| `RandomSampler`                     | 3.10 [2.96, 3.24] | 3.29 [3.12, 3.45] | 3.35 [3.14, 3.53] | 3.45 [3.31, 3.59] |
| `TPESampler`                        | 3.10 [2.96, 3.24] | 3.12 [2.91, 3.29] | 3.20 [3.07, 3.33] | 3.12 [2.95, 3.29] |
| `GPSampler`                         | 3.17 [3.04, 3.31] | 3.18 [3.00, 3.36] | 3.20 [3.00, 3.39] | 3.17 [2.99, 3.36] |
| `CostAwareGPSampler(budget=None)`   | 2.85 [2.66, 3.06] | 2.73 [2.50, 2.96] | 2.65 [2.49, 2.82] | 2.59 [2.42, 2.76] |
| `CostAwareGPSampler(budget=budget)` | 2.77 [2.55, 2.98] | 2.69 [2.46, 2.91] | 2.60 [2.44, 2.78] | 2.68 [2.56, 2.81] |

The next table shows the mean regret at the end of the budget, where 0% is the best configuration and 100% is the median one, and the mean number of trials in parentheses. The last column is the number of seeds in which `CostAwareGPSampler(budget=budget)` won, tied, and lost against `GPSampler`.

| Problem                       | `TPESampler` | `GPSampler` | `budget=None` | `budget=budget` | Win / tie / loss |
| ----------------------------- | -----------: | ----------: | ------------: | --------------: | ---------------: |
| SVM, digits                   |    3.6% (26) |   2.8% (30) |     0.0% (38) |       0.0% (37) |      10 / 10 / 0 |
| SVM, classification           |    8.9% (19) |  10.4% (15) |     6.5% (16) |       7.4% (16) |       10 / 7 / 3 |
| LightGBM, digits              |    2.3% (19) |   5.0% (17) |     4.7% (58) |       8.2% (40) |       8 / 1 / 11 |
| LightGBM, classification      |    8.5% (18) |  13.2% (16) |    12.7% (51) |      11.4% (42) |       12 / 0 / 8 |
| Random forest, digits         |    7.9% (16) |   6.2% (16) |     0.9% (43) |       1.6% (44) |       10 / 3 / 7 |
| Random forest, classification |   10.8% (14) |  11.8% (15) |    19.8% (62) |      20.3% (73) |       5 / 0 / 15 |
| MLP, digits                   |   10.4% (15) |  11.2% (14) |     1.3% (28) |       3.8% (24) |       14 / 2 / 4 |
| MLP, classification           |   22.2% (15) |  19.1% (14) |    10.4% (31) |      13.0% (25) |       12 / 3 / 5 |

- The cost-aware samplers complete more trials within the same budget in most problems, and won against `GPSampler` more often than they lost in 6 of the 8 problems.
- **It can hurt when only expensive configurations are good**, because the sampler spends a part of the budget on cheap ones first. This is the case for the random forest on the classification dataset, where the median cost of the configurations with a regret below 5% is 3.8 times the mean cost, the highest among all the problems. If larger is known to be better for a parameter, fixing it or using `GPSampler` is a better choice.
- The paper introduced cost cooling to mitigate this problem of the expected improvement per unit cost. No clear difference between `budget=None` and `budget=budget` was observed in this benchmark.

### Differences from the paper

- The surrogate models, i.e. a Matern 5/2 kernel with its priors, and the optimization of the acquisition function are those of `GPSampler`.
- The initial design has at least `n_startup_trials` trials, even if 1/8 of the budget is already spent.
- For parallel optimization, `GPSampler`'s handling of running trials is used instead of the batch algorithm of the paper.

### Reference

Eric Hans Lee, Valerio Perrone, Cédric Archambeau, and Matthias Seeger. Cost-aware Bayesian Optimization. arXiv preprint arXiv:2003.10870, 2020.

### Bibtex

```
@article{lee2020cost,
  title={Cost-aware {B}ayesian Optimization},
  author={Lee, Eric Hans and Perrone, Valerio and Archambeau, C{\'e}dric and Seeger, Matthias},
  journal={arXiv preprint arXiv:2003.10870},
  year={2020}
}
```
