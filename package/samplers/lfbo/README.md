---
author: Tathya Sharma
title: Likelihood-free Bayesian Optimization (LFBO) Sampler
description: Bayesian optimization that replaces the surrogate model with a weighted scikit-learn classifier. Includes BORE as a special case and supports mixed search spaces.
tags: [sampler, Bayesian optimization, classification, density ratio estimation, LFBO, BORE]
optuna_versions: [4.9.0, 5.1.0]
license: MIT License
---

## Abstract

This package brings likelihood-free Bayesian optimization (LFBO, Song et al., ICML 2022) to Optuna. Standard Bayesian optimization first fits a model of the objective, such as a Gaussian process, and then builds an acquisition function on top of that model. LFBO leaves out the model and learns the acquisition function directly with a classifier.

Once `n_startup_trials` random trials are done, every new trial is chosen like this:

1. The best `gamma` fraction of the completed trials is marked as good. With the default `utility="ei"`, each good trial is weighted by how much it improves on the cutoff value.
1. A classifier learns to tell the weighted good trials apart from all completed trials.
1. `n_candidates` random points of the search space that have not been tried yet are drawn. The classifier scores them, and the point with the highest score is suggested. With probability `random_prob` (0.1 by default), one of these points is suggested at random instead, so that the search cannot get stuck on a plateau. This random step is not part of the paper (see "Difference from the paper" below).

Because of these weights, the odds `C(x) / (1 - C(x))` of an ideal classifier are proportional to the expected improvement at `x`, so the top-scoring point is the most promising one. With `utility="pi"`, all good trials get the same weight, the odds follow the probability of improvement instead, and the method is BORE (Tiao et al., ICML 2021).

You can pass any scikit-learn classifier that has `predict_proba` and whose `fit` accepts `sample_weight`. The default random forest handles numerical, categorical and mixed search spaces.

## APIs

- `LFBOSampler(search_space: dict[str, BaseDistribution] | None = None, *, utility: str = "ei", classifier: ClassifierMixin | None = None, gamma: float = 0.33, n_startup_trials: int = 10, n_candidates: int = 2048, random_prob: float = 0.1, constant_liar: bool = False, seed: int | None = None)`
  - `search_space`: The search space. If `None`, it is inferred from the completed trials.
  - `utility`: `"ei"` weights each good trial by its improvement (LFBO). `"pi"` weights all good trials equally (BORE).
  - `classifier`: A scikit-learn classifier with `predict_proba` whose `fit` accepts `sample_weight`. If `None`, a random forest is used.
  - `gamma`: The fraction of completed trials that is treated as good. The default follows the paper.
  - `n_startup_trials`: The number of completed trials to collect by random sampling before the classifier is used.
  - `n_candidates`: The number of random candidates scored by the classifier in each trial.
  - `random_prob`: The probability of suggesting a random candidate instead of the best one. See "Difference from the paper" below.
  - `constant_liar`: If `True`, running trials are treated as not good, which helps parallel optimization.
  - `seed`: Seed for the random number generator.

Limitations:

- Only single-objective optimization is supported. Constraints are not supported.
- Only completed trials are used. Pruned and failed trials are ignored.
- Parameters outside the inferred search space, such as conditional ones, are sampled at random.

## Installation

```shell
pip install -r https://hub.optuna.org/samplers/lfbo/requirements.txt
```

## Example

```python
import optuna
import optunahub


def objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -5, 5)
    n = trial.suggest_int("n", 1, 64, log=True)
    c = trial.suggest_categorical("c", ["a", "b", "c"])
    return x**2 + abs(n - 8) / 8 + (0.0 if c == "b" else 2.0)


module = optunahub.load_module(package="samplers/lfbo")
study = optuna.create_study(sampler=module.LFBOSampler(seed=42))
study.optimize(objective, n_trials=50)
print(study.best_params, study.best_value)
```

To use another classifier:

```python
from sklearn.ensemble import ExtraTreesClassifier


sampler = module.LFBOSampler(classifier=ExtraTreesClassifier(100, min_samples_leaf=2))
```

[`example.py`](https://github.com/optuna/optunahub-registry/blob/main/package/samplers/lfbo/example.py) tunes a support vector machine.

## Others

### Benchmark

Median best value after 100 trials over 10 seeds with the default settings of every sampler (Optuna 5.1.0). Lower is better and the best value in each row is bold. The first five rows are the distance to the optimum, `svm_digits` is the error rate and `gbm_cancer` is the log loss.

| Problem       | `RandomSampler` | `TPESampler` | `GPSampler`  | `LFBOSampler` (`"pi"`) | `LFBOSampler` |
| ------------- | --------------- | ------------ | ------------ | ---------------------- | ------------- |
| `branin`      | 0.198           | 0.0186       | **1.54e-05** | 0.546                  | 0.0306        |
| `hartmann6`   | 1.29            | 0.116        | **0.000194** | 0.341                  | 0.258         |
| `rosenbrock4` | 67.8            | 4.23         | **1.49**     | 12.8                   | 8.76          |
| `styblinski5` | 11.2            | 3.75         | 7.18         | 3.86                   | **3.15**      |
| `mixed`       | 0.382           | 0.0068       | **6.28e-06** | 0.516                  | 0.0178        |
| `svm_digits`  | 0.103           | 0.105        | 0.103        | **0.102**              | 0.103         |
| `gbm_cancer`  | 0.0874          | 0.0808       | 0.0792       | 0.0796                 | **0.0787**    |

`LFBOSampler` is ahead of `TPESampler` on `styblinski5` and slightly ahead on `svm_digits` and `gbm_cancer`. It is behind on the other four. The `"ei"` weighting is better than `"pi"` (BORE) on every problem except `svm_digits`.

`GPSampler` is much better on smooth low-dimensional functions and should be the first choice there. `LFBOSampler` is worth trying when the objective is rugged, or when you want to choose the classifier yourself. It takes about 0.1 to 0.2 seconds per trial, which is slower than `TPESampler`.

### Difference from the paper

The paper always suggests the best candidate. If all the startup trials land on a plateau, the classifier learns that the plateau is good and the search never leaves it. This happened with `example.py` and `seed=42`: the accuracy stayed at 0.16 for 50 trials. `random_prob=0.1` avoids this (0.95 with the same seed). Set `random_prob=0` to get the behavior of the paper.

### Relation to `samplers/synetune_sampler`

[`SyneTuneSampler`](https://hub.optuna.org/samplers/synetune_sampler/) can run the BORE implementation of Syne Tune. This package has no dependency on Syne Tune, adds the expected improvement weighting of LFBO, accepts any suitable classifier and infers the search space.

### Reference

- Jiaming Song, Lantao Yu, Willie Neiswanger and Stefano Ermon. [A General Recipe for Likelihood-free Bayesian Optimization](https://proceedings.mlr.press/v162/song22b.html). ICML 2022.
- Louis C. Tiao, Aaron Klein, Matthias W. Seeger, Edwin V. Bonilla, Cedric Archambeau and Fabio Ramos. [BORE: Bayesian Optimization by Density-Ratio Estimation](https://proceedings.mlr.press/v139/tiao21a.html). ICML 2021.
