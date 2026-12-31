---
author: Hongyuan Yu, Pufan Xu, Jiaojiao Yi, Yiding Tian, Mingrui Sun, Jiayuan Lu, Changyuan Wen
title: JANUS Sampler
description: Fit a scalar objective, use signed errors or find Pareto trade-offs with one JANUS sampler.
tags: [sampler, CMA-ES, Gauss-Newton, least squares, multi-objective optimization]
optuna_versions: [4.5.0, 5.1.0]
license: MIT License
---

## Abstract

**Use the same sampler to fit one design or find a set of trade-offs.** JANUS learns how parameter changes affect the measurements in completed trials. It uses this information to propose points within the usual population budget. A trial can return a scalar score, supply signed errors alongside that score, or return several objectives.

### A 100-dimensional search

![CMA-ES and JANUS on the shifted Sphere. The search is shown in two coordinates, with a strip of all 100 errors and a curve of best loss.](images/sphere.gif)

The target is to move all 100 coordinates to 0.5. A squared error of 1 leaves two possible directions. The signed error identifies which way to move. The animation shows seed 0, where JANUS reaches a sum of squared errors of 0.001 or less on trial 137, counting from one.

All four searches start with the same 17 points per seed. Each uses 680 trials. The table summarizes ten paired runs with seeds 0–9. The CMA-ES control uses the same sampler with model fitting and recovery disabled.

| Search | Feedback                     | Runs reaching 0.001 | Median trials to target |
| ------ | ---------------------------- | ------------------: | ----------------------: |
| CMA-ES | Total loss                   |                0/10 |                       — |
| JANUS  | Total loss                   |               10/10 |                     103 |
| JANUS  | Squared error per coordinate |                0/10 |                       — |
| JANUS  | Signed error per coordinate  |               10/10 |                     137 |

On this spherical quadratic, the scalar model also recovers the optimum to high precision. Squaring each component hides the direction of the correction.

## Installation

Use Python 3.10 or later with Git. This entry pins [JANUS 0.5.0](https://github.com/hongyuanyu/JANUS/tree/v0.5.0). The `pareto` extra provides multi-objective survivor selection.

```shell
python -m pip install optuna optunahub numpy "janus-optuna[pareto] @ git+https://github.com/hongyuanyu/JANUS.git@a9cdddf092746dd8bb1ce01846acc3720eee3005"
```

## Example

### Fit a beam to two specifications

A rectangular beam has two parameters, width and height. For a fixed length, load and material, its mass is proportional to width times height. Tip deflection varies inversely with width times height cubed. Both measurements are relative to a unit beam.

```python
import optuna
import optunahub

JanusSampler = optunahub.load_module(package="samplers/janus").JanusSampler


def beam(trial):
    width = trial.suggest_float("width", 0.5, 2.0)
    height = trial.suggest_float("height", 0.5, 2.0)
    return width * height, 1.0 / (width * height**3)


def fit(trial):
    mass, deflection = beam(trial)
    errors = [mass - 0.8, deflection - 0.5]
    trial.set_user_attr("signed_residuals", errors)
    return sum(e**2 for e in errors)


study = optuna.create_study(sampler=JanusSampler(seed=42))
study.optimize(fit, n_trials=160)
print(study.best_params, study.best_value)
```

Optuna ranks trials by the returned loss. JANUS uses the signed differences to estimate a local correction. If only a scalar is available, omit the `set_user_attr` line. The study and sampler calls stay the same.

### Choose a deflection limit after the search

Reuse `beam` and return both measurements directly. Each direction corresponds to one measurement. The returned Pareto set lets you change the deflection limit without repeating the search.

```python
front = optuna.create_study(directions=["minimize", "minimize"], sampler=JanusSampler(seed=42))
front.optimize(beam, n_trials=400)
for limit in (1.0, 0.5):
    feasible = [t for t in front.best_trials if t.values[1] <= limit]
    if feasible:
        lightest = min(feasible, key=lambda t: t.values[0])
        print(limit, lightest.params, lightest.values)
```

## APIs

- `JanusSampler(seed=42)` works with shared numerical parameters. Use one worker for reproducible sampling. Multiple study directions select Pareto search automatically.
- `x0` sets the initial mean in the original parameter units. Call `study.enqueue_trial(x0)` to evaluate that configuration first. `sigma0` sets the initial step size in normalized coordinates.
- `cma_opts={"popsize": 17}` sets the population size. `n_startup_trials` controls the number of initial independent trials.
- For a single objective, use `signed_residuals` for signed errors. Nonnegative `component_losses` and the legacy `rae` key remain supported. Keep component order and length consistent across trials.
- This version uses the NumPy-based JANUS engine in place of EvoTorch. The `JanusSampler` import is unchanged. Backend-specific settings and seeded trajectories may differ.

## Others

### Reproduce the animation

From a registry checkout, install the dependencies above and run the following commands. The CSV records the first trial reaching the target and the best loss for each run.

```shell
python -m pip install matplotlib pillow
python package/samplers/janus/example.py --stop-at-target
python package/samplers/janus/example.py --scalar --stop-at-target
python package/samplers/janus/visualize.py --runs 10 --csv sphere.csv
```

See the [method and examples](https://github.com/hongyuanyu/JANUS/tree/v0.5.0) for the underlying optimizer. The separate [JANUS for NSGA-II](https://hub.optuna.org/samplers/janus_moo/) entry provides the NSGA-II integration.

### Reference

Hongyuan Yu, Pufan Xu, Jiaojiao Yi, Yiding Tian, Mingrui Sun, Jiayuan Lu, and Changyuan Wen. 2026. [JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization](https://arxiv.org/abs/2608.22862).

### Bibtex

```
@article{yu2026janus,
    title   = {JANUS: Online Jacobian-Aligned Infill for Black-Box Optimization},
    author  = {Yu, Hongyuan and Xu, Pufan and Yi, Jiaojiao and Tian, Yiding and
               Sun, Mingrui and Lu, Jiayuan and Wen, Changyuan},
    journal = {arXiv preprint arXiv:2608.22862},
    year    = {2026}
}
```
