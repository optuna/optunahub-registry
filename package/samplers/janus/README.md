---
author: Hongyuan Yu, Pufan Xu, Jiaojiao Yi, Yiding Tian, Mingrui Sun, Jiayuan Lu, Changyuan Wen
title: JANUS Sampler
description: Optimize a scalar score with CMA-ES and a local quadratic model. Supply signed errors when available to guide the search directly.
tags: [sampler, CMA-ES, Gauss-Newton, least squares, evolutionary algorithm, evotorch]
optuna_versions: [4.5.0]
license: MIT License
---

## Abstract

**JANUS proposes candidates from trials you have already evaluated.** Return a single score and JANUS fits a local quadratic around the best recent point. If your objective also exposes signed errors, JANUS can estimate how each error changes with the parameters. Both approaches use slots in the existing CMA-ES population without extra objective calls.

### 100-D shifted Sphere with signed residuals

![CMA-ES and JANUS on the same 100-D shifted Sphere. JANUS uses signed errors and reaches the target at evaluation 120.](images/sphere.gif)

On this example, an error of +1 and an error of −1 have the same squared loss but call for opposite corrections. **With signed errors, JANUS reached a total loss of 0.001 or less at evaluation 120** in each of ten runs. The animation shows seed 0. The scatter plots show coordinates 1 and 100, the strips show all 100 errors at the best point, and the curve tracks the best loss.

All four runs for each seed started from the same 17 points and used 680 evaluations. The table summarizes seeds 0–9 on CPU.

| Method | Feedback                    | Median final best loss | Runs reaching 0.001 |
| ------ | --------------------------- | ---------------------: | ------------------: |
| CMA-ES | Total loss                  |                  88.48 |                0/10 |
| JANUS  | Total loss                  |                  80.20 |                0/10 |
| JANUS  | Squared loss per coordinate |                  71.88 |                0/10 |
| JANUS  | Signed error per coordinate |           1.42 × 10⁻¹² |               10/10 |

The residuals in this example are linear. These results illustrate how the available feedback affects this specific problem.

## Installation

```shell
python -m pip install optuna optunahub numpy torch evotorch
```

## Example

A scalar objective needs no extra trial attributes. Here the two parameters interact through a curved valley.

```python
import optuna
import optunahub


def objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", -2.0, 2.0)
    y = trial.suggest_float("y", -1.0, 3.0)
    return (1.0 - x) ** 2 + 100.0 * (y - x**2) ** 2


JanusSampler = optunahub.load_module(package="samplers/janus").JanusSampler
study = optuna.create_study(sampler=JanusSampler(seed=0))
study.optimize(objective, n_trials=200)
print(study.best_value, study.best_params)
```

### Choose the feedback your objective provides

- **Scalar scores** can be positive, zero or negative. The default model converts directions of positive curvature into signed surrogate residuals for a damped Gauss–Newton step. It proposes at most one candidate every four generations. If the fit is unstable or the scores are constant, CMA-ES keeps the slot.
- **Signed residuals** are useful for least squares. Record the errors before squaring them. After one population, JANUS can take a least-squares step along directions sampled so far. It also uses the fitted Jacobian for exploration once the samples span the parameter space.
- **Nonnegative losses** can be saved with `trial.set_user_attr("component_losses", losses.tolist())`. JANUS fits their square roots. The legacy key `rae` also works.

For the 100-D example, the objective supplies signed residuals like this.

```python
def sphere(trial: optuna.Trial) -> float:
    errors = [trial.suggest_float(f"x{i}", -5.0, 5.0) - 0.5 for i in range(100)]
    trial.set_user_attr("signed_residuals", errors)
    return sum(e**2 for e in errors)
```

Use a fixed order and length for the vectors. Signed residuals take priority when both attributes are present. Missing, invalid or inconsistent rows trigger the scalar model. Keep at least two numerical parameters common to every trial. Optuna samples categorical parameters and parameters outside the shared space independently.

### Start from a known configuration and stop at a target

Use `x0` to center the search on a previous solution. To score that solution first, also queue it with `study.enqueue_trial`. It counts toward the trial budget. This example uses the `sphere` objective above and stops as soon as a trial reaches the target.

```python
def stop_at_target(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    if trial.value is not None and trial.value <= 1e-3:
        study.stop()


start = {f"x{i}": 0.0 for i in range(100)}
study = optuna.create_study(sampler=JanusSampler(seed=0, x0=start))
study.enqueue_trial(start)
study.optimize(sphere, n_trials=680, callbacks=[stop_at_target])
print(len(study.trials), study.best_value)
```

### Reproduce the comparison

From a registry checkout, run the two feedback modes on the same 100-D objective. Both start with 17 random points. Add `--stop-at-target` to either example command to stop at a loss of 0.001 or less. The comparison uses the full budget. Matplotlib and Pillow are needed only for the animation. The CSV covers all four rows of the table.

```shell
python package/samplers/janus/example.py
python package/samplers/janus/example.py --scalar
python -m pip install "matplotlib>=3.7" "pillow>=9.1"
python package/samplers/janus/visualize.py --runs 10 --csv sphere.csv
```

## APIs

`JanusSampler` implements Optuna’s single-objective sampler interface. Start with `seed` and `n_startup_trials`. The remaining settings control the host, the local fit and how many candidates JANUS proposes.

### CMA-ES and initialization

- `seed` controls the independent sampler, EvoTorch and exploration draws.
- `n_startup_trials` defaults to 1. Set it to the population size for a full random first generation.
- `cma_opts={"popsize": 17}` sets the population size explicitly.
- `x0` sets the initial mean by parameter name. Unspecified coordinates start at the midpoint.
- `sigma0` sets the initial step in normalized coordinates. By default this is one sixth of the smallest normalized range.
- `independent_sampler` handles startup trials and parameters outside the shared numerical space. It defaults to `RandomSampler`.
- `n_jobs` sets the number of optimizer states. Use one worker for reproducible sequential runs.

### Local model and candidate generation

- `fuse_every` overrides the fit interval. By default, JANUS fits every generation for signed residuals and every fourth generation for scalar scores or squared losses. `gn_window` and `fuse_start` control the history length and warm-up.
- `kappa` limits the step length in CMA-ES coordinates. Set `gn_ridge` or `gn_lambda` explicitly to use the earlier regularized Jacobian fit with signed errors. These settings control ridge regularization and step damping, respectively.
- `pseudo_mode="interpolate"` is the default for scalar scores. Its automatic window holds up to `max(80, 2 * dimension, popsize)` observations. Choose `linear` for a local slope estimate. The other options are `quadratic`, `diag_quadratic`, `pca_quadratic` and `diag_pca_quadratic`.
- `pseudo_target` selects the score transform. `pca_k` sets the dimension for PCA-based models.
- `cmix_mode` selects `portfolio` (default), `candidates` or `reshape` when a residual metric is available. The first two draw inverse-curvature candidates. The last one blends curvature into the host covariance. Scalar interpolation leaves exploration to CMA-ES.
- `cmix_candidate_frac` controls the fraction of exploration candidates (default 0.4). `cmix_candidate_center` selects `mean`, `best`, `elite` or `archive`.
- `cmix_lambda` damps the inverse-curvature metric. In reshape mode, `cmix_w` controls the blend. Its automatic value depends on `cmix_w_base`, the available components and the search dimension.
- `verbose=True` enables periodic diagnostics.

## Others

See the [JANUS repository](https://github.com/hongyuanyu/JANUS) for additional examples and [JANUS for NSGA-II](https://hub.optuna.org/samplers/janus_moo/) for multi-objective studies.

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
