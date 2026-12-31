---
author: SwanLab
title: SwanLab Callback
description: A callback to track Optuna trials with SwanLab.
tags: [callback, swanlab, logging]
optuna_versions: [5.1.0]
license: MIT License
---

## Abstract

SwanLab is an open-source AI training experiment tracking and visualization tool that supports cloud and self-hosted usage. `SwanLabCallback` records an Optuna hyperparameter search in SwanLab: each finished trial becomes a SwanLab run, and all trials in the same study are grouped together (using the study name by default) for easy comparison.

This package provides `SwanLabCallback`, ported from the [SwanLab repository](https://github.com/SwanHubX/SwanLab) so that it can be loaded from OptunaHub.

## APIs

- `SwanLabCallback(*, log_trial_duration: bool = False, metric_name: str = "value", metric_names: Sequence[str] | None = None, **swanlab_init_kwargs: Any)`
  - `log_trial_duration`: If `True`, record the trial duration in seconds as `optuna/duration_seconds`.
  - `metric_name`: Name assigned to the optimized metric for single-objective optimization. Defaults to `"value"`.
  - `metric_names`: Names assigned to the objectives for multi-objective optimization, in the order returned by the objective function.
  - `swanlab_init_kwargs`: Extra keyword arguments forwarded to `swanlab.init`, such as `project`, `workspace`, `mode`, `config`, `tags`, `name`, and `group`. `group` defaults to the study name, and `name` defaults to `trial-{number}` (a custom `name` is suffixed with `-trial-{number}`). `config` accepts a dict or a path to a YAML/JSON file.
- `SwanLabCallback.track_in_swanlab() -> Callable`
  - Decorator that manages the lifecycle of each trial's run and lets you call `swanlab.log()` inside the objective to report intermediate metrics in real time, without calling `swanlab.init()` or `swanlab.finish()` manually. Use as `@callback.track_in_swanlab()`.

Only serial optimization (`study.optimize(n_jobs=1)`) is supported.

## Installation

```shell
pip install -U swanlab optuna
```

If you load this package through OptunaHub, install the dependencies with:

```shell
pip install optunahub
pip install -r https://hub.optuna.org/callbacks/swanlab/requirements.txt
```

## Example

### Add SwanLab callback to Optuna optimization

```python
import optuna
import optunahub


module = optunahub.load_module("callbacks/swanlab")
SwanLabCallback = module.SwanLabCallback


def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    return (lr - 0.01) ** 2


study = optuna.create_study(study_name="my-study", direction="minimize")
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo", mode="online")],
)
```

### Log intermediate metrics in real time

```python
import optuna
import optunahub
import swanlab


module = optunahub.load_module("callbacks/swanlab")
SwanLabCallback = module.SwanLabCallback

callback = SwanLabCallback(project="optuna-demo", mode="online")


@callback.track_in_swanlab()
def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    loss = 2.0
    for epoch in range(1, 11):
        loss = loss * 0.9
        swanlab.log({"loss": loss, "epoch": epoch}, step=epoch)
        trial.report(loss, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return loss


study = optuna.create_study(
    study_name="realtime-study",
    direction="minimize",
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
)
study.optimize(objective, n_trials=3, callbacks=[callback])
```

![Live logging of Optuna trials in SwanLab](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/optuna/live-logging.png)

## Others

See the SwanLab documentation for more details: [English](https://docs.swanlab.cn/en/guide_cloud/integration/integration-optuna.html) / [中文](https://docs.swanlab.cn/guide_cloud/integration/integration-optuna.html).

The original implementation is available in the SwanLab repository: [swanlab/integration/optuna.py](https://github.com/SwanHubX/SwanLab/blob/main/swanlab/integration/optuna.py).
