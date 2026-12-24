from __future__ import annotations

import numpy as np
import optuna
import optunahub
import pytest


pytest.importorskip("torch")
pytest.importorskip("evotorch")


JanusSampler = optunahub.load_local_module(
    package="samplers/janus", registry_root="package/"
).JanusSampler


def objective(trial: optuna.Trial) -> float:
    x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(4)])
    residuals = (x - 0.5) ** 2
    trial.set_user_attr("component_losses", residuals.tolist())
    return float(residuals.sum())


def test_sampler_runs_single_objective() -> None:
    n_trials = 60
    sampler = JanusSampler(seed=0, n_startup_trials=8, fuse_start=12)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    assert len(study.trials) == n_trials
    assert study.best_value is not None
    assert set(study.best_params.keys()) == {f"x{i}" for i in range(4)}
    assert sampler.optimizer_dict[0]._n_injected > 0


def test_early_signed_step_in_a_partial_span() -> None:
    # Four sites identify a plane in five dimensions. The target lies in it.
    def objective(trial: optuna.Trial) -> float:
        x = np.array([trial.suggest_float(f"x{i}", -2.0, 2.0) for i in range(5)])
        errors = x - [0.25, 0.5, 0.0, 0.0, 0.0]
        trial.set_user_attr("signed_residuals", errors.tolist())
        return float(errors @ errors)

    sampler = JanusSampler(seed=9, cma_opts={"popsize": 4}, n_startup_trials=4, kappa=100)
    study = optuna.create_study(sampler=sampler)
    for x, y in [(1, 1), (1, -1), (-1, -1), (-1, -1)]:
        study.enqueue_trial({"x0": x, "x1": y, "x2": 0.0, "x3": 0.0, "x4": 0.0})
    study.optimize(objective, n_trials=5)
    assert study.trials[4].value == pytest.approx(0.0, abs=1e-10)
    assert sampler.optimizer_dict[0]._last_JtJ is None


def test_signed_residuals_preserve_direction() -> None:
    # Squaring all four corners gives identical observations. Signed residuals
    # make the linear map identifiable and the exact Gauss-Newton step goes to zero.
    def corners(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_float("y", -2, 2)
        trial.set_user_attr("signed_residuals", [x, y])
        return x**2 + y**2

    sampler = JanusSampler(
        seed=3,
        cma_opts={"popsize": 4},
        n_startup_trials=4,
        gn_ridge=0.0,
        gn_lambda=0.0,
        fuse_start=4,
        fuse_every=1,
        kappa=100.0,
    )
    study = optuna.create_study(sampler=sampler)
    for x in (-1, 1):
        for y in (-1, 1):
            study.enqueue_trial({"x": x, "y": y})
    study.optimize(corners, n_trials=5)
    assert study.trials[4].value == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("mode", ["signed", "mixed", "invalid", "ragged", "negative", "legacy"])
def test_reproducible_search(mode: str) -> None:
    import torch

    def evaluate(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_int("y", -3, 3)
        trial.suggest_categorical("category", ["a", "b"])
        if trial.number == 0:
            trial.suggest_float("conditional", 0, 1)
        if mode == "signed" or (mode == "mixed" and trial.number % 2):
            trial.set_user_attr("signed_residuals", [x, y])
        elif mode == "ragged":
            trial.set_user_attr("component_losses", [x**2] if trial.number % 2 else [x**2, y**2])
        elif mode == "invalid":
            trial.set_user_attr("component_losses", ["invalid"])
        elif mode == "negative":
            trial.set_user_attr("component_losses", [-1, y**2])
        else:
            trial.set_user_attr("rae", [x**2, y**2])
        return -(x**2 + y**2)

    def run() -> list[dict[str, object]]:
        sampler = JanusSampler(seed=7, fuse_start=12, fuse_every=2)
        study = optuna.create_study(sampler=sampler, direction="maximize")
        study.optimize(evaluate, n_trials=48)
        optimizer = sampler.optimizer_dict[0]
        if mode in ("signed", "legacy"):
            assert optimizer._n_injected > 0 and optimizer._n_cmix > 0
            assert optimizer._last_pseudo_mode == "gn_residual"
        else:
            assert optimizer._n_cmix == 0
            assert optimizer._last_pseudo_mode in ("interpolate", None)
        return [trial.params for trial in study.trials]

    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    first = run()
    assert torch.equal(torch_state, torch.random.get_rng_state())
    np.testing.assert_equal(numpy_state, np.random.get_state())
    assert first == run()


def test_archive_minimizes_squared_errors() -> None:
    sampler = JanusSampler(seed=0, n_startup_trials=2)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=3)
    optimizer = sampler.optimizer_dict[0]
    optimizer._signed = True
    optimizer._win_x = [np.array([x]) for x in range(3)]
    optimizer._win_r = [np.array(row) for row in ([-1, 1], [-2, 2], [0, 3])]
    assert sorted(x.item() for x in optimizer._archive_centers(2)) == [0, 2]


@pytest.mark.parametrize("mode", ["interpolate", "linear"])
def test_sampler_falls_back_without_component_losses(mode: str) -> None:
    n_trials = 60

    def objective_scalar(trial: optuna.Trial) -> float:
        x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(4)])
        return float(((x - 0.5) ** 2).sum())

    sampler = JanusSampler(seed=1, n_startup_trials=8, fuse_start=12, pseudo_mode=mode)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective_scalar, n_trials=n_trials)

    assert len(study.trials) == n_trials
    assert study.best_value is not None
    assert sampler.optimizer_dict[0]._n_injected > 0
    assert sampler.optimizer_dict[0]._last_pseudo_mode == mode


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_scalar_step_uses_only_completed_scores(direction: str) -> None:
    # A rotated quadratic with a negative offset. There are no per-trial attributes.
    calls = 0

    def scalar(trial: optuna.Trial) -> float:
        nonlocal calls
        calls += 1
        x = trial.suggest_float("x", -2, 2) - 0.25
        y = trial.suggest_float("y", -2, 2) + 0.5
        loss = (x + y) ** 2 + 3 * (x - y) ** 2 - 20
        return loss if direction == "minimize" else -loss

    sampler = JanusSampler(
        seed=11,
        cma_opts={"popsize": 6},
        n_startup_trials=6,
        fuse_every=1,
        fuse_start=6,
        kappa=100.0,
    )
    study = optuna.create_study(sampler=sampler, direction=direction)
    study.optimize(scalar, n_trials=7)
    optimizer = sampler.optimizer_dict[0]
    assert calls == 7
    assert optimizer._n_injected == 1 and optimizer._n_cmix == 0
    assert optimizer._last_pseudo_mode == "interpolate"
    assert study.trials[-1].params == pytest.approx({"x": 0.25, "y": -0.5}, abs=1e-4)


def test_scalar_abstains_on_flat_scores() -> None:
    def flat(trial: optuna.Trial) -> float:
        trial.suggest_float("x", -1, 1)
        trial.suggest_float("y", -1, 1)
        return -5.0

    sampler = JanusSampler(seed=12, fuse_every=1, fuse_start=6)
    study = optuna.create_study(sampler=sampler)
    study.optimize(flat, n_trials=24)
    opt = sampler.optimizer_dict[0]
    assert opt._n_injected == opt._n_cmix == 0
    assert opt._last_JtJ is None


def test_missing_residual_clears_the_previous_exploration_metric() -> None:
    def changing(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_float("y", -2, 2)
        if trial.number < 12:
            trial.set_user_attr("signed_residuals", [x, y])
        return x**2 + y**2

    sampler = JanusSampler(seed=10, cma_opts={"popsize": 6}, fuse_every=2, fuse_start=6)
    study = optuna.create_study(sampler=sampler)
    study.optimize(changing, n_trials=13)
    opt = sampler.optimizer_dict[0]
    assert opt._last_pseudo_mode == "gn_residual"
    previous = opt._n_cmix
    study.optimize(changing, n_trials=6)
    assert opt._last_JtJ is None and opt._n_cmix == previous
    study.optimize(changing, n_trials=6)
    assert opt._last_pseudo_mode == "interpolate" and opt._n_cmix == previous


def test_completed_points_are_batched_once() -> None:
    sampler = JanusSampler(seed=5, cma_opts={"popsize": 4}, n_startup_trials=10)
    study = optuna.create_study(sampler=sampler)

    def score(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1, 1, step=0.25)
        y = trial.suggest_int("y", -4, 4, step=2)
        return x**2 + y**2

    # Two complete populations plus two points left for the next update.
    study.optimize(score, n_trials=11)
    opt = sampler.optimizer_dict[0]
    assert opt._generation == 2
    assert set(opt._unbatched) == {8, 9}
    study.optimize(score, n_trials=2)
    assert opt._generation == 3
    assert not opt._unbatched
    assert len(opt._win_x) == 12
    assert all(t.params["x"] * 4 % 1 == 0 and t.params["y"] % 2 == 0 for t in study.trials)
