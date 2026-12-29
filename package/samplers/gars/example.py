"""Minimal working example for OptunaHub package ``samplers/gars``."""

from __future__ import annotations

import optuna
import optunahub


package_name = "samplers/gars"
test_local = False

if test_local:
    mod = optunahub.load_local_module(
        package=package_name,
        registry_root="./package",
    )
else:
    mod = optunahub.load_module(package=package_name)


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    gars_sampler_cls = mod.GarsSampler

    # 1. Continuous optimization with Rust CMA-ES
    def sphere(trial: optuna.Trial) -> float:
        xs = [trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(6)]
        return sum((x - 1.25) ** 2 for x in xs)

    study_c = optuna.create_study(
        direction="minimize",
        sampler=gars_sampler_cls(seed=42),
    )
    study_c.optimize(sphere, n_trials=120)
    print(f"Continuous CMA-ES best value: {study_c.best_value:.6f}")

    # 2. Mixed discrete/categorical + continuous constrained optimization
    use_v5_constraint = hasattr(optuna.Trial, "set_constraint")

    def mixed_obj(trial: optuna.Trial) -> float:
        k = trial.suggest_int("k", 1, 5)
        mode = trial.suggest_categorical("mode", ["fast", "accurate"])
        x = trial.suggest_float("x", 0.1, 4.0)
        if use_v5_constraint:
            trial.set_constraint("budget", float(k) + x - 6.0)
        bonus = 1.5 if mode == "accurate" else 0.0
        return -(2.0 * k + 3.0 * x + bonus)

    c_func = (
        None
        if use_v5_constraint
        else (lambda t: [float(t.params["k"]) + float(t.params["x"]) - 6.0])
    )
    study_m = optuna.create_study(
        direction="minimize",
        sampler=gars_sampler_cls(
            n_pop=16,
            crossover="sbx",
            constraints_func=c_func,
            seed=7,
        ),
    )
    study_m.optimize(mixed_obj, n_trials=80)
    print(f"Mixed constrained best value: {study_m.best_value:.4f}")

    # 3. Multi-objective optimization (NSGA-II / NSGA-III / MOEA/D)
    def bi_obj(trial: optuna.Trial) -> tuple[float, float]:
        x = trial.suggest_float("x", 0.0, 1.0)
        y = trial.suggest_float("y", 0.0, 1.0)
        f1 = x
        g = 1.0 + 9.0 * y
        f2 = g * (1.0 - (f1 / g) ** 0.5)
        return f1, f2

    study_moo = optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=gars_sampler_cls(moo_algorithm="nsga2", n_pop=20, crossover="sbx", seed=99),
    )
    study_moo.optimize(bi_obj, n_trials=100)
    print(f"Multi-objective Pareto front size: {len(study_moo.best_trials)}")


if __name__ == "__main__":
    main()
