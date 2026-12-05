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
# Evaluate the initial population with an enqueued point and the QMC sampler.
study = optuna.create_study(
    directions=["minimize", "minimize"],
    sampler=optuna.samplers.QMCSampler(seed=42),
    study_name="test",
    storage=storage,
)
study.enqueue_trial(
    {
        "x": 0,
        "y": 0,
    }
)
study.optimize(objective, n_trials=128)

# Continue optimization with the completed trials as the initial population.
module = optunahub.load_module(
    "samplers/nsgaii_with_initial_trials",
)
mutation = PolynomialMutation(eta=20)
sampler = module.NSGAIIwITSampler(population_size=25, seed=42, mutation=mutation)

study = optuna.create_study(
    directions=["minimize", "minimize"],
    sampler=sampler,
    study_name="test",
    storage=storage,
    load_if_exists=True,
)
study.optimize(objective, n_trials=100)

optuna.visualization.plot_pareto_front(study).show()
