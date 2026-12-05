import optuna
from packaging.version import Version


_optuna_version = Version(optuna.__version__)
if _optuna_version.major == 5 and _optuna_version >= Version("5.1.0"):
    from ._scalar_aggregation_func import pbi
    from ._scalar_aggregation_func import tchebycheff
    from ._scalar_aggregation_func import weighted_sum
    from .moead import MOEADSampler
else:
    raise ImportError(
        "MOEADSampler requires Optuna 5.1 or a later 5.x release. "
        f"Found Optuna {optuna.__version__}. "
        "For Optuna v4 or v5.0, see the sampler README for the registry commit to use "
        "with optunahub.load_module(..., ref=...). "
        "https://hub.optuna.org/samplers/moead/#using-an-older-optuna-version"
    )


__all__ = ["MOEADSampler", "pbi", "tchebycheff", "weighted_sum"]
