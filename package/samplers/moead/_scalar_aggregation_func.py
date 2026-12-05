from collections.abc import Callable
from functools import partial
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from optuna.trial import FrozenTrial


ScalarAggregationFunc = Callable[[np.ndarray, FrozenTrial, list[float], list[float]], float]


def weighted_sum(
    weight_vector: ArrayLike,
    trial: FrozenTrial,
    reference_point: list[float],
    nadir_point: list[float],
) -> float:
    lambda_ = np.array(weight_vector)
    value = np.array(trial.values)
    ref = np.array(reference_point)
    nadir = np.array(nadir_point)
    span = nadir - ref
    span[span == 0] = 1.0
    return float(np.sum(lambda_ * (value - ref) / span))


def tchebycheff(
    weight_vector: ArrayLike,
    trial: FrozenTrial,
    reference_point: list[float],
    nadir_point: list[float],
) -> float:
    lambda_ = np.array(weight_vector)
    value = np.array(trial.values)
    ref = np.array(reference_point)
    nadir = np.array(nadir_point)
    span = nadir - ref
    span[span == 0] = 1.0
    return float(np.max(lambda_ * np.abs((value - ref) / span)))


def pbi(*, theta: float = 5.0) -> ScalarAggregationFunc:
    """Create a PBI scalarization function with a positive finite penalty coefficient."""
    if not isfinite(theta) or theta <= 0:
        raise ValueError("`theta` must be finite and greater than 0.")
    return partial(_pbi, theta=theta)


def _pbi(
    weight_vector: ArrayLike,
    trial: FrozenTrial,
    reference_point: list[float],
    nadir_point: list[float],
    *,
    theta: float,
) -> float:
    """Compute the penalty-based boundary intersection score in normalized objective space."""
    weights = np.asarray(weight_vector)
    direction = weights / np.linalg.norm(weights)
    value = np.array(trial.values)
    ref = np.array(reference_point)
    span = np.array(nadir_point) - ref
    span[span == 0] = 1.0
    offset = (value - ref) / span
    projection = float(np.dot(offset, direction))
    perpendicular_distance = float(np.linalg.norm(offset - projection * direction))
    return abs(projection) + theta * perpendicular_distance
