from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pytest

from .. import plot_target_over_time


def _create_study(values: list[float]) -> optuna.Study:
    study = optuna.create_study()
    for value in values:
        study.add_trial(optuna.trial.create_trial(value=value))
    return study


@pytest.mark.parametrize("log_time_scale", [False, True])
@pytest.mark.parametrize(
    "first_values, expected_final",
    [
        pytest.param([10.0, 5.0], 3.5, id="unequal"),
        pytest.param([10.0, 5.0, 4.0], 3.0, id="equal"),
    ],
)
def test_plot_target_over_time(
    first_values: list[float],
    expected_final: float,
    log_time_scale: bool,
) -> None:
    studies = [
        _create_study(first_values),
        _create_study([12.0, 6.0, 2.0]),
    ]

    fig, ax = plt.subplots()
    try:
        line = plot_target_over_time(
            studies,
            ax=ax,
            color="black",
            cumtime_func=lambda trial: float(3**trial.number),
            log_time_scale=log_time_scale,
            n_steps=2,
        )

        np.testing.assert_allclose(line.get_xdata(), [1.0, 9.0])
        np.testing.assert_allclose(line.get_ydata(), [11.0, expected_final])
    finally:
        plt.close(fig)
