import inspect

import numpy as np
import pytest

from compare import grid_settings, parse_seeds, summarize
from dejavu.env import GridWorldEnv


def test_default_size_matches_the_default_grid() -> None:
    defaults = inspect.signature(GridWorldEnv).parameters
    assert all(defaults[name].default == value for name, value in grid_settings(8).items())


def test_parse_seeds() -> None:
    assert parse_seeds("7") == [7]
    assert parse_seeds("3-5") == [3, 4, 5]


def test_summary_statistics() -> None:
    steps = np.array([0, 100, 200])
    curves = {
        "baseline": np.array([[0.0, 0.0, 0.3], [0.0, 0.3, 0.9]]),
        "replay": np.array([[0.0, 0.9, 0.9], [0.0, 0.9, 0.9]]),
        "dream": np.array([[0.0, 0.9, 1.0], [0.0, 0.8, 0.8]]),
    }
    summary = summarize(curves, steps)
    assert summary["arms"]["replay"]["mean_success"] == pytest.approx(0.6)
    assert summary["arms"]["replay"]["median_steps_to_90pct"] == 100
    assert summary["arms"]["baseline"]["seeds_reaching_90pct"] == 1
    assert summary["arms"]["baseline"]["median_steps_to_90pct"] is None
    versus = summary["dream_minus"]["replay"]
    assert versus["mean"] == pytest.approx((0.1 / 3 - 0.2 / 3) / 2)
    assert versus["seeds_dream_better"] == 1
    assert versus["ci95"][0] <= versus["mean"] <= versus["ci95"][1]
