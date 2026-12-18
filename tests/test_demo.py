import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from dejavu.dreams import NightConfig
from dejavu.env import WALL, GridWorldEnv
from dejavu.recording import DayRecord, record_training
from dejavu.visual import HEIGHT, WIDTH, Renderer, day_frames, night_frames


@pytest.fixture(scope="module")
def records() -> list[DayRecord]:
    result: list[DayRecord] = []
    config = NightConfig(agent_updates=20, model_updates=300, n_dreams=50, horizon=3)
    record_training(0, 2, config, result.append)
    return result


def test_recording_matches_the_real_grid(records: list[DayRecord]) -> None:
    grid = GridWorldEnv(layout_seed=0).grid
    assert [r.day for r in records] == [1, 2]
    for record in records:
        # Every real step of the day is recorded exactly once.
        assert sum(len(episode) - 1 for episode in record.episodes) == 250
        for episode in record.episodes:
            moves = np.abs(np.diff(np.array(episode), axis=0)).sum(axis=1)
            assert moves.max() <= 1
            assert all(grid[cell] != WALL for cell in episode)


def test_recorded_dreams_have_steps_and_stay_within_the_horizon(records: list[DayRecord]) -> None:
    assert records[1].dreams
    assert all(2 <= len(path) <= 4 for path in records[1].dreams)
    assert 0 <= records[1].dream_accuracy <= 1


def test_frames_show_the_requested_amount(records: list[DayRecord]) -> None:
    assert len(list(day_frames(records[0], 30))) == 30
    assert len(list(day_frames(records[0], 10_000))) == 250
    frames = list(night_frames(records[1], rounds=2, at_once=5))
    assert all(len(frame.trails) == 5 for frame in frames)


def test_day_and_night_frames_render(records: list[DayRecord]) -> None:
    renderer = Renderer(GridWorldEnv(layout_seed=0).grid, total_days=2, dreams_note="note")
    renderer.history = [0.25, 0.5]
    pictures = []
    for frames in (day_frames(records[1], 5), night_frames(records[1], 1, 5)):
        surface = pygame.Surface((WIDTH, HEIGHT))
        renderer.draw(surface, list(frames)[-1])
        pictures.append(pygame.surfarray.array3d(surface))
    assert not np.array_equal(*pictures)
