import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from dejavu.env import EMPTY, GOAL, HAZARD, MOVES, WALL, GridWorldEnv


def find_move(env: GridWorldEnv, tile: int) -> tuple[tuple[int, int], int]:
    """Find a start cell and an action that leads onto the given tile."""
    for start in env.start_cells:
        for action, (dr, dc) in enumerate(MOVES):
            target = (start[0] + dr, start[1] + dc)
            if env._inside(target) and env.grid[target] == tile:
                return start, action
    raise AssertionError("no such move in this layout")


def test_gymnasium_api() -> None:
    check_env(GridWorldEnv(), skip_render_check=True)


@pytest.mark.parametrize("seed", range(20))
def test_layout_has_requested_tiles_and_is_solvable(seed: int) -> None:
    env = GridWorldEnv(layout_seed=seed)
    assert [(env.grid == t).sum() for t in (WALL, HAZARD, GOAL)] == [10, 5, 1]
    # Follow decreasing distances from every start and check the goal is reached.
    for start in env.start_cells:
        env.reset(options={"start": start})
        for expected in range(env.distances[start] - 1, -1, -1):
            r, c = env.agent
            action = next(
                a for a, (dr, dc) in enumerate(MOVES)
                if env._inside((r + dr, c + dc)) and env.distances[r + dr, c + dc] == expected
            )
            _, _, terminated, _, info = env.step(action)
        assert terminated and info["is_success"]


def test_layout_depends_only_on_layout_seed() -> None:
    assert np.array_equal(GridWorldEnv(layout_seed=3).grid, GridWorldEnv(layout_seed=3).grid)
    assert not np.array_equal(GridWorldEnv(layout_seed=3).grid, GridWorldEnv(layout_seed=4).grid)


def test_impossible_layout_is_rejected() -> None:
    with pytest.raises(ValueError):
        GridWorldEnv(size=3, n_walls=8, n_hazards=1)


@pytest.mark.parametrize(
    ("tile", "reward", "terminated", "success"),
    [(GOAL, 1.0, True, True), (HAZARD, -1.0, True, False), (EMPTY, -0.01, False, False)],
)
def test_tile_outcomes(tile: int, reward: float, terminated: bool, success: bool) -> None:
    env = GridWorldEnv()
    start, action = find_move(env, tile)
    env.reset(options={"start": start})
    _, got_reward, got_terminated, truncated, info = env.step(action)
    assert (got_reward, got_terminated, info["is_success"]) == (reward, terminated, success)
    assert not truncated


def test_walls_and_borders_block_movement() -> None:
    env = GridWorldEnv()
    start, action = find_move(env, WALL)
    before, _ = env.reset(options={"start": start})
    after, *_ = env.step(action)
    assert np.array_equal(before, after)

    env = GridWorldEnv(n_walls=0, n_hazards=0)
    start = next(cell for cell in env.start_cells if cell[0] == 0)
    before, _ = env.reset(options={"start": start})
    after, *_ = env.step(0)
    assert np.array_equal(before, after)


def test_time_limit_truncates_without_terminating() -> None:
    env = GridWorldEnv(max_steps=3)
    start, action = find_move(env, WALL)
    env.reset(options={"start": start})
    flags = [env.step(action)[2:4] for _ in range(3)]
    assert flags == [(False, False), (False, False), (False, True)]


def test_invalid_action_is_rejected() -> None:
    env = GridWorldEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(4)
