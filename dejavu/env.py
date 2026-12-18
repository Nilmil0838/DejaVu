"""Seeded GridWorld with walls, terminal hazards and one goal."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np

Cell = tuple[int, int]

EMPTY, WALL, HAZARD, GOAL = 0, 1, 2, 3
MOVES: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


class GridWorldEnv(gym.Env[np.ndarray, int]):
    """Reach the goal from a random start cell without stepping on a hazard.

    The layout is fixed by ``layout_seed``, so the observation is only the
    agent's cell, one-hot encoded (``size * size`` floats). Moving into a wall
    or the border leaves the agent in place.
    """

    metadata = {"render_modes": []}

    STEP_REWARD = -0.01
    GOAL_REWARD = 1.0
    HAZARD_REWARD = -1.0

    def __init__(
        self,
        size: int = 8,
        n_walls: int = 10,
        n_hazards: int = 5,
        max_steps: int = 50,
        layout_seed: int = 0,
    ) -> None:
        if size < 2 or n_walls < 0 or n_hazards < 0 or max_steps < 1:
            raise ValueError("invalid GridWorld dimensions")
        if n_walls + n_hazards + 2 > size * size:
            raise ValueError("too many walls and hazards for the grid size")
        self.size = size
        self.max_steps = max_steps
        self.observation_space = gym.spaces.Box(0.0, 1.0, (size * size,), np.float32)
        self.action_space = gym.spaces.Discrete(len(MOVES))
        self.grid, self.distances = self._generate_layout(n_walls, n_hazards, layout_seed)
        self.start_cells: list[Cell] = [
            (int(r), int(c)) for r, c in np.argwhere(self.grid == EMPTY)
        ]
        self.agent: Cell = self.start_cells[0]
        self.steps = 0

    def _generate_layout(
        self, n_walls: int, n_hazards: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample layouts until every empty cell has a safe path to the goal."""
        rng = np.random.default_rng(seed)
        for _ in range(10_000):
            cells = rng.permutation(self.size * self.size)
            grid = np.full(self.size * self.size, EMPTY, dtype=np.int8)
            grid[cells[0]] = GOAL
            grid[cells[1 : 1 + n_walls]] = WALL
            grid[cells[1 + n_walls : 1 + n_walls + n_hazards]] = HAZARD
            grid = grid.reshape(self.size, self.size)
            distances = self._goal_distances(grid)
            if np.all(distances[grid == EMPTY] > 0):
                return grid, distances
        raise ValueError("no solvable layout found; use fewer walls or hazards")

    def _goal_distances(self, grid: np.ndarray) -> np.ndarray:
        """Shortest safe path length from each cell to the goal (-1: none)."""
        distances = np.full(grid.shape, -1, dtype=np.int64)
        row, col = np.argwhere(grid == GOAL)[0]
        goal = (int(row), int(col))
        distances[goal] = 0
        queue = deque([goal])
        while queue:
            cell = queue.popleft()
            for dr, dc in MOVES:
                nxt = (cell[0] + dr, cell[1] + dc)
                if self._inside(nxt) and grid[nxt] == EMPTY and distances[nxt] < 0:
                    distances[nxt] = distances[cell] + 1
                    queue.append(nxt)
        return distances

    def _inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size

    def _observation(self) -> np.ndarray:
        obs = np.zeros(self.size * self.size, dtype=np.float32)
        obs[self.agent[0] * self.size + self.agent[1]] = 1.0
        return obs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode; ``options={"start": (row, col)}`` fixes the start."""
        super().reset(seed=seed)
        if options and "start" in options:
            start = tuple(options["start"])
            if start not in self.start_cells:
                raise ValueError(f"{start} is not an empty cell")
            self.agent = start
        else:
            self.agent = self.start_cells[self.np_random.integers(len(self.start_cells))]
        self.steps = 0
        return self._observation(), {"is_success": False}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")
        dr, dc = MOVES[action]
        target = (self.agent[0] + dr, self.agent[1] + dc)
        if self._inside(target) and self.grid[target] != WALL:
            self.agent = target
        self.steps += 1

        tile = self.grid[self.agent]
        reward = {GOAL: self.GOAL_REWARD, HAZARD: self.HAZARD_REWARD}.get(
            int(tile), self.STEP_REWARD
        )
        terminated = bool(tile in (GOAL, HAZARD))
        truncated = not terminated and self.steps >= self.max_steps
        info = {"is_success": bool(tile == GOAL)}
        return self._observation(), reward, terminated, truncated, info
