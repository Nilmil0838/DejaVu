"""Fixed-size uniform experience replay."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Batch(NamedTuple):
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray


class ReplayBuffer:
    """Ring buffer of transitions; the oldest are overwritten when full.

    Only ``terminated`` is stored. Time-limit truncation is not a property of
    the state, so the agent must still bootstrap from those transitions.
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self._data = Batch(
            obs=np.zeros((capacity, obs_dim), dtype=np.float32),
            actions=np.zeros(capacity, dtype=np.int64),
            rewards=np.zeros(capacity, dtype=np.float32),
            next_obs=np.zeros((capacity, obs_dim), dtype=np.float32),
            terminated=np.zeros(capacity, dtype=np.float32),
        )
        self._rng = np.random.default_rng(seed)
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        for array, value in zip(self._data, (obs, action, reward, next_obs, terminated)):
            array[self._next] = value
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def clear(self) -> None:
        self._next = 0
        self._size = 0

    def sample(self, batch_size: int) -> Batch:
        """Sample uniformly with replacement; returned arrays are copies."""
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        indices = self._rng.integers(self._size, size=batch_size)
        return Batch(*(array[indices] for array in self._data))
