"""Record a real training run, one day at a time, for the visual demo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from dejavu.agent import DQNAgent
from dejavu.dreams import Dreams, Night, NightConfig
from dejavu.env import Cell, GridWorldEnv
from dejavu.model_eval import all_transitions, dream_accuracy
from dejavu.replay_buffer import ReplayBuffer
from dejavu.training import TrainConfig, evaluate, train


@dataclass(frozen=True)
class DayRecord:
    day: int
    real_steps: int
    episodes: list[list[Cell]]  # Cells visited by day, in order.
    dreams: list[list[Cell]]  # Cells visited in each dream that took a step.
    dream_accuracy: float  # Share of dreamed steps the real grid agrees with.
    success_rate: float  # Greedy success from every start cell, after the night.


class RecordingEnv(GridWorldEnv):
    """GridWorld that remembers where the agent went."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.episodes: list[list[Cell]] = []

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        result = super().reset(**kwargs)
        self.episodes.append([self.agent])
        return result

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        result = super().step(action)
        self.episodes[-1].append(self.agent)
        return result

    def take_episodes(self) -> list[list[Cell]]:
        """Return the cells visited since the last call."""
        taken = [episode for episode in self.episodes if len(episode) > 1]
        self.episodes = [[self.agent]]
        return taken


def dream_paths(dreams: Dreams, size: int) -> list[list[Cell]]:
    """Cells visited in each dream, including its start."""
    before = dreams.steps.obs.argmax(axis=2)
    after = dreams.steps.next_obs.argmax(axis=2)
    paths = []
    for i, length in enumerate(dreams.valid.sum(axis=0)):
        if length > 0:
            cells = [before[0, i], *after[:length, i]]
            paths.append([(int(c) // size, int(c) % size) for c in cells])
    return paths


def record_training(
    seed: int, days: int, config: NightConfig, on_day: Callable[[DayRecord], None]
) -> None:
    """Train a dreaming agent and call ``on_day`` after each night."""
    train_config = TrainConfig()
    train_config = TrainConfig(total_steps=days * train_config.day_length)
    env, eval_env = RecordingEnv(layout_seed=seed), GridWorldEnv(layout_seed=seed)
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, int(env.action_space.n), seed=seed)
    buffer = ReplayBuffer(train_config.buffer_capacity, obs_dim, seed=seed)
    night = Night("dream", agent, buffer, config, seed)
    truth = all_transitions(GridWorldEnv(layout_seed=seed))
    day = 0

    def night_and_record() -> None:
        nonlocal day
        night()
        day += 1
        on_day(
            DayRecord(
                day=day,
                real_steps=day * train_config.day_length,
                episodes=env.take_episodes(),
                dreams=dream_paths(night.last_dreams, env.size),
                dream_accuracy=dream_accuracy(night.last_dreams.transitions(), truth),
                success_rate=evaluate(eval_env, agent.act).success_rate,
            )
        )

    train(env, eval_env, agent, buffer, train_config, seed, night_and_record)
