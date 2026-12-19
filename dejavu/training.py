"""Training and evaluation loops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from dejavu.agent import DQNAgent
from dejavu.env import GridWorldEnv
from dejavu.replay_buffer import ReplayBuffer

Policy = Callable[[np.ndarray], int]


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int = 10_000
    buffer_capacity: int = 10_000
    batch_size: int = 64
    learning_starts: int = 200
    train_every: int = 1
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 4_000
    eval_every: int = 250
    # The learning rate falls linearly to ``lr_final`` between these steps, because
    # the initial rate keeps disturbing a solved policy (see dips.py). A sudden
    # drop can stall agents that are still learning. None: constant rate.
    lr_final: float | None = 1e-4
    lr_decay_start: int = 4_000
    lr_decay_end: int = 8_000
    day_length: int = 250  # Real steps between nights, if there are nights.


@dataclass(frozen=True)
class EvalResult:
    success_rate: float
    mean_return: float
    # Steps taken / shortest path, over successful episodes only (nan if none).
    path_ratio: float


def evaluate(env: GridWorldEnv, policy: Policy, repeats: int = 1) -> EvalResult:
    """Run the policy from every possible start cell, ``repeats`` times each.

    For a greedy policy one repeat is exact: policy and environment are both
    deterministic.
    """
    successes: list[bool] = []
    returns: list[float] = []
    ratios: list[float] = []
    for start in env.start_cells * repeats:
        obs, info = env.reset(options={"start": start})
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            total += reward
            done = terminated or truncated
        successes.append(info["is_success"])
        returns.append(total)
        if info["is_success"]:
            ratios.append(env.steps / int(env.distances[start]))
    return EvalResult(
        success_rate=float(np.mean(successes)),
        mean_return=float(np.mean(returns)),
        path_ratio=float(np.mean(ratios)) if ratios else float("nan"),
    )


def epsilon_at(step: int, config: TrainConfig) -> float:
    """Linearly decayed exploration rate."""
    fraction = min(step / config.eps_decay_steps, 1.0)
    return config.eps_start + fraction * (config.eps_end - config.eps_start)


def learning_rate_at(step: int, initial: float, config: TrainConfig) -> float:
    """Initial rate, then a linear fall to the final one."""
    if config.lr_final is None or step <= config.lr_decay_start:
        return initial
    if step >= config.lr_decay_end:
        return config.lr_final
    fraction = (step - config.lr_decay_start) / (config.lr_decay_end - config.lr_decay_start)
    return initial + fraction * (config.lr_final - initial)


def train(
    env: GridWorldEnv,
    eval_env: GridWorldEnv,
    agent: DQNAgent,
    buffer: ReplayBuffer,
    config: TrainConfig,
    seed: int,
    night: Callable[[], None] | None = None,
) -> list[dict[str, float]]:
    """Run the training loop and return the evaluation history.

    ``night``, if given, is called after every ``day_length`` real steps.
    """
    history: list[dict[str, float]] = []

    def record(step: int) -> None:
        result = evaluate(eval_env, agent.act)
        history.append({"env_steps": step, **vars(result)})

    initial_lr = agent.learning_rate
    record(0)
    obs, _ = env.reset(seed=seed)
    for step in range(1, config.total_steps + 1):
        action = agent.act(obs, epsilon_at(step - 1, config))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = env.reset()[0] if terminated or truncated else next_obs

        agent.set_learning_rate(learning_rate_at(step, initial_lr, config))
        if step >= config.learning_starts and step % config.train_every == 0:
            agent.update(buffer.sample(config.batch_size))
        if night is not None and step % config.day_length == 0:
            night()
        if step % config.eval_every == 0 or step == config.total_steps:
            record(step)
    return history
