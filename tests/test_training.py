import numpy as np
import pytest
import torch

from dejavu.agent import DQNAgent
from dejavu.env import MOVES, GridWorldEnv
from dejavu.replay_buffer import ReplayBuffer
from dejavu.training import TrainConfig, epsilon_at, evaluate, learning_rate_at, train


def run(
    seed: int, steps: int, size: int = 8, **layout: int
) -> tuple[list[dict[str, float]], DQNAgent]:
    env, eval_env = (GridWorldEnv(size=size, layout_seed=seed, **layout) for _ in range(2))
    obs_dim = size * size
    config = TrainConfig(total_steps=steps, eps_decay_steps=steps // 2)
    agent = DQNAgent(obs_dim, 4, seed=seed)
    history = train(env, eval_env, agent, ReplayBuffer(steps, obs_dim, seed), config, seed)
    return history, agent


def test_epsilon_schedule() -> None:
    config = TrainConfig(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
    assert [epsilon_at(s, config) for s in (0, 50, 100, 999)] == pytest.approx([1, 0.55, 0.1, 0.1])


def test_evaluate_scores_an_optimal_policy_perfectly() -> None:
    env = GridWorldEnv()

    def optimal(obs: np.ndarray) -> int:
        r, c = divmod(int(obs.argmax()), env.size)
        return next(
            a for a, (dr, dc) in enumerate(MOVES)
            if env._inside((r + dr, c + dc))
            and env.distances[r + dr, c + dc] == env.distances[r, c] - 1
        )

    result = evaluate(env, optimal)
    assert result.success_rate == 1.0
    assert result.path_ratio == 1.0


def test_learning_rate_schedule() -> None:
    config = TrainConfig(lr_final=0.1, lr_decay_start=100, lr_decay_end=200)
    rates = [learning_rate_at(s, 1.0, config) for s in (1, 100, 150, 200, 999)]
    assert rates == pytest.approx([1.0, 1.0, 0.55, 0.1, 0.1])
    assert learning_rate_at(999, 1.0, TrainConfig(lr_final=None)) == 1.0


@pytest.mark.parametrize(("lr_final", "expected"), [(1e-4, 1e-4), (None, 1e-3)])
def test_training_applies_the_learning_rate_schedule(
    lr_final: float | None, expected: float
) -> None:
    config = TrainConfig(total_steps=60, lr_final=lr_final, lr_decay_start=20, lr_decay_end=40)
    agent = DQNAgent(64, 4)
    train(GridWorldEnv(), GridWorldEnv(), agent, ReplayBuffer(60, 64), config, 0)
    assert agent.learning_rate == expected


def test_training_is_reproducible() -> None:
    (history_a, agent_a), (history_b, agent_b) = (run(seed=1, steps=500) for _ in range(2))
    np.testing.assert_equal(history_a, history_b)  # Treats nan as equal to nan.
    pairs = zip(agent_a.q_net.parameters(), agent_b.q_net.parameters())
    assert all(torch.equal(a, b) for a, b in pairs)


def test_short_training_solves_a_small_grid() -> None:
    history, _ = run(seed=0, steps=2000, size=4, n_walls=2, n_hazards=1)
    assert history[-1]["success_rate"] == 1.0
