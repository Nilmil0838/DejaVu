from pathlib import Path

import numpy as np
import pytest
import torch

from dejavu.agent import DQNAgent
from dejavu.replay_buffer import Batch


def make_batch(terminated: float, reward: float = 1.0) -> Batch:
    return Batch(
        obs=np.tile(np.array([1, 0], dtype=np.float32), (32, 1)),
        actions=np.zeros(32, dtype=np.int64),
        rewards=np.full(32, reward, dtype=np.float32),
        next_obs=np.tile(np.array([0, 1], dtype=np.float32), (32, 1)),
        terminated=np.full(32, terminated, dtype=np.float32),
    )


def set_constant_q(net: torch.nn.Sequential, values: list[float]) -> None:
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.copy_(torch.tensor(values))


@pytest.mark.parametrize(("terminated", "expected"), [(1.0, 1.0), (0.0, 1.0 + 0.5 * 4.0)])
def test_learns_the_double_dqn_target(terminated: float, expected: float) -> None:
    agent = DQNAgent(2, 2, gamma=0.5, target_sync_every=10**9, lr=3e-3)
    # Target values favour action 1 but the online net picks action 0 at the
    # next state, so Double DQN must bootstrap from 4, not from max = 9.
    set_constant_q(agent.target_net, [4.0, 9.0])
    next_obs = torch.tensor([0.0, 1.0])
    for _ in range(1000):
        with torch.no_grad():
            agent.q_net[-1].bias.copy_(torch.tensor([5.0, -5.0]))
        agent.update(make_batch(terminated))
        assert agent.q_net(next_obs).argmax() == 0
    q = agent.q_net(torch.tensor([1.0, 0.0]))[0].item()
    assert q == pytest.approx(expected, abs=0.1)


def test_target_network_syncs_on_schedule() -> None:
    agent = DQNAgent(2, 2, target_sync_every=2)

    def synced() -> bool:
        pairs = zip(agent.q_net.parameters(), agent.target_net.parameters())
        return all(torch.equal(a, b) for a, b in pairs)

    agent.update(make_batch(1.0))
    assert not synced()
    agent.update(make_batch(1.0))
    assert synced()


def test_epsilon_controls_exploration() -> None:
    agent = DQNAgent(2, 4)
    set_constant_q(agent.q_net, [0.0, 0.0, 1.0, 0.0])
    obs = np.array([1, 0], dtype=np.float32)
    assert {agent.act(obs) for _ in range(50)} == {2}
    assert {agent.act(obs, epsilon=1.0) for _ in range(200)} == {0, 1, 2, 3}


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    agent, other = DQNAgent(2, 2, seed=0), DQNAgent(2, 2, seed=1)
    agent.update(make_batch(1.0))
    agent.save(tmp_path / "agent.pt")
    other.load(tmp_path / "agent.pt")
    # Identical weights and optimizer state imply identical further training.
    assert agent.update(make_batch(0.0)) == other.update(make_batch(0.0))
    assert other.updates == 2
    assert all(torch.equal(a, b) for a, b in zip(agent.q_net.parameters(), other.q_net.parameters()))
