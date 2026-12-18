import numpy as np
import pytest

from dejavu.replay_buffer import ReplayBuffer


def fill(buffer: ReplayBuffer, count: int) -> None:
    for i in range(count):
        buffer.add(np.full(2, i), i, i / 10, np.full(2, i + 1), i % 2 == 0)


def test_overwrites_oldest_when_full() -> None:
    buffer = ReplayBuffer(capacity=4, obs_dim=2)
    fill(buffer, 6)
    assert len(buffer) == 4
    assert set(buffer.sample(500).actions) == {2, 3, 4, 5}


def test_partial_buffer_never_returns_unwritten_slots() -> None:
    buffer = ReplayBuffer(capacity=100, obs_dim=2)
    buffer.add(np.ones(2), 3, 1.0, np.ones(2), False)
    assert (buffer.sample(200).actions == 3).all()


def test_transition_fields_stay_aligned() -> None:
    buffer = ReplayBuffer(capacity=8, obs_dim=2)
    fill(buffer, 20)
    batch = buffer.sample(64)
    assert np.array_equal(batch.obs[:, 0], batch.actions)
    assert np.array_equal(batch.next_obs[:, 0], batch.actions + 1)
    assert np.allclose(batch.rewards, batch.actions / 10)
    assert np.array_equal(batch.terminated, batch.actions % 2 == 0)


def test_sampling_is_seeded_and_returns_copies() -> None:
    a, b = (ReplayBuffer(capacity=8, obs_dim=2, seed=7) for _ in range(2))
    fill(a, 8)
    fill(b, 8)
    first = a.sample(16)
    assert np.array_equal(first.actions, b.sample(16).actions)
    first.obs[:] = -1
    assert (a.sample(64).obs >= 0).all()


def test_empty_buffer_raises() -> None:
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=4, obs_dim=2).sample(1)
