import numpy as np
import pytest
import torch

from dejavu.agent import DQNAgent
from dejavu.dreams import Night, NightConfig, dream
from dejavu.env import GridWorldEnv
from dejavu.model_eval import all_transitions, dream_accuracy, model_accuracy
from dejavu.replay_buffer import Batch, ReplayBuffer
from dejavu.training import TrainConfig, train
from dejavu.world_model import WorldModel

SIZE = 4


def small_env() -> GridWorldEnv:
    return GridWorldEnv(size=SIZE, n_walls=2, n_hazards=1)


def as_batch(truth: Batch) -> Batch:
    types = (np.float32, np.int64, np.float32, np.float32, np.float32)
    return Batch(*(a.astype(t) for a, t in zip(truth, types)))


@pytest.fixture(scope="module")
def truth() -> Batch:
    return all_transitions(small_env())


@pytest.fixture(scope="module")
def trained_model(truth: Batch) -> WorldModel:
    model = WorldModel(SIZE**2, 4)
    for _ in range(1000):
        model.update(as_batch(truth))
    return model


def test_all_transitions_covers_every_state_action_pair(truth: Batch) -> None:
    assert len({(o.argmax(), a) for o, a in zip(truth.obs, truth.actions)}) == 12 * 4
    assert set(truth.rewards.round(2)) == {1.0, -1.0, -0.01}
    assert np.array_equal(truth.terminated, np.abs(truth.rewards) == 1)


def test_world_model_learns_the_environment(truth: Batch, trained_model: WorldModel) -> None:
    untrained = WorldModel(SIZE**2, 4)
    untrained.update(as_batch(truth))
    assert model_accuracy(untrained, truth) < 0.5
    assert model_accuracy(trained_model, truth) == 1.0


def test_predicted_rewards_are_values_seen_in_training(truth: Batch) -> None:
    model = WorldModel(SIZE**2, 4)
    with pytest.raises(RuntimeError):
        model.predict(truth.obs, truth.actions)
    seen = as_batch(truth)
    steps_only = Batch(*(array[~truth.terminated] for array in seen))
    model.update(steps_only)
    assert set(model.predict(truth.obs, truth.actions).rewards) == {np.float32(-0.01)}
    model.update(seen)
    assert set(model.reward_values) == {np.float32(r) for r in (-0.01, 1.0, -1.0)}


def test_too_many_distinct_rewards_are_rejected(truth: Batch) -> None:
    with pytest.raises(ValueError):
        WorldModel(SIZE**2, 4, max_rewards=2).update(as_batch(truth))


def test_creating_a_model_leaves_the_global_rng_alone() -> None:
    before = torch.random.get_rng_state()
    WorldModel(4, 2)
    assert torch.equal(before, torch.random.get_rng_state())


def test_dreams_are_connected_and_stop_at_terminal_states(
    truth: Batch, trained_model: WorldModel
) -> None:
    config = NightConfig(horizon=12)
    starts = truth.obs[::4]
    dreams = dream(DQNAgent(SIZE**2, 4), trained_model, starts, config, np.random.default_rng(0))
    steps, valid = dreams
    assert valid.shape == (12, len(starts))
    assert np.array_equal(steps.obs[0], starts)
    assert np.array_equal(steps.obs[1:], steps.next_obs[:-1])
    assert (valid[1:] <= valid[:-1]).all()  # Contiguous from step 0.
    ended = steps.terminated[:-1] & valid[:-1]
    assert ended.any() and not valid[1:][ended].any()
    assert dream_accuracy(dreams.transitions(), truth) == 1.0


def test_dream_accuracy_detects_wrong_dreams(truth: Batch) -> None:
    rewards = truth.rewards.copy()
    rewards[: len(rewards) // 2] += 0.02
    assert dream_accuracy(truth._replace(rewards=rewards), truth) == 0.5


def test_unsure_model_does_not_dream() -> None:
    agent = DQNAgent(SIZE**2, 4)
    starts = np.eye(SIZE**2, dtype=np.float32)
    config = NightConfig(min_confidence=0.99)
    model = WorldModel(SIZE**2, 4)
    model.update(as_batch(all_transitions(small_env())))
    dreams = dream(agent, model, starts, config, np.random.default_rng(0))
    assert len(dreams.transitions().actions) == 0


def make_night(mode: str) -> Night:
    buffer = ReplayBuffer(1000, SIZE**2)
    for row in zip(*all_transitions(small_env())):
        buffer.add(*row)
    config = NightConfig(agent_updates=7, model_updates=300, n_dreams=20)
    return Night(mode, DQNAgent(SIZE**2, 4), buffer, config)


def test_both_night_modes_make_the_same_number_of_agent_updates() -> None:
    for mode in ("dream", "replay"):
        night = make_night(mode)
        night()
        assert night.agent.updates == 7
        assert (len(night.dream_buffer) > 0) == (mode == "dream")


def test_dreams_never_enter_the_real_buffer() -> None:
    night = make_night("dream")
    before = [a.copy() for a in night.real_buffer._data]
    night()
    night()
    assert all(np.array_equal(a, b) for a, b in zip(before, night.real_buffer._data))
    assert len(night.dream_buffer) == night.last_dreams.valid.sum()


def test_night_batches_mix_real_and_dreamed_transitions() -> None:
    night = make_night("dream")
    night()
    for buffer, reward in ((night.real_buffer, 5.0), (night.dream_buffer, -5.0)):
        buffer._data.rewards[:] = reward
    batch = night._sample(16)
    assert (batch.rewards == 5).sum() == 16
    assert (batch.rewards == -5).sum() == 48


def test_nights_follow_the_day_length() -> None:
    nights = []
    config = TrainConfig(total_steps=100, day_length=30, eval_every=100)
    agent, buffer = DQNAgent(SIZE**2, 4), ReplayBuffer(100, SIZE**2)
    train(small_env(), small_env(), agent, buffer, config, 0, lambda: nights.append(len(buffer)))
    assert nights == [30, 60, 90]
