"""Check the world model and its dreams against the true environment.

Used for reporting only; nothing here feeds back into training.
"""

from __future__ import annotations

import numpy as np

from dejavu.env import GridWorldEnv
from dejavu.replay_buffer import Batch
from dejavu.world_model import WorldModel

# Must be well below the 0.01 step cost: errors that size change the best policy.
REWARD_TOLERANCE = 0.001


def all_transitions(env: GridWorldEnv) -> Batch:
    """Every possible transition of the deterministic environment."""
    rows = []
    for start in env.start_cells:
        for action in range(int(env.action_space.n)):
            obs, _ = env.reset(options={"start": start})
            next_obs, reward, terminated, _, _ = env.step(action)
            rows.append((obs, action, reward, next_obs, terminated))
    batch = Batch(*map(np.array, zip(*rows)))
    # NumPy's default integer is 32-bit on Windows; PyTorch indexing needs 64.
    return batch._replace(actions=batch.actions.astype(np.int64))


def _correct(predicted: Batch, truth: Batch) -> np.ndarray:
    return (
        (predicted.next_obs.argmax(1) == truth.next_obs.argmax(1))
        & (predicted.terminated == truth.terminated)
        & (np.abs(predicted.rewards - truth.rewards) <= REWARD_TOLERANCE)
    )


def model_accuracy(model: WorldModel, truth: Batch) -> float:
    """Share of all transitions whose state, reward and termination are right."""
    p = model.predict(truth.obs, truth.actions)
    guess = Batch(truth.obs, truth.actions, p.rewards, p.next_obs, p.terminated)
    return float(_correct(guess, truth).mean())


def dream_accuracy(dreams: Batch, truth: Batch) -> float:
    """Share of dreamed transitions that match the real environment.

    Dreams that start in an impossible state (a wall, say) count as wrong.
    """
    if len(dreams.actions) == 0:
        return float("nan")
    index = {(int(o.argmax()), int(a)): i for i, (o, a) in enumerate(zip(truth.obs, truth.actions))}
    rows = np.array([index.get((int(o.argmax()), int(a)), -1) for o, a in zip(dreams.obs, dreams.actions)])
    matched = Batch(*(array[rows] for array in truth))
    return float(((rows >= 0) & _correct(dreams, matched)).mean())
