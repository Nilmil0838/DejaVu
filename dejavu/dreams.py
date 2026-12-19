"""Night phase: learn the world model, dream, and train the agent on dreams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np

from dejavu.agent import DQNAgent
from dejavu.replay_buffer import Batch, ReplayBuffer
from dejavu.world_model import WorldModel

NightMode = Literal["dream", "replay"]


@dataclass(frozen=True)
class NightConfig:
    agent_updates: int = 250
    batch_size: int = 64
    model_updates: int = 500
    # Dream settings chosen with sweep.py on development seeds 0-9.
    n_dreams: int = 666
    horizon: int = 3
    # Dreams explore more than the waking agent, to visit untried actions.
    epsilon: float = 0.5
    # A dream ends before the first step the model is less sure of than this.
    min_confidence: float = 0.8
    # Share of each dream-night batch drawn from real experience.
    real_fraction: float = 0.5


class Dreams(NamedTuple):
    """Imagined trajectories, indexed ``[step, dream]``.

    ``valid`` marks real entries; a dream's valid steps are always contiguous
    from step 0.
    """

    steps: Batch
    valid: np.ndarray

    def transitions(self) -> Batch:
        """Flatten to the valid transitions only."""
        return Batch(*(array[self.valid] for array in self.steps))


def dream(
    agent: DQNAgent,
    model: WorldModel,
    starts: np.ndarray,
    config: NightConfig,
    rng: np.random.Generator,
) -> Dreams:
    """Roll the agent's epsilon-greedy policy out inside the world model."""
    obs = starts
    alive = np.ones(len(starts), dtype=bool)
    steps: list[Batch] = []
    valid: list[np.ndarray] = []
    for _ in range(config.horizon):
        explore = rng.random(len(obs)) < config.epsilon
        random_actions = rng.integers(agent.n_actions, size=len(obs))
        actions = np.where(explore, random_actions, agent.greedy_actions(obs))
        predicted = model.predict(obs, actions)
        alive = alive & (predicted.confidence >= config.min_confidence)
        steps.append(
            Batch(obs, actions, predicted.rewards, predicted.next_obs, predicted.terminated)
        )
        valid.append(alive)
        alive = alive & ~predicted.terminated
        obs = predicted.next_obs
    return Dreams(Batch(*map(np.stack, zip(*steps))), np.stack(valid))


class Night:
    """Off-line training between days.

    ``dream`` trains the agent on imagined transitions. ``replay`` is the
    control: the same number of agent updates, on real transitions.
    """

    def __init__(
        self,
        mode: NightMode,
        agent: DQNAgent,
        real_buffer: ReplayBuffer,
        config: NightConfig,
        seed: int = 0,
    ) -> None:
        if mode not in ("dream", "replay"):
            raise ValueError(f"unknown night mode: {mode}")
        self.mode = mode
        self.agent = agent
        self.real_buffer = real_buffer
        self.config = config
        self.model = WorldModel(real_buffer.obs_dim, agent.n_actions, seed=seed)
        # Holds one night of dreams; older dreams came from a worse model.
        self.dream_buffer = ReplayBuffer(
            config.n_dreams * config.horizon, real_buffer.obs_dim, seed=seed
        )
        self.last_dreams: Dreams | None = None
        self._rng = np.random.default_rng(seed)

    def __call__(self) -> None:
        n_real = self.config.batch_size
        if self.mode == "dream":
            self._dream()
            # Fall back to real data if the model was too unsure to dream at all.
            if len(self.dream_buffer) > 0:
                n_real = round(self.config.real_fraction * self.config.batch_size)
        for _ in range(self.config.agent_updates):
            self.agent.update(self._sample(n_real))

    def _sample(self, n_real: int) -> Batch:
        """Draw a batch with ``n_real`` real transitions and the rest dreamed."""
        real = self.real_buffer.sample(n_real)
        n_dreamed = self.config.batch_size - n_real
        if n_dreamed == 0:
            return real
        dreamed = self.dream_buffer.sample(n_dreamed)
        return Batch(*(np.concatenate(pair) for pair in zip(real, dreamed)))

    def _dream(self) -> None:
        for _ in range(self.config.model_updates):
            self.model.update(self.real_buffer.sample(self.config.batch_size))
        starts = self.real_buffer.sample(self.config.n_dreams).obs
        self.last_dreams = dream(self.agent, self.model, starts, self.config, self._rng)
        self.dream_buffer.clear()
        for transition in zip(*self.last_dreams.transitions()):
            self.dream_buffer.add(*transition)
