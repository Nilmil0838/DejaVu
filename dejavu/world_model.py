"""Neural model of the environment, learned only from real experience."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from dejavu.replay_buffer import Batch


class Prediction(NamedTuple):
    next_obs: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    # Probability assigned to the predicted next state.
    confidence: np.ndarray


class WorldModel:
    """Predicts next state, reward and termination from a state and an action.

    States are one-hot, so next-state prediction is a classification problem.
    Predictions are snapped back to one-hot, which keeps multi-step dreams from
    drifting into states that cannot exist.

    Rewards are classified too, among the distinct values seen so far. With
    regression, errors of a few hundredths turned ordinary steps into small
    positive rewards, and the agent learned to loop in its dreams to collect them.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        max_rewards: int = 8,
        lr: float = 2e-3,
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.max_rewards = max_rewards
        self.reward_values = np.empty(0, dtype=np.float32)  # In order of discovery.
        # A forked generator keeps the agent's random stream unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(obs_dim + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, obs_dim + max_rewards + 1),
            )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        one_hot = nn.functional.one_hot(actions, self.n_actions).float()
        out = self.net(torch.cat([obs, one_hot], dim=1))
        return out[:, : self.obs_dim], out[:, self.obs_dim : -1], out[:, -1]

    def _reward_classes(self, rewards: np.ndarray) -> torch.Tensor:
        """Map rewards to class indices, registering values not seen before."""
        new = np.setdiff1d(rewards, self.reward_values)
        if len(self.reward_values) + len(new) > self.max_rewards:
            raise ValueError(f"more than {self.max_rewards} distinct rewards")
        self.reward_values = np.concatenate([self.reward_values, new])
        return torch.from_numpy((rewards[:, None] == self.reward_values).argmax(axis=1))

    def update(self, batch: Batch) -> float:
        """Take one gradient step on real transitions and return the loss."""
        reward_classes = self._reward_classes(batch.rewards)
        obs, actions, _, next_obs, terminated = map(torch.from_numpy, batch)
        state_logits, reward_logits, done_logit = self._forward(obs, actions)
        loss = (
            nn.functional.cross_entropy(state_logits, next_obs.argmax(dim=1))
            + nn.functional.cross_entropy(reward_logits, reward_classes)
            + nn.functional.binary_cross_entropy_with_logits(done_logit, terminated)
        )
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    def predict(self, obs: np.ndarray, actions: np.ndarray) -> Prediction:
        """Predict the most likely outcome for a batch of state-action pairs."""
        n_known = len(self.reward_values)
        if n_known == 0:
            raise RuntimeError("the world model has not been trained yet")
        with torch.no_grad():
            state_logits, reward_logits, done_logit = self._forward(
                torch.from_numpy(obs), torch.from_numpy(actions)
            )
            confidence, states = state_logits.softmax(dim=1).max(dim=1)
            reward_classes = reward_logits[:, :n_known].argmax(dim=1)
        return Prediction(
            next_obs=np.eye(self.obs_dim, dtype=np.float32)[states.numpy()],
            rewards=self.reward_values[reward_classes.numpy()],
            terminated=(done_logit > 0).numpy(),
            confidence=confidence.numpy(),
        )
