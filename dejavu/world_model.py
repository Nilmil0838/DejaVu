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
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 2e-3,
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        # A forked generator keeps the agent's random stream unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(obs_dim + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, obs_dim + 2),
            )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        one_hot = nn.functional.one_hot(actions, self.n_actions).float()
        out = self.net(torch.cat([obs, one_hot], dim=1))
        return out[:, : self.obs_dim], out[:, -2], out[:, -1]

    def update(self, batch: Batch) -> float:
        """Take one gradient step on real transitions and return the loss."""
        obs, actions, rewards, next_obs, terminated = map(torch.from_numpy, batch)
        state_logits, reward, done_logit = self._forward(obs, actions)
        loss = (
            nn.functional.cross_entropy(state_logits, next_obs.argmax(dim=1))
            + nn.functional.mse_loss(reward, rewards)
            + nn.functional.binary_cross_entropy_with_logits(done_logit, terminated)
        )
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    def predict(self, obs: np.ndarray, actions: np.ndarray) -> Prediction:
        """Predict the most likely outcome for a batch of state-action pairs."""
        with torch.no_grad():
            state_logits, reward, done_logit = self._forward(
                torch.from_numpy(obs), torch.from_numpy(actions)
            )
            confidence, states = state_logits.softmax(dim=1).max(dim=1)
        return Prediction(
            next_obs=np.eye(self.obs_dim, dtype=np.float32)[states.numpy()],
            rewards=reward.numpy(),
            terminated=(done_logit > 0).numpy(),
            confidence=confidence.numpy(),
        )
