"""Double DQN agent."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dejavu.replay_buffer import Batch


class DQNAgent:
    """Small MLP Q-network with a target network and epsilon-greedy actions."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.97,
        target_sync_every: int = 200,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.n_actions = n_actions
        self.gamma = gamma
        self.target_sync_every = target_sync_every
        self.updates = 0
        self._rng = np.random.default_rng(seed)
        self.q_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        self.target_net = copy.deepcopy(self.q_net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        """Pick a random action with probability ``epsilon``, else the greedy one."""
        if epsilon > 0 and self._rng.random() < epsilon:
            return int(self._rng.integers(self.n_actions))
        with torch.no_grad():
            return int(self.q_net(torch.from_numpy(obs)).argmax())

    @property
    def learning_rate(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def greedy_actions(self, obs: np.ndarray) -> np.ndarray:
        """Greedy actions for a batch of observations."""
        with torch.no_grad():
            return self.q_net(torch.from_numpy(obs)).argmax(dim=1).numpy()

    def update(self, batch: Batch) -> float:
        """Take one gradient step and return the loss."""
        obs, actions, rewards, next_obs, terminated = map(torch.from_numpy, batch)
        with torch.no_grad():
            next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * (1.0 - terminated) * next_q
        q = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.target_sync_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.detach())

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "updates": self.updates,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu")
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
