"""Investigate why success dips after the agent has learned the grid.

Trains the non-dreaming baseline with one setting changed at a time, and counts
evaluations below 100% success after step 5,000.

python dips.py                                 all variants, seeds 0-9
python dips.py --seeds 10-29 --variants constant drop gradual
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from compare import parse_seeds
from dejavu.agent import DQNAgent
from dejavu.env import GridWorldEnv
from dejavu.replay_buffer import ReplayBuffer
from dejavu.training import TrainConfig, train

SETTLED = 5_000
WORKERS = 10
OUT = Path("runs/dips/results.json")
CONSTANT = {"lr_final": None}
# (agent settings, training settings)
VARIANTS: dict[str, tuple[dict, dict]] = {
    "constant": ({}, CONSTANT),  # Learning rate 1e-3 throughout.
    "drop": ({}, {"lr_final": 1e-4, "lr_decay_start": SETTLED, "lr_decay_end": SETTLED}),
    "gradual": ({}, {"lr_final": 1e-4, "lr_decay_start": 4_000, "lr_decay_end": 8_000}),
    "low": ({"lr": 3e-4}, CONSTANT),
    "slow-target": ({"target_sync_every": 1_000}, CONSTANT),
    "wide": ({"hidden_dim": 256}, CONSTANT),
}


def outcomes(env: GridWorldEnv, agent: DQNAgent) -> dict[str, int]:
    """Count how greedy episodes end, over every start cell."""
    counts = {"goal": 0, "hazard": 0, "timeout": 0}
    for start in env.start_cells:
        obs, info = env.reset(options={"start": start})
        terminated = truncated = False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(agent.act(obs))
        counts["goal" if info["is_success"] else "hazard" if terminated else "timeout"] += 1
    return counts


def run(variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    agent_settings, train_settings = VARIANTS[variant]
    env, eval_env, probe_env = (GridWorldEnv(layout_seed=seed) for _ in range(3))
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, int(env.action_space.n), seed=seed, **agent_settings)
    config = TrainConfig(**train_settings)
    buffer = ReplayBuffer(config.buffer_capacity, obs_dim, seed=seed)
    endings: list[dict[str, int]] = []

    history = train(
        env, eval_env, agent, buffer, config, seed,
        night=lambda: endings.append(outcomes(probe_env, agent)),
    )
    late = [row["success_rate"] for row in history if row["env_steps"] > SETTLED]
    late_endings = endings[-len(late) :]
    return {
        "early_mean": float(np.mean([r["success_rate"] for r in history if r["env_steps"] <= 4_000])),
        "late": late,
        "hazard": sum(e["hazard"] for e in late_endings),
        "timeout": sum(e["timeout"] for e in late_endings),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0-9"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    jobs = [(variant, seed) for variant in args.variants for seed in args.seeds]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, *zip(*jobs)))
    report = []
    for variant in args.variants:
        rows = [r for (v, _), r in zip(jobs, results) if v == variant]
        late = np.array([r["late"] for r in rows])
        report.append(
            {
                "variant": variant,
                "early_mean_success": float(np.mean([r["early_mean"] for r in rows])),
                "late_mean_success": float(late.mean()),
                "final_mean_success": float(late[:, -1].mean()),
                "late_evaluations": late.size,
                "below_100pct": int((late < 1).sum()),
                "below_90pct": int((late < 0.9).sum()),
                "lowest": float(late.min()),
                "seeds_with_dips": int((late < 1).any(axis=1).sum()),
                "failed_by_hazard": sum(r["hazard"] for r in rows),
                "failed_by_timeout": sum(r["timeout"] for r in rows),
            }
        )
        print(report[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
