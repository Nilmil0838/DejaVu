"""Train the non-dreaming DQN baseline and compare it with a random policy.

Example: python train.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dejavu.agent import DQNAgent
from dejavu.env import GridWorldEnv
from dejavu.replay_buffer import ReplayBuffer
from dejavu.training import TrainConfig, evaluate, train

RANDOM_REPEATS = 20


def run_seed(seed: int, config: TrainConfig, out_dir: Path) -> tuple[list[dict], dict]:
    """Train one agent; the seed also selects the grid layout."""
    env = GridWorldEnv(layout_seed=seed)
    eval_env = GridWorldEnv(layout_seed=seed)
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, int(env.action_space.n), seed=seed)
    buffer = ReplayBuffer(config.buffer_capacity, obs_dim, seed=seed)

    started = time.perf_counter()
    history = train(env, eval_env, agent, buffer, config, seed)
    seconds = time.perf_counter() - started
    agent.save(out_dir / f"seed{seed}.pt")

    rng = np.random.default_rng(seed)
    random_result = evaluate(
        eval_env, lambda _: int(rng.integers(agent.n_actions)), repeats=RANDOM_REPEATS
    )
    reached = [row["env_steps"] for row in history if row["success_rate"] >= 0.9]
    summary = {
        "seed": seed,
        "final": {k: v for k, v in history[-1].items() if k != "env_steps"},
        "random": vars(random_result),
        "first_eval_at_90pct": reached[0] if reached else None,
        "train_seconds": round(seconds, 1),
    }
    return history, summary


def plot(histories: dict[int, list[dict]], random_success: float, path: Path) -> None:
    steps = [row["env_steps"] for row in next(iter(histories.values()))]
    curves = np.array([[row["success_rate"] for row in h] for h in histories.values()])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, curves.T, color="tab:blue", alpha=0.25, linewidth=1)
    ax.plot(
        steps, curves.mean(axis=0), color="tab:blue", linewidth=2,
        label=f"DQN mean ({len(histories)} seeds)",
    )
    ax.axhline(random_success, color="gray", linestyle="--", label="Random policy")
    ax.set(
        xlabel="Real environment steps", ylabel="Success rate (all start cells)",
        ylim=(-0.02, 1.02), title="Baseline DQN without dreaming",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=TrainConfig.total_steps)
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    args = parser.parse_args()

    torch.set_num_threads(1)  # Faster than multithreading for networks this small.
    config = TrainConfig(total_steps=args.steps)
    args.out.mkdir(parents=True, exist_ok=True)

    histories: dict[int, list[dict]] = {}
    summaries: list[dict] = []
    for seed in args.seeds:
        histories[seed], summary = run_seed(seed, config, args.out)
        summaries.append(summary)
        print(
            f"seed {seed}: success {summary['final']['success_rate']:.3f} "
            f"(random {summary['random']['success_rate']:.3f}), "
            f"path ratio {summary['final']['path_ratio']:.3f}, "
            f"first >=90% at {summary['first_eval_at_90pct']} steps, "
            f"{summary['train_seconds']}s",
            flush=True,
        )

    with (args.out / "metrics.csv").open("w", newline="") as f:
        fields = ["seed", *next(iter(histories.values()))[0]]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed, history in histories.items():
            writer.writerows({"seed": seed, **row} for row in history)

    success = np.array([s["final"]["success_rate"] for s in summaries])
    random_success = float(np.mean([s["random"]["success_rate"] for s in summaries]))
    report = {"config": asdict(config), "seeds": summaries}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    plot(histories, random_success, args.out / "learning_curve.png")
    print(
        f"mean success: DQN {success.mean():.3f} (min {success.min():.3f}), "
        f"random {random_success:.3f}; results in {args.out}"
    )


if __name__ == "__main__":
    main()
