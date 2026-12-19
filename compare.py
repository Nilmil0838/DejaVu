"""Compare a dreaming agent with two non-dreaming agents.

baseline  DQN, days only (same as train.py)
replay    nights of extra updates on real experience (controls for update count)
dream     nights of the same number of updates on imagined experience

Primary metric: mean success rate over all evaluations in the first
``--steps`` real environment steps (higher means faster learning).

python compare.py --seeds 100-119
python compare.py --seeds 200-219 --size 12 --steps 10000 --out runs/large
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dejavu.agent import DQNAgent
from dejavu.dreams import Night, NightConfig
from dejavu.env import GridWorldEnv
from dejavu.model_eval import all_transitions, dream_accuracy, model_accuracy
from dejavu.replay_buffer import ReplayBuffer
from dejavu.training import TrainConfig, train

ARMS = ("baseline", "replay", "dream")
COLORS = {"baseline": "#257de0", "replay": "#f47230", "dream": "#00b894"}
LABELS = {"baseline": "Baseline", "replay": "Extra replay", "dream": "Dreaming"}


def grid_settings(size: int) -> dict[str, int]:
    """Scale the default 8x8 grid, keeping the density of walls and hazards."""
    area = size * size / 64
    return {
        "size": size,
        "n_walls": round(10 * area),
        "n_hazards": round(5 * area),
        "max_steps": round(50 * size / 8),
    }


def run(
    job: tuple[str, int], config: TrainConfig, night_config: NightConfig, size: int = 8
) -> list[dict]:
    """Train one arm on one seed; the seed also selects the layout."""
    arm, seed = job
    torch.set_num_threads(1)
    env, eval_env, truth_env = (
        GridWorldEnv(layout_seed=seed, **grid_settings(size)) for _ in range(3)
    )
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim, int(env.action_space.n), seed=seed)
    buffer = ReplayBuffer(config.buffer_capacity, obs_dim, seed=seed)
    night_stats: list[dict] = []
    callback = None
    if arm != "baseline":
        night = Night(arm, agent, buffer, night_config, seed)
        truth = all_transitions(truth_env)

        def callback() -> None:
            night()
            stats = {"agent_updates": agent.updates}
            if night.last_dreams is not None:
                dreams = night.last_dreams.transitions()
                stats["model_accuracy"] = model_accuracy(night.model, truth)
                stats["dream_accuracy"] = dream_accuracy(dreams, truth)
                stats["dream_steps"] = len(dreams.actions)
            night_stats.append(stats)

    history = train(env, eval_env, agent, buffer, config, seed, callback)
    rows = [{"arm": arm, "seed": seed, **row} for row in history]
    for row, stats in zip(rows[1:], night_stats):
        row.update(stats)
    return rows


def paired_ci(diff: np.ndarray) -> tuple[float, float]:
    """95% bootstrap confidence interval for a mean paired difference."""
    samples = np.random.default_rng(0).choice(diff, size=(10_000, len(diff)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarize(curves: dict[str, np.ndarray], steps: np.ndarray) -> dict:
    """Curves are success rates indexed ``[seed, evaluation]``."""
    score = {arm: c.mean(axis=1) for arm, c in curves.items()}
    summary: dict = {"arms": {}, "dream_minus": {}}
    for arm, curve in curves.items():
        reached = curve >= 0.9
        first = np.where(reached.any(axis=1), steps[reached.argmax(axis=1)], np.inf)
        median = float(np.median(first))
        summary["arms"][arm] = {
            "mean_success": float(score[arm].mean()),
            "final_success": float(curve[:, -1].mean()),
            "median_steps_to_90pct": median if math.isfinite(median) else None,
            "seeds_reaching_90pct": int(reached.any(axis=1).sum()),
        }
    for other in ("baseline", "replay"):
        diff = score["dream"] - score[other]
        summary["dream_minus"][other] = {
            "mean": float(diff.mean()),
            "ci95": paired_ci(diff),
            "seeds_dream_better": int((diff > 0).sum()),
            "n_seeds": len(diff),
        }
    return summary


def plot(curves: dict[str, np.ndarray], steps: np.ndarray, path: Path) -> None:
    n_seeds = len(next(iter(curves.values())))
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    for arm, curve in curves.items():
        mean = curve.mean(axis=0)
        sem = curve.std(axis=0, ddof=1) / math.sqrt(n_seeds) if n_seeds > 1 else 0 * mean
        ax.fill_between(steps, mean - sem, mean + sem, color=COLORS[arm], alpha=0.15, linewidth=0)
        ax.plot(steps, mean, color=COLORS[arm], linewidth=2, label=LABELS[arm])
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
    ax.set(xlim=(0, steps[-1]), ylim=(0, 1.02))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Real environment steps", color="#666666")
    ax.set_ylabel("Success rate from all start cells", color="#666666")
    ax.set_title(
        f"Learning speed, mean of {n_seeds} seeds (band: ±1 standard error)",
        loc="left", color="#191919", fontsize=11,
    )
    ax.legend(loc="lower right", frameon=False, labelcolor="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_seeds(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("100-119"))
    parser.add_argument("--steps", type=int, default=4_000)
    parser.add_argument("--size", type=int, default=8, help="grid width and height")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/compare"))
    for name, value in asdict(NightConfig()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args()

    # Exploration fades over the whole run, and the learning rate stays constant.
    config = TrainConfig(total_steps=args.steps, eps_decay_steps=args.steps, lr_final=None)
    night_config = replace(
        NightConfig(), **{name: getattr(args, name) for name in asdict(NightConfig())}
    )
    jobs = [(arm, seed) for arm in ARMS for seed in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        job = partial(run, config=config, night_config=night_config, size=args.size)
        results = list(pool.map(job, jobs))

    steps = np.array([row["env_steps"] for row in results[0]])
    curves = {
        arm: np.array([[row["success_rate"] for row in r] for r in results if r[0]["arm"] == arm])
        for arm in ARMS
    }
    summary = summarize(curves, steps)
    dream_rows = [row for r in results for row in r if "dream_accuracy" in row]
    nights = sorted({row["env_steps"] for row in dream_rows})
    summary["world_model"] = [
        {"env_steps": n}
        | {
            key: float(np.nanmean([row[key] for row in dream_rows if row["env_steps"] == n]))
            for key in ("model_accuracy", "dream_accuracy", "dream_steps")
        }
        for n in nights
    ]
    updates = {
        arm: sorted({r[-1]["agent_updates"] for r in results if r[0]["arm"] == arm})
        for arm in ("replay", "dream")
    }
    summary["final_agent_updates"] = updates
    summary["seeds"] = args.seeds
    summary["grid"] = grid_settings(args.size)
    summary["train_config"] = asdict(config)
    summary["night_config"] = asdict(night_config)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r[-1])))
        writer.writeheader()
        writer.writerows(row for r in results for row in r)
    plot(curves, steps, args.out / "comparison.png")

    for arm, stats in summary["arms"].items():
        print(arm, {k: round(v, 3) if v is not None else None for k, v in stats.items()})
    for other, stats in summary["dream_minus"].items():
        print(
            f"dream - {other}: {stats['mean']:+.3f} "
            f"(95% CI {stats['ci95'][0]:+.3f} to {stats['ci95'][1]:+.3f}), "
            f"better on {stats['seeds_dream_better']}/{stats['n_seeds']} seeds"
        )
    print("final agent updates:", updates)
    for row in summary["world_model"]:
        print({k: round(v, 3) for k, v in row.items()})


if __name__ == "__main__":
    main()
