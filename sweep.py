"""Compare dream settings on development seeds 0-9.

Takes about 10 minutes. Results are saved to runs/sweep/results.json.
Run from the project root: python sweep.py
"""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from compare import run
from dejavu.dreams import NightConfig
from dejavu.training import TrainConfig

SEEDS = range(10)
HORIZONS = (1, 3, 10)
EPSILONS = (0.5, 1.0)
REAL_FRACTIONS = (0.0, 0.5)
DREAM_STEPS_PER_NIGHT = 2_000
WORKERS = 10
OUT = Path("runs/sweep/results.json")


def success_curve(arm: str, config: NightConfig, seed: int) -> list[float]:
    rows = run((arm, seed), TrainConfig(total_steps=4_000), config)
    return [row["success_rate"] for row in rows]


def main() -> None:
    settings = [("baseline", NightConfig()), ("replay", NightConfig())] + [
        (
            "dream",
            NightConfig(
                horizon=h, epsilon=e, real_fraction=f, n_dreams=DREAM_STEPS_PER_NIGHT // h
            ),
        )
        for h, e, f in itertools.product(HORIZONS, EPSILONS, REAL_FRACTIONS)
    ]
    curves: dict[tuple[int, int], list[float]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {
            pool.submit(success_curve, arm, config, seed): (i, seed)
            for i, (arm, config) in enumerate(settings)
            for seed in SEEDS
        }
        for done, future in enumerate(as_completed(jobs), start=1):
            curves[jobs[future]] = future.result()
            if done % 10 == 0:
                print(f"{done}/{len(jobs)} training runs finished", flush=True)

    scores = np.array([[np.mean(curves[i, s]) for s in SEEDS] for i in range(len(settings))])
    results = []
    for i, (arm, config) in enumerate(settings):
        diff = scores[i] - scores[1]
        row = {
            "arm": arm,
            "horizon": config.horizon if arm == "dream" else None,
            "epsilon": config.epsilon if arm == "dream" else None,
            "real_fraction": config.real_fraction if arm == "dream" else None,
            "mean_success": float(scores[i].mean()),
            "final_success": float(np.mean([curves[i, s][-1] for s in SEEDS])),
            "minus_replay": float(diff.mean()),
            "minus_replay_se": float(diff.std(ddof=1) / len(SEEDS) ** 0.5),
            "seeds_better_than_replay": int((diff > 0).sum()),
        }
        results.append(row)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
