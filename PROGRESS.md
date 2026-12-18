# DejaVu: project notes

A personal project about an agent that explores a small world by day and learns
from imagined experience at night.

## Foundation: environment, DQN, baseline

- [x] `dejavu/env.py`: 8x8 Gymnasium GridWorld with 10 walls, 5 terminal hazards, 1 goal
- [x] `dejavu/replay_buffer.py`: seeded, fixed-size uniform replay
- [x] `dejavu/agent.py`: Double DQN with target network and save/load
- [x] `dejavu/training.py`, `train.py`: training, evaluation, CSV/JSON/plot output
- [x] `tests/`: 43 tests, all passing
- [x] Baseline trained on 5 seeds

### Run it

```
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python train.py
```

Results go to `runs/baseline/` (git-ignored): `metrics.csv`, `summary.json`,
`learning_curve.png` and one checkpoint per seed. Training takes about
17 seconds per seed on CPU.

### Baseline results

10,000 real environment steps per seed. Each seed has its own grid layout.
The agent is evaluated greedily from every possible start cell (48 per layout);
the random policy is averaged over 20 episodes per start cell.

| Seed | Final success | Random success | First evaluation at 90% or more (steps) |
|---|---|---|---|
| 0 | 100.0% | 9.1% | 2,500 |
| 1 | 100.0% | 8.9% | 2,750 |
| 2 | 100.0% | 10.4% | 3,500 |
| 3 | 91.7% | 23.0% | 2,500 |
| 4 | 83.3% | 20.7% | 2,250 |
| **Mean** | **95.0%** | **14.4%** | **2,700** |

At the final evaluation, every successful episode took a shortest safe path.

**Baseline target: met.** The target was passing tests and a mean greedy success
of at least 90% across the 5 seeds, clearly above random.

### Known limitations

- **Late dips.** Every seed reached 100%, but success is not perfectly stable
  afterwards. From step 5,000 on, 17 of 105 evaluations were below 100% and 4
  were below 90% (lowest 66.7%). Seeds 3 and 4 happened to end in a dip. The
  cause has not been investigated.
- **One layout per agent.** The observation is only the agent's position, so an
  agent must be retrained for each layout.
- **Little headroom late in training.** The baseline is near 100% by about 4,000
  steps, so any benefit from dreaming has to show up before then.

## Dreaming: world model and dreams (in progress, paused at a checkpoint)

### Completed

- [x] `dejavu/world_model.py`: predicts next state, reward and termination
- [x] `dejavu/dreams.py`: dream generation, separate dream buffer, night phase,
  optional mixing of real and dreamed experience
- [x] `dejavu/model_eval.py`: checks the model and dreams against the true grid
- [x] `compare.py`: baseline vs. extra replay vs. dreaming. The extra-replay arm
  makes the same number of agent updates as dreaming, but on real experience.
- [x] `sweep.py`: tries 12 dream settings on development seeds 0-9
- [x] First settings sweep, with the original world model
- [x] Found and fixed the reward bug described below

### Current status

- All 55 tests pass with the reward fix.
- The reward fix has **not** been measured in training yet. The sweep that would
  have measured it was stopped before it produced any results.
- `NightConfig` defaults (horizon 10, epsilon 0.5, no real data) are the first
  guess, not chosen settings.
- The 20 final seeds (100-119) have not been used.
- The results in `README.md` are from before the reward fix.

### Experimental results

All numbers are mean success over the first 4,000 real steps, on development
seeds only, with the world model **before** the reward fix.

First run, seeds 0-4, default settings: baseline 55.6%, dreaming 64.4%, extra
replay 75.1%.

Sweep, seeds 0-9. Baseline 59.0%, extra replay 75.2%. Dreaming:

| Dream length | Random actions | All dreams | Half real data |
|---|---|---|---|
| 1 step | 50% | 58.3% | 61.9% |
| 1 step | 100% | 56.6% | 63.8% |
| 3 steps | 50% | 56.9% | 62.9% |
| 3 steps | 100% | 53.6% | **70.3%** |
| 10 steps | 50% | 60.1% | 63.8% |
| 10 steps | 100% | 60.4% | 64.1% |

No setting beat extra replay.

Diagnostic, seeds 0-9, 100% random actions. The last two columns use true
answers from the grid, so they show what a better model could reach. They are
not results for the dreaming agent.

| Dreams | Learned model | True rewards | True everything |
|---|---|---|---|
| 1 step, all dreams | 56.6% | 75.2% | 75.9% |
| 3 steps, half real data | 70.3% | 77.4% | 79.1% |

Even a perfect model was only slightly ahead of extra replay here, so dreaming
may end up matching replay rather than clearly beating it.

### Bugs and open issues

- **Fixed, effect not yet measured: imaginary rewards.** The model estimated
  rewards as arbitrary numbers. Ordinary steps cost 0.01, but the model often
  predicted a small gain, so the agent learned to wander in its dreams. It now
  picks from reward values it has experienced. The old accuracy check allowed
  errors of 0.1 and missed this; it now allows 0.001.
- **Open: late dips in the baseline.** See the limitations above. Some night
  agents also ended below 100%. The cause has not been investigated.
- **Open: occasional drop in world model accuracy.** In the first run, average
  accuracy fell from 99% to 94% at step 3,000, then recovered. The cause has not
  been investigated.
- **Outdated: accuracy figures from before the fix** used the looser check, so
  they are not comparable with new ones.

### Next steps

1. Run `.venv\Scripts\python sweep.py` (about 10 minutes). Baseline and extra
   replay should come out at 59.0% and 75.2% again, since the fix does not affect
   them.
2. Set the `NightConfig` defaults in `dejavu/dreams.py` to the best dream
   setting. `sweep.py` uses 2,000 dreamed steps per night, so `n_dreams` must be
   2,000 divided by the horizon. Run the tests again.
3. Run `.venv\Scripts\python compare.py` once. It uses seeds 100-119 by default.
   Report the result whichever way it goes, and do not tune on those seeds.
4. Update this file and the preliminary results in `README.md`.
5. Get approval to commit and push.
6. Then start the showcase stage: the Pygame demo, experiments and documentation.
