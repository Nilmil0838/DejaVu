# DejaVu: project notes

A personal project about an agent that explores a small world by day and learns
from imagined experience at night.

## Foundation: environment, DQN, baseline

- [x] `dejavu/env.py`: 8x8 Gymnasium GridWorld with 10 walls, 5 terminal hazards, 1 goal
- [x] `dejavu/replay_buffer.py`: seeded, fixed-size uniform replay
- [x] `dejavu/agent.py`: Double DQN with target network and save/load
- [x] `dejavu/training.py`, `train.py`: training, evaluation, CSV/JSON/plot output
- [x] `tests/`: unit tests for every part
- [x] Baseline trained on 5 seeds ([learning curve](docs/learning_curve.png))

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
| 3 | 100.0% | 23.0% | 2,500 |
| 4 | 100.0% | 20.7% | 2,250 |
| **Mean** | **100.0%** | **14.4%** | **2,700** |

At the final evaluation, every successful episode took a shortest safe path.

**Baseline target: met.** The target was passing tests and a mean greedy success
of at least 90% across the 5 seeds, clearly above random.

### Known limitations

- **One layout per agent.** The observation is only the agent's position, so an
  agent must be retrained for each layout.
- **Little headroom late in training.** The baseline is near 100% by about 4,000
  steps, so any benefit from dreaming has to show up before then.

## Dreaming: world model and dreams

- [x] `dejavu/world_model.py`: predicts next state, reward and termination
- [x] `dejavu/dreams.py`: dream generation, separate dream buffer, night phase,
  mixing of real and dreamed experience
- [x] `dejavu/model_eval.py`: checks the model and dreams against the true grid
- [x] `sweep.py`: tries 12 dream settings on development seeds 0-9
- [x] `compare.py`: baseline vs. extra replay vs. dreaming. The extra-replay arm
  makes the same number of agent updates as dreaming, but on real experience.

Unless noted, scores below are mean success over the first 4,000 real steps.

### Final comparison (seeds 100-119, run once)

| Agent | Mean success | Success at 4,000 steps | Median steps to 90% |
|---|---|---|---|
| Baseline | 57.1% | 97.9% | 2,750 |
| Extra replay | 72.6% | 94.9% | 1,750 |
| Dreaming | 71.5% | 94.9% | 1,500 |

- Dreaming minus baseline: +14.5 points (95% CI +11.1 to +17.8), better on 19 of
  20 seeds.
- Dreaming minus extra replay: -1.0 points (95% CI -5.2 to +2.7), better on 8 of
  20 seeds. No clear difference.
- The world model gets 94.7% of all possible moves right after 1,000 real steps
  and 99.7% after 4,000.

### Larger grids (12x12, seeds 200-219, run once)

22 walls, 11 hazards, a limit of 75 steps per episode and 10,000 real steps. The
dream settings were kept from the 8x8 grids. Scores are mean success over all
10,000 steps.

| Agent | Mean success | Success at 10,000 steps | Median steps to 90% |
|---|---|---|---|
| Baseline | 64.4% | 97.9% | 4,250 |
| Extra replay | 73.5% | 97.7% | 3,500 |
| Dreaming | 72.8% | 98.2% | 3,625 |

- Dreaming minus baseline: +8.4 points (95% CI +5.7 to +11.3), better on 19 of
  20 seeds.
- Dreaming minus extra replay: -0.7 points (95% CI -3.8 to +2.7), better on 9 of
  20 seeds. No clear difference.

Reproduce with
`python compare.py --seeds 200-219 --size 12 --steps 10000 --workers 10 --out runs/large`.

### Choosing the settings (seeds 0-9)

Baseline 59.0%, extra replay 75.2%. Dreaming, before and after the reward fix:

| Dream length | Random actions | Real data | Before fix | After fix |
|---|---|---|---|---|
| 1 step | 50% | none | 58.3% | 72.9% |
| 1 step | 50% | half | 61.9% | 74.2% |
| 1 step | 100% | none | 56.6% | 70.6% |
| 1 step | 100% | half | 63.8% | 75.4% |
| 3 steps | 50% | none | 56.9% | 71.9% |
| **3 steps** | **50%** | **half** | 62.9% | **76.6%** |
| 3 steps | 100% | none | 53.6% | 73.7% |
| 3 steps | 100% | half | 70.3% | 74.3% |
| 10 steps | 50% | none | 60.1% | 74.6% |
| 10 steps | 50% | half | 63.8% | 75.0% |
| 10 steps | 100% | none | 60.4% | 72.9% |
| 10 steps | 100% | half | 64.1% | 75.5% |

The bold setting is now the default. The differences between settings after the
fix are small compared with the noise between seeds.

### The reward bug

The model estimated rewards as arbitrary numbers. Ordinary steps cost 0.01, but
the model often predicted a small gain, so the agent learned to wander in its
dreams. Supplying the true rewards to the same dreams raised one-step dreaming
from 56.6% to 75.2%, which confirmed the cause. The model now picks from reward
values it has experienced, and the accuracy check that missed the problem allows
errors of 0.001 instead of 0.1.

## Late dips in success (fixed)

With a constant learning rate, agents that had reached 100% kept losing the way
from a few start cells for a while. They always ran out of time rather than
hitting a hazard. `dips.py` changes one setting at a time and looks at the
evaluations after step 5,000.

| Learning rate | Seeds 0-9 | Seeds 10-29 | Seeds 30-49 |
|---|---|---|---|
| Constant 0.001 | 47 of 200 | 89 of 400 | 78 of 400 |
| Sudden drop to 0.0001 at step 5,000 | 0 of 200 | 20 of 400 | 0 of 400 |
| Gradual fall to 0.0001, steps 4,000 to 8,000 | not run | 6 of 400 | **0 of 400** |

Numbers are evaluations below 100% success.

- The cause is a learning rate that is too high once the grid is solved.
- The sudden drop looked perfect at first, but on seed 29 the agent was still
  learning at step 5,000 and almost stopped improving. The gradual fall avoids
  this. It was chosen on seeds 10-29 and confirmed on seeds 30-49.
- Syncing the target network less often, or using a larger network, made dips
  more common.
- The gradual fall is now the default. It starts after step 4,000, so it does
  not change the final comparison above.

## Showcase

- [x] `demo.py`: plays back a real training run in a window, or saves a GIF
- [x] README with the final results

## Open questions

- **Would dreaming win in a less predictable world?** Making the grid larger did
  not help. Every move here has a certain outcome, which may be why extra replay
  does equally well. Moves that sometimes slip would test that, but the world
  model would then need to sample outcomes instead of picking the likeliest.
- **Would dreaming win with more training per night?** Only one amount, 250
  updates per night, has been tried.
