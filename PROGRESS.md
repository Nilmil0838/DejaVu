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

## Dreaming: world model and dreams (in progress)

- [x] `dejavu/world_model.py`: predicts next state, reward and termination
- [x] `dejavu/dreams.py`: dream generation, separate dream buffer, night phase
- [x] `compare.py`: baseline vs. extra replay vs. dreaming. The extra-replay arm
  makes the same number of agent updates as dreaming, but on real experience.
- [ ] Choose dream settings on development seeds (0-9)
- [ ] Final comparison on 20 unseen seeds (100-119)

Preliminary result with the first dream settings, development seeds 0-4, mean
success over the first 4,000 real steps: baseline 55.6%, dreaming 64.4%, extra
replay 75.1%. Dreaming does not yet beat extra replay.
