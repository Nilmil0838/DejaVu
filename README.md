# DejaVu: AI That Dreams

A personal project about an agent that explores a small world by day and learns
from imagined experience at night.

By day, the agent moves through a grid, looking for a goal while avoiding
hazards. At night, it trains a neural network to predict how that world behaves,
then practises inside the network's predictions. The question is whether those
dreams help it learn from less real experience.

**Status:** in progress. The agent, world model and dreams work. The final
comparison and a visual demo are still to come.

## How it works

| Part | What it does |
|---|---|
| [Grid world](dejavu/env.py) | 8x8 grid with walls, hazards, one goal and random start positions |
| [Agent](dejavu/agent.py) | Double DQN, a small neural network that scores each possible move |
| [Replay buffer](dejavu/replay_buffer.py) | Stores past experience for training |
| [World model](dejavu/world_model.py) | Predicts the next position, the reward and whether the episode ends |
| [Dreams](dejavu/dreams.py) | Imagined journeys through the world model, used for training at night |

A dream stops when the world model becomes too unsure of what happens next.

## Results so far

### Without dreaming

After 10,000 real steps, the agent reaches the goal from **95.0%** of start
positions, averaged over 5 runs on different grids. Random moves manage
**14.4%**.

![Success rate rising to nearly 100% over 10,000 real steps, with occasional dips](docs/learning_curve.png)

### With dreaming (preliminary)

Average success rate over the first 4,000 real steps, where higher means faster
learning:

| Agent | Average success |
|---|---|
| Baseline, no nights | 55.6% |
| Dreaming at night | 64.4% |
| Replaying real experience at night | **75.1%** |

Dreaming beats the baseline on average, but not simply replaying real experience
more often. Both night agents get the same number of training updates, so the
replay agent shows how much of the gain comes from extra training alone.

These are early numbers from 5 runs with the first dream settings, measured
before a fix to how the world model predicts rewards. The final
comparison will use 20 grids that were not used for tuning.

## Run it

Requires Python 3.10. These commands are for Windows; on macOS or Linux, use
`.venv/bin/python` instead.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest       # run the tests
.venv\Scripts\python train.py        # train the agent without dreaming
.venv\Scripts\python compare.py      # compare all three agents
```

Results are saved in `runs/`. Everything runs on a CPU.

See the [project notes](PROGRESS.md) for per-run results and known limitations.
