# DejaVu: AI That Dreams

A personal project about an agent that explores a small world by day and learns
from imagined experience at night.

By day, the agent moves through a grid, looking for a goal while avoiding
hazards. At night, it trains a neural network to predict how that world behaves,
then practices inside the network's predictions. The question is whether those
dreams help it learn from less real experience.

![The agent exploring the real grid by day and dreaming at night, with its success rate rising](docs/demo.gif)

*A real training run on one grid: days 1, 2, 4, 8 and 16, showing a sample of
each day's steps and dreams.*

**The short answer:** dreaming helps the agent learn faster, but no more than
replaying real experience the same number of times.

## How it works

| Part | What it does |
|---|---|
| [Grid world](dejavu/env.py) | 8x8 grid with walls, hazards, one goal and random start positions |
| [Agent](dejavu/agent.py) | Double DQN, a small neural network that scores each possible move |
| [Replay buffer](dejavu/replay_buffer.py) | Stores past experience for training |
| [World model](dejavu/world_model.py) | Predicts the next position, the reward and whether the episode ends |
| [Dreams](dejavu/dreams.py) | Imagined journeys through the world model, used for training at night |

A dream stops when the world model becomes too unsure of what happens next.

## Results

Three agents, each trained on the same 20 grids. None of these grids were used
to choose settings.

| Agent | Average success, first 4,000 steps | Steps to reach 90% (median) |
|---|---|---|
| Baseline, no nights | 57.1% | 2,750 |
| Dreaming at night | 71.5% | 1,500 |
| Replaying real experience at night | 72.6% | 1,750 |

![Dreaming and extra replay rise together, well ahead of the baseline](docs/comparison.png)

- **Dreaming beats the baseline** by 14.5 points (95% confidence interval 11.1 to
  17.8), and on 19 of 20 grids.
- **Dreaming ties with extra replay.** The difference is -1.0 points, with a
  confidence interval of -5.2 to +2.7, so neither is clearly better.

Both night agents get the same number of training updates. Comparing them shows
that the gain comes from extra training at night, not from the dreams being
imagined. The dreaming agent also has to train a world model, so it does more
work in total.

The same thing happens on larger 12x12 grids, tested on another 20 layouts with
10,000 real steps and no retuning: baseline 64.4%, dreaming 72.8%, extra replay
73.5%.

A likely reason for the tie is that this world is completely predictable, so
replaying real steps already teaches the agent nearly everything a dream could.
That has not been tested.

### The bug that made dreams useless

At first, dreaming was far behind extra replay, even though the world model
seemed about 98% accurate. Ordinary steps cost 0.01, but the model often
predicted that they earned a little. The agent learned to wander around in its
dreams collecting rewards that did not exist. The accuracy check was too loose
to notice.

The model now picks from reward values it has actually seen. On the 10
development grids, the best dream setting went from 70.3% to 76.6%, and the
weakest from 53.6% to 70.6%.

## Run it

Requires Python 3.10. These commands are for Windows; on macOS or Linux, use
`.venv/bin/python` instead.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python demo.py         # watch an agent learn and dream
.venv\Scripts\python -m pytest       # run the tests
.venv\Scripts\python train.py        # train the agent without dreaming
.venv\Scripts\python compare.py      # compare all three agents (takes a few minutes)
```

Results are saved in `runs/`. Everything runs on a CPU.

See the [project notes](PROGRESS.md) for every experiment, including how settings
were chosen and why trained agents used to forget parts of the grid.
