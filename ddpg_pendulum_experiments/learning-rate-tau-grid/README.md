# Actor and critic learning rates × target update rate

This experiment screens 12 combinations of actor learning rate (1e-4 or
3e-4), critic learning rate (1e-3 or 3e-4), and target update rate (0.001,
0.005, or 0.01) on Pendulum-v1. Critic weight decay stays at 0.01, OU noise
scale stays at 0.2, and batch size stays at 64. Five configurations use the
existing runs and seven were newly trained.

Each configuration uses training seeds 0, 1, and 2 for 300 episodes, with
a 200-step limit per episode. Every ten episodes, the policy is evaluated
without noise on the five fixed reset seeds 10000–10004. The ranking uses
episodes 260, 270, 280, 290, and 300. We first average the five reset
returns at each checkpoint, average those five checkpoint means per
training seed, then report the mean and sample standard deviation across
the three training seeds. The CSV also includes the single-checkpoint
score at episode 300. These are screening scores on evaluation states
used during training.

- [Ranked results](ranking.csv). The source column is relative to the
  parent experiment directory.
- [Runtime versions for the seven new configurations](runtime.json).
- Each new configuration's directory contains its settings, learning
  curve, per-seed metrics and checkpoints, and two example rollouts.

## Reproduce the grid

From the branch root, create a Python 3.11 environment and install the
[dependencies](../../requirements.txt). The saved runtime records the
CPU, Gymnasium, NumPy, and PyTorch versions used for the new runs.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ddpg_pendulum_experiments/run_learning_rate_tau_grid.py \
  DDPG_Pendulum_Reproduction.ipynb \
  --output runs/learning-rate-tau-grid --jobs 2
~~~

Use a fresh output directory. The runner validates and reuses the five
saved runs in `ddpg_pendulum_experiments/`, trains the other seven
configurations, and writes a new `ranking.csv` with all 12 scores.

## Screening results

| Rank | Actor LR | Critic LR | Target update rate | Late evaluation return |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1e-4 | 3e-4 | 0.005 | -99.34 ± 1.08 |
| 2 | 3e-4 | 3e-4 | 0.01 | -99.60 ± 2.54 |
| 3 | 3e-4 | 1e-3 | 0.001 | -99.62 ± 0.96 |

The two leading configurations differed by less than one return point.
The [extended search](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-extended-sweep)
uses them as starting configurations A and B. The full table includes
the individual seed means and the source for every row.
