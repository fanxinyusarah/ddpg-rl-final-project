# Extended Pendulum hyperparameter sweep

We test all 36 combinations of the following values on Pendulum-v1:

| Factor | Values |
| --- | --- |
| Anchor A (actor LR, critic LR, target rate) | 1e-4, 3e-4, 0.005 |
| Anchor B (actor LR, critic LR, target rate) | 3e-4, 3e-4, 0.01 |
| Critic L2 coefficient | 0, 0.001, 0.01 |
| OU noise scale | 0.1, 0.2, 0.4 |
| Batch size | 64, 128 |

A and B are the two leaders from the [earlier grid](../learning-rate-tau-grid/README.md). All runs start
updating at replay size 128, use one update per environment step thereafter,
and evaluate every ten episodes without noise on reset seeds 10000–10004.
The common warm-up holds the first update fixed across batch sizes.

| Stage | Configurations | Episodes per training seed | Training seeds | Ranking |
| --- | ---: | ---: | --- | --- |
| Screening | 36 | 150 | 0–1 | [Periodic evaluation](01-screen/ranking.csv) |
| Shortlist | 5 | 300 | 2–4 | [Periodic evaluation](02-shortlist/ranking.csv) |
| Confirmation | 2 | 1,000 | 5–9 | [Held-out test](03-confirm/ranking.csv) |

The shortlist contains the top four screening configurations and both original
anchors (L2 0.01, noise 0.2, batch 64), after removing one duplicate. The two
shortlist leaders train again from scratch for confirmation. The final test uses
20 separate reset seeds (21000–21019) without exploration noise.

The first two stages rank configurations by the last five periodic
evaluations, averaged within training seed and then across seeds. The last
stage ranks by the final held-out test return. Reported standard
deviations summarize independent training seeds. Only the confirmation
stage uses the final test states.

Each stage contains its ranking CSV, configuration files, and individual
training records. The confirmation stage also includes final model
weights. The screening and shortlist weights are written to the scratch
directory if rerunning locally.

## Reproduce the search

From the branch root, create a Python 3.11 environment and install the
[dependencies](../../requirements.txt). The original CPU software
versions are listed in [runtime.json](runtime.json).

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ddpg_pendulum_experiments/run_extended_sweep.py \
  DDPG_Pendulum_Reproduction.ipynb --output runs/extended-sweep \
  --scratch runs/extended-scratch --jobs 2
python ddpg_pendulum_experiments/plot_extended_sweep.py runs/extended-sweep
~~~

The full search is CPU-intensive. Use consistent output and scratch locations
when resuming the same run. The output directory holds the configurations,
rankings, raw metrics, and finalist weights. Training checkpoints for the
earlier stages remain in the scratch directory. To regenerate just the figures,
run the plot script on a copy of the saved experiment directory.

## Confirmation results

| Rank | Configuration | Held-out return (mean ± sample SD) |
| ---: | --- | ---: |
| 1 | B__l2=0.01__sigma=0.1__batch=64 | -140.41 ± 6.72 |
| 2 | B__l2=0.01__sigma=0.4__batch=128 | -141.01 ± 6.32 |

The first finalist led by 0.60 return points on average and had a higher mean return in 4 of 5 matched training seeds.
The finalists change both OU noise scale and batch size. Their small difference does not isolate either parameter and their held-out scores use a different protocol from the report comparison.

[Screening grid](screening_grid.pdf) and [finalist curves](finalist_evaluations.pdf).
