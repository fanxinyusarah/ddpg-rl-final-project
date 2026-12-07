# Extended Pendulum-v1 hyperparameter search

This exploratory branch starts from the two leading configurations in the [learning-rate and target-rate grid](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-lr-tau-grid). It screens 36 combinations of critic weight decay, OU noise scale, and batch size, then retrains shortlisted settings on new training seeds.

| Stage | Configurations | Training episodes per seed | Results |
| --- | ---: | ---: | --- |
| Screening | 36 | 150 | [Ranking](ddpg_pendulum_experiments/extended-sweep/01-screen/ranking.csv) |
| Shortlist | 5 | 300 | [Ranking](ddpg_pendulum_experiments/extended-sweep/02-shortlist/ranking.csv) |
| Confirmation | 2 | 1,000 | [Held-out ranking](ddpg_pendulum_experiments/extended-sweep/03-confirm/ranking.csv) |

The two finalists obtained −140.41 ± 6.72 and −141.01 ± 6.32 on the same 20 held-out initial states, reported across five independent training seeds. Their held-out scores use a different evaluation protocol from the final report comparison.

See the [experiment guide](ddpg_pendulum_experiments/extended-sweep/README.md) for the exact parameter values, seed sets, links to the figures and logs, and commands to reproduce the results. Install [requirements.txt](requirements.txt) in Python 3.11 for CPU runs. The [main branch](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/main) contains the final report and its C1–C10 experiment.
