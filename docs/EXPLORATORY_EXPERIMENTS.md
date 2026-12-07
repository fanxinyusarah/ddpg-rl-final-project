# Additional Pendulum-v1 experiments

These experiments use the same DDPG implementation and environment as the project. The final report and slides present the C1–C10 sweep on `main`, including the C4 and C7 comparison. The two branches below record additional parameter searches carried out after that sweep.

## 1. Learning-rate and target-rate grid

[Open the experiment branch](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-lr-tau-grid) · [Full ranked results](https://github.com/fanxinyusarah/ddpg-rl-final-project/blob/codex/pendulum-lr-tau-grid/ddpg_pendulum_experiments/learning-rate-tau-grid/ranking.csv)

We crossed two actor learning rates (0.0001 and 0.0003), two critic learning rates (0.001 and 0.0003), and three target update rates (0.001, 0.005, and 0.01). This yielded **12 configurations**, including five reused runs and seven newly trained configurations. Each configuration used 300 episodes and training seeds 0–2. We ranked them by their mean noise-free return over checkpoints 260, 270, 280, 290, and 300, using the same five initial states at each checkpoint.

| Rank | Actor LR | Critic LR | Target update rate | Late evaluation return |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0001 | 0.0003 | 0.005 | −99.34 ± 1.08 |
| 2 | 0.0003 | 0.0003 | 0.01 | −99.60 ± 2.54 |

These two settings became the starting configurations, A and B, for the extended search. The values are mean ± sample standard deviation across the three training seeds.

## 2. Extended search and held-out evaluation

[Open the experiment branch](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-extended-sweep) · [Results and figures](https://github.com/fanxinyusarah/ddpg-rl-final-project/tree/codex/pendulum-extended-sweep/ddpg_pendulum_experiments/extended-sweep)

For each starting configuration, we crossed three critic weight decay values (0, 0.001, and 0.01), three OU noise scales (0.1, 0.2, and 0.4), and two batch sizes (64 and 128). Both batch sizes started updating after 128 transitions.

| Stage | Configurations | Episodes per training seed | Training seeds | Ranking measure |
| --- | ---: | ---: | --- | --- |
| Screening | 36 | 150 | 0–1 | Mean of the last five periodic evaluation checkpoints |
| Shortlist | 5 | 300 | 2–4 | Mean of the last five periodic evaluation checkpoints |
| Confirmation | 2 | 1,000 | 5–9 | Final mean return on 20 held-out initial states (reset seeds 21000–21019) |

The shortlist included the four screening leaders and both original starting configurations, after removing one duplicate. The two finalists shared starting configuration B and critic weight decay 0.01.

| OU noise scale | Batch size | Held-out return |
| ---: | ---: | ---: |
| 0.1 | 64 | −140.41 ± 6.72 |
| 0.4 | 128 | −141.01 ± 6.32 |

Each held-out score averages the 20 resets for one trained agent. The table then reports the mean ± sample standard deviation across the five training seeds. The finalist means differed by 0.60 return points. The finalists differ in both noise scale and batch size, and their held-out returns use a different evaluation protocol from the 300-episode report comparison.
