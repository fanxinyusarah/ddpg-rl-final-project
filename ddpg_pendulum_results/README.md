# Pendulum-v1 results

## Find the files

| Folder | Contents |
| --- | --- |
| [`well-performing/`](well-performing/) | Earlier notebook run with critic weight decay 0.01. It contains the configuration, training logs and weights for seeds 0–4, a learning curve, HTML rollouts, and a separate held-out evaluation. |
| [`suboptimal/`](suboptimal/) | Earlier notebook run with critic weight decay 0. It contains the configuration, training logs and weights for seeds 0–4, a learning curve, and HTML rollouts. |
| [`rollout-videos/`](rollout-videos/) | Four MP4s for the report's sanity checks. Each configuration uses its original training-seed-0 checkpoint and runs from the same two environment reset seeds, 30000 and 30001, without exploration noise. |

## Final report comparison

The final main-text comparison uses a separate rerun of both configurations in one CPU environment, with training seeds 0–4 and 300 episodes per seed. The final scores are means and sample standard deviations across the five trained agents. Each agent's evaluation score is the mean of noise-free rollouts from the same five starting states.

| Configuration | Critic weight decay | Episode-300 evaluation return |
| --- | ---: | ---: |
| Well-performing | 0.01 | −99.88 ± 1.18 |
| Suboptimal | 0 | −108.81 ± 8.34 |

See the final training and evaluation plots for the [well-performing](../report/images/well-performing-learning-curves.png) and [suboptimal](../report/images/suboptimal-learning-curves.png) configurations and [the report source](../report/main.tex). The two notebook-output folders above record an earlier run. The report's appendix summarizes the separate three-seed [initial parameter sweep](../ddpg_pendulum_experiments/).
