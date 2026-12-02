# Extended Pendulum hyperparameter sweep

We test all 36 combinations of the following values on Pendulum-v1:

| Factor | Values |
| --- | --- |
| Anchor A (actor LR, critic LR, target rate) | 1e-4, 3e-4, 0.005 |
| Anchor B (actor LR, critic LR, target rate) | 3e-4, 3e-4, 0.01 |
| Critic L2 coefficient | 0, 0.001, 0.01 |
| OU noise scale | 0.1, 0.2, 0.4 |
| Batch size | 64, 128 |

A and B are the earlier grid's two leading candidates. All runs start
updating at replay size 128, use one update per environment step thereafter,
and evaluate every ten episodes without noise on reset seeds 10000–10004.
The common warm-up holds the first update fixed across batch sizes.

1. **Screening:** 36 configurations, 150 episodes, training seeds 0–1.
2. **Shortlist:** the top four from screening plus both original anchors
   (L2 0.01, noise 0.2, batch 64), with duplicates merged. Train from
   scratch for 300 episodes on seeds 2–4.
3. **Confirmation:** the top two from the shortlist, trained from scratch
   for 1,000 episodes on seeds 5–9. Final comparison uses 20 separate reset
   seeds 21000–21019, with exploration noise disabled.

The first two stages rank configurations by the last five periodic
evaluations, averaged within training seed and then across seeds. The last
stage ranks by the final held-out test return. Reported standard
deviations summarize independent training seeds. Only the confirmation
stage uses the final test states.

Each stage contains its ranking CSV, configuration files, and individual
training records. The confirmation stage also includes final model
weights. The screening and shortlist weights are written to the scratch
directory if rerunning locally.

Run from the repository root with the packages listed in the
[previous tuning README](../README.md):

~~~sh
python ddpg_pendulum_experiments/run_extended_sweep.py \
  DDPG_Pendulum_Reproduction.ipynb --output extended-sweep-rerun \
  --scratch /tmp/pendulum-extended-runs --jobs 8
python ddpg_pendulum_experiments/plot_extended_sweep.py extended-sweep-rerun
~~~

## Confirmation results

| Rank | Configuration | Held-out return (mean ± sample SD) |
| ---: | --- | ---: |
| 1 | B__l2=0.01__sigma=0.1__batch=64 | -140.41 ± 6.72 |
| 2 | B__l2=0.01__sigma=0.4__batch=128 | -141.01 ± 6.32 |

The first finalist led by 0.60 return points on average and had a higher mean return in 4 of 5 matched training seeds.
This comparison covers the two finalists within the tested search space.

[Screening grid](screening_grid.pdf) and [finalist curves](finalist_evaluations.pdf).
