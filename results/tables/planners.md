## 2 maps x 3 planners (150 episodes x 8 agents = 1200 agent-runs per cell)

| Map | Planner | Success | SPL | Time steps | Collided | Timed out | Map ms/step |
|---|---|---|---|---|---|---|---|
| SVM + GAT (paper) | Exploration (paper) | 0.963 ± 0.014 | 0.784 ± 0.054 | 220.6 ± 27.3 | 21 | 24 | 1.1 |
| SVM + GAT (paper) | Sub-goal layer (ours) | 0.978 ± 0.023 | 0.847 ± 0.026 | 180.2 ± 19.8 | 3 | 24 | 0.9 |
| SVM + GAT (paper) | RTAA* | 0.963 ± 0.014 | 0.803 ± 0.047 | 207.7 ± 25.5 | 18 | 27 | 0.9 |
| Bayesian map (ours) | Exploration (paper) | 0.970 ± 0.010 | 0.849 ± 0.024 | 180.5 ± 7.3 | 36 | 0 | 14.5 |
| Bayesian map (ours) | Sub-goal layer (ours) | 0.993 ± 0.015 | 0.909 ± 0.015 | 154.9 ± 10.8 | 3 | 6 | 16.2 |
| Bayesian map (ours) | RTAA* | 0.978 ± 0.017 | 0.910 ± 0.013 | 175.5 ± 10.0 | 12 | 15 | 14.8 |

## Paired tests (50 tasks, trials averaged; Wilcoxon signed-rank)

| Comparison | Δ success | p | Δ SPL | p | Δ time steps | p |
|---|---|---|---|---|---|---|
| Map effect, paper's exploration: ours - SVM | +0.008 | 0.48 | +0.066 | 2.5e-06 | -40.1 | 2.9e-08 |
| Map effect, our sub-goal: ours - SVM | +0.015 | 0.18 | +0.063 | 4.8e-10 | -25.3 | 6.5e-07 |
| Map effect, RTAA*: ours - SVM | +0.015 | 0.26 | +0.106 | 1.8e-09 | -32.2 | 1.1e-05 |
| Planner effect on SVM map: sub-goal - exploration | +0.015 | 0.078 | +0.063 | 1.9e-06 | -40.4 | 5.6e-07 |
| Planner effect on SVM map: RTAA* - exploration | +0.000 | 0.87 | +0.019 | 0.22 | -12.9 | 0.091 |
| Planner effect on our map: sub-goal - exploration | +0.022 | 0.0044 | +0.060 | 3.1e-08 | -25.6 | 2.3e-08 |
| Planner effect on our map: RTAA* - sub-goal | -0.015 | 0.17 | +0.001 | 0.0024 | +20.6 | 1e-07 |
| Full systems: ours+sub-goal - paper | +0.030 | 0.0026 | +0.125 | 4.9e-12 | -65.7 | 1.1e-08 |
| Full systems: ours+RTAA* - paper | +0.015 | 0.19 | +0.126 | 1.6e-10 | -45.1 | 1.8e-08 |
