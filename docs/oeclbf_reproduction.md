# The OE-CLBF reproduction

The baseline is an open, from-scratch implementation of Gao, Yang, Bayrooti and Prorok, "Provably Safe Online
Multi-Agent Navigation in Unknown Environments" (CoRL 2024), written for this study before UNISON existed. It lives in
`unison/benchmark/` (world, LiDAR, QP, protocol) and `unison/oeclbf/` (SVM safety function, graph attention network,
episode loop with exploration). No number from the paper appears in the code, configs or tests; every value in
`configs/base.yaml` is marked `[paper]` (stated in the paper) or `[ours]` (our choice where the paper is silent).

## How close it gets

| Method | Success | SPL | Time steps | SVM time (ms) |
|---|---|---|---|---|
| OE-CLBF, reported | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | 4.0 (other hardware) |
| OE-CLBF, this reproduction | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 1.7 |
| Without exploration, reported | 0.68 ± 0.24 | 0.62 ± 0.22 | 426.3 ± 208.4 | |
| Without exploration, this reproduction | 0.705 ± 0.113 | 0.641 ± 0.108 | 386.1 ± 100.2 | |

The reproduction falls 0.03 short of the reported success and reproduces the drop without exploration. Closing the
remaining gap would need details the paper does not give (CBF/CLF gains, SVM C and kernel width, the exact network sizes
and the obstacle generator). Re-running the evaluation with the included `results/models/gat_v3.pt` reproduces the
reproduction's own logged episodes in 150 of 150 cases (`results/reproducibility/`).

## Running the baseline

```bash
python scripts/baseline/run_eval.py A_oeclbf          # GAT attention, gamma = 0.5, exploration  -> results/raw/main/
python scripts/baseline/run_eval.py D_no_exploration  # without exploration                       -> results/raw/deadlock/
python scripts/baseline/run_eval.py X_all_neighbours  # every neighbour, no attention             -> results/raw/sharing/
# optional: regenerate the expert data and retrain the GAT (about 45 min on CPU)
python scripts/baseline/gen_expert.py && python scripts/baseline/train_gat.py
```

## Seeds

Development seeds are 90000 and up; they were used only to pick the SVM C and kernel width. Expert data uses seeds 50000
and up. Evaluation uses environments 1000 to 1004, tasks 2000 and up and trials 3000 and up, and every configuration runs
on the same 150 episodes.

## Where the paper is silent: what we chose

1. **SVM labels and safe side.** As in the paper, LiDAR endpoints are labelled +1 on a hit and -1 for free. Because the proof treats h > 0 as safe, we use h = -f_SVM. Each hit point is moved toward the agent by the agent radius (0.1 m). On each hit ray we also add one free-space point 0.3 m before the hit. Without that point, nothing labels the space between the agent and the obstacle, and on dev seeds the agents collided much more often.
2. **SVM hyperparameters.** RBF kernel, C = 10, kernel gamma = 4, chosen on dev seeds. A near-hard margin (C = 1000) gave a bumpy safety function and frequent collisions.
3. **Inter-agent avoidance.** Pairwise distance CBFs h_ij = |p_i - p_j|^2 - (2r + 0.05)^2, with each agent taking half of the responsibility.
4. **CLF.** V = |p - g|^2 with rate 10, and slack weight xi = 1 as in the paper.
5. **Exploration trigger.** Exploration starts when the QP is infeasible or the agent is stuck (moved less than 0.05 m in 10 steps while more than 0.3 m from its goal). In exploration mode the agent samples a state within d_max = 1.5 m and steers toward it for up to 10 steps. A sample is discarded and redrawn if it is unsafe under the learned CBF or if its QP is infeasible. The mode lasts 20 steps.
6. **Attention threshold.** The softmax runs over the neighbours N_i only, with no self-loop. A neighbour's LiDAR readings are used when its weight is at least gamma = 0.5. The threshold only filters LiDAR data: every neighbour within communication range still counts in the agent-agent CBFs.
7. **GAT.** e_ij = LeakyReLU(a^T [Theta x_i || Theta x_j]), with Theta: 58 -> 64 and a a single linear layer. Weights w_ij = softmax_j(e_ij) over the neighbours. In training every neighbour is mixed, m_i = sum_j w_ij Theta x_j, with no threshold. The action is u_hat_i = NN(x_i, m_i), a 2-layer MLP. Node features: p, v, g, g - p and the 50 normalised LiDAR distances. Training: MSE against the all-neighbour expert, Adam at lr 1e-4, 10,000 epochs, batch size 4096. Final validation MSE was 0.0263.
8. **Environments.** The world is 8 x 6 m with 6 obstacles: rectangles with sides 0.3 to 1.2 m and circles with radius 0.2 to 0.5 m, at least 0.5 m apart. Starts are placed along the top edge and goals along the bottom, with the obstacles in between (Fig. 1b, App. E.2). This applies to both the expert data and the evaluation. Starts and goals are at least 0.5 m apart and clear of obstacles.
9. **Metrics.**
   - Success: the agent reaches its goal (within 0.1 m) without any collision within 1000 steps.
   - SPL: uses the shortest collision-free path for a disk of radius r (visibility graph).
   - Time steps: the step at which an agent reaches its goal, collides, or times out (1000).
   - All metrics are averaged over the 8 agents, then over the 150 episodes. The +/- value is the standard deviation across the 5 environments.
10. **Collisions.** An agent that collides stops and is marked failed. The other agents continue.
