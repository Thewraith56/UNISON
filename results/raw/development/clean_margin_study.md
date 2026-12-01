# Clean-labelling margin study

Question: can the simpler `scan_points_clean` LiDAR labelling rule, with an explicit safety margin `clean_margin`, match
the current rule (`scan_points`)? The current rule gets about 0.10 m of extra margin implicitly from sparse sampling. With m = 0.05 the clean rule had 30 collisions in 63 test episodes,
compared with 3 for the current rule.

## 1. Development sweep (10 development episodes, seeds 90000+ / 91000+, 8 agents each; never the test episodes)

`PYTHONPATH=. python scripts/dev_margin_sweep.py --workers 4`  (raw numbers: `dev_margin_sweep.json`)

| Setting | Success | Collisions | Timeouts | SPL | Steps |
|---|---|---|---|---|---|
| current labels | 1.000 | 0 | 0 | 0.914 | 153.4 |
| clean m=0.05 | 0.912 | 5 | 2 | 0.844 | 169.2 |
| clean m=0.10 | 1.000 | 0 | 0 | 0.913 | 154.2 |
| clean m=0.15 | 0.975 | 0 | 2 | 0.878 | 178.1 |

Selection rule, fixed in advance: the smallest margin with zero collisions; otherwise the fewest collisions; ties go to the higher SPL.
**Selected margin: m = 0.10.**

## 2. Test run (OE-CLBF protocol: 5 environments x 10 tasks x 3 trials = 150 episodes, 1200 agent runs)

`PYTHONPATH=. python scripts/run_hybrids.py C_clean_m0.10 --workers 4`, run once, with all 150 of 150 episodes completed.
The table was produced by `scripts/compare_clean_margin.py 0.10`. Each "±" value is the std of the 5 per-environment means.

| Method | Episodes | Success | SPL | Time steps | Collided / 1200 | Timed out / 1200 |
|---|---|---|---|---|---|---|
| Clean labels, m = 0.10 | 150 | 0.998 ± 0.005 | 0.911 ± 0.007 | 153.6 ± 2.2 | 0 | 3 |
| Current labels (P_proposed) | 150 | 0.993 ± 0.015 | 0.909 ± 0.015 | 154.9 ± 10.8 | 3 | 6 |
| OE-CLBF paper (A_oeclbf) | 150 | 0.963 ± 0.014 | 0.784 ± 0.054 | 220.6 ± 27.3 | 21 | 24 |

## 3. Paired tests (50 tasks, with each task's 3 trials averaged; Wilcoxon signed-rank)

| Comparison | Δ success | p | Δ SPL | p | Δ time steps | p |
|---|---|---|---|---|---|---|
| clean − current | +0.005 | 0.41 | +0.002 | 0.62 | -1.3 | 0.27 |
| clean − paper | +0.035 | 0.00017 | +0.127 | 8.9e-15 | -67.0 | 1.8e-15 |

## 4. Conclusion

- With an explicit 0.10 m margin, the clean labelling is **at least as good as the current labelling**. It had 0 collisions
  (current: 3) and 3 timeouts (current: 6), and its success, SPL and time steps are slightly better. None of these
  differences is statistically significant (p = 0.27 to 0.62), so the honest claim is "equivalent performance", not "better".
- Its results also vary less across environments (std of success 0.005 vs 0.015; std of time steps 2.2 vs 10.8).
- Like the current rule, it significantly beats the paper method on every metric (p < 1e-3).
- **Recommendation: replace the current rule with the clean rule at m = 0.10.** The clean rule performs the same, and its
  safety margin is a single explicit, documented parameter instead of a side effect of sampling sparsity, so it is easier
  to justify and to tune. The margin was chosen on development episodes only, and the test set was run once.
- Caveat: 0 vs 3 collisions out of 1200 is a small count, so the evidence for a safety improvement is weak. The evidence
  for no loss of safety is reasonable.

## Deviations from the prompt (no code or settings changed)

- I used `--workers 4` instead of 7 (cores minus 1). The first sweep with 7 workers failed with a numpy `ArrayMemoryError`:
  the machine has 7.7 GB of RAM and only about 0.4 GB was free. Worker count does not affect the results.
- I added a new script, `scripts/compare_clean_margin.py`, for steps 3 and 4. Its style follows `scripts/compare_planners.py`.
  On Windows it needs `PYTHONIOENCODING=utf-8` to print the Δ characters. No existing code was modified.
