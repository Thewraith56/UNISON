# Freezing the last open values (noise variance, memory time, sub-goal margin)

All selection was done on development episodes (seeds 90000+e / 91000+e). The test set (150 episodes x 8 agents)
was used once, for the frozen method only. Nothing was re-tuned on it.

Sanity check before starting: with default parameters, `run_episode_proposed` reproduced the first logged
`C_clean_m0.10` episode exactly (status `[1]*8` in both, steps equal: True).

## Noise variance: label-noise variance fitted by marginal likelihood

`scripts/fit_noise_var.py --workers 4` on 10 development episodes (every 10 steps), 1272 scan batches.

- Fitted `noise_var` = **0.0176** (best grid point 0.0158, then refined). The curve is in `results/noise_var_fit.png`
  and `results/noise_var_fit.json`.
- Log-evidence gain over 0.3: **+3.33e6** (-1.933e6 at 0.3 vs +1.399e6 at the optimum), summed over all batches.
- Joint check (reported only): the joint (prior_var, noise_var) grid optimum is prior_var 0.25, noise_var 0.0200.
  The noise value agrees with the 1-D fit; prior_var stays 1 (B4).

The data strongly prefer a much smaller noise variance than 0.3. Step 2 checks whether that helps in closed loop.

## memory time / sub-goal margin: development sweep (20 dev episodes x 8 agents per setting)

| Setting | Success | Collided | Timed out | SPL | Steps |
|---|---|---|---|---|---|
| REF (0.3, forget 0.9, d0.05) | 0.994 | 1 | 0 | 0.909 | 151.7 |
| fit 0.0176, tau1, d0.05 | 0.938 | 9 | 1 | 0.860 | 152.2 |
| fit 0.0176, tau1, d0 | 0.931 | 9 | 2 | 0.855 | 157.2 |
| fit 0.0176, tau3, d0.05 | 0.887 | 16 | 2 | 0.824 | 150.6 |
| fit 0.0176, tau3, d0 | 0.869 | 19 | 2 | 0.809 | 148.4 |
| 0.3, tau1, d0.05 | 0.994 | 1 | 0 | 0.911 | 151.0 |
| 0.3, tau1, d0 | 0.969 | 3 | 2 | 0.890 | 160.2 |
| 0.3, tau3, d0.05 | 0.931 | 11 | 0 | 0.859 | 146.2 |
| 0.3, tau3, d0 | 0.925 | 8 | 4 | 0.853 | 167.8 |

Decisions (rules fixed in advance in `scripts/dev_value_sweep.py`):

- **Noise variance: fitted noise_var 0.0176 REJECTED.** fit/tau1/d0.05 had 9 collisions vs 1 for REF, so `noise_var` stays **0.3**.
  The best-fitting noise level makes the map over-confident: it fits the labels better but is unsafe in closed loop.
  So 0.3 is now a deliberate, tested safety choice rather than an arbitrary one, but it is *not* the likelihood optimum.
- **Memory time: tau = 1 s.** With noise_var 0.3, tau 1 s gave 1 collision against 11 for tau 3 s. Longer memory clearly hurts.
- **Sub-goal margin: sub_margin stays 0.05.** sub_margin 0 gave 3 collisions and 2 timeouts against 1 and 0.

## Frozen parameters (`results/frozen_params.json`)

```json
{"labels": "clean", "clean_margin": 0.1, "noise_var": 0.3, "tau": 1.0, "sub_margin": 0.05}
```

The only change from `C_clean_m0.10` is that forgetting is now set by a memory time: tau = 1 s gives
forget = exp(-dt/1). The old forget 0.9 corresponds to tau of about 0.95 s.

## Test set (150 episodes x 8 agents), `results/final_vs_previous.md`

| Run | Episodes | Success | SPL | Time steps | Collided | Timed out |
|---|---|---|---|---|---|---|
| F_final | 150 | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 / 1200 | 3 / 1200 |
| C_clean_m0.10 | 150 | 0.998 ± 0.005 | 0.911 ± 0.007 | 153.6 ± 2.2 | 0 / 1200 | 3 / 1200 |
| A_oeclbf | 150 | 0.963 ± 0.014 | 0.784 ± 0.054 | 220.6 ± 27.3 | 21 / 1200 | 24 / 1200 |

| Comparison | d success | p | d SPL | p | d time steps | p |
|---|---|---|---|---|---|---|
| F_final - C_clean_m0.10 | +0.000 | nan | -0.000 | 0.48 | +0.4 | 0.24 |
| F_final - A_oeclbf | +0.035 | 0.00017 | +0.127 | 8.9e-15 | -66.7 | 7.6e-10 |

The success p-value against C_clean_m0.10 is `nan` because every per-episode success difference is zero, so the
Wilcoxon test is undefined (scipy warned about this). It is not an error in the run.

## Conclusion

The frozen method **kept the C_clean_m0.10 result**: identical success (0.998), SPL (0.911), 0 collisions and 3 timeouts
out of 1200 agents. Time steps differ by +0.4, which is not significant (p = 0.24). It was neither clearly worse nor better.
Against OE-CLBF it remains clearly better on success, SPL and time, with 0 vs 21 collisions.

Honest caveats:
- noise variance did not produce a new value. The marginal-likelihood fit (0.0176) was rejected on safety grounds, so `noise_var = 0.3`
  is justified by the closed-loop dev test, not by the evidence. A paper should say this plainly.
- memory time and sub-goal margin confirmed the existing values (tau 1 s is about equal to the old forget 0.9; sub_margin 0.05 kept).
  The freeze step makes the method's settings principled and documented. It does not improve performance.
