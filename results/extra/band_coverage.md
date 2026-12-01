### Empirical coverage of the confidence band mu ± beta sigma
(5 environments x 5 repetitions; noise_var = 0.3, prior_var = 1.0; theory width for delta = 0.05 with plug-in constants, see scripts/experiments/band_coverage.py)

| Readings | beta | Two-sided coverage, all | Two-sided, seen | Safety-side coverage, all | Safety-side, seen | Decision-level: h <= 0 on unsafe | Free space usable (h > 0 on free) |
|---|---|---|---|---|---|---|---|
| 250 | 2 (used) | 0.990 ± 0.005 | 0.983 ± 0.010 | 0.904 ± 0.051 | 0.838 ± 0.066 | 0.990 ± 0.010 | 0.490 ± 0.080 |
| 250 | theory ≈ 41.8 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 1000 | 2 (used) | 0.974 ± 0.005 | 0.972 ± 0.005 | 0.745 ± 0.054 | 0.740 ± 0.052 | 0.979 ± 0.014 | 0.909 ± 0.058 |
| 1000 | theory ≈ 63.9 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 5000 | 2 (used) | 0.955 ± 0.006 | 0.955 ± 0.006 | 0.605 ± 0.046 | 0.605 ± 0.046 | 0.996 ± 0.005 | 1.000 ± 0.000 |
| 5000 | theory ≈ 86.4 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |

A safety-side coverage below 1 means points that are truly unsafe (under the labelling convention) and still lie above the band's upper edge (mu + beta sigma < 1). The controller itself only needs mu + beta sigma >= 0 there (h <= 0); that weaker, decision-level rate is 1 - false-safe in the map-accuracy table. A two-sided coverage well below 1 - delta = 0.95 for beta_theory would indicate the realisability or noise assumptions are badly violated. The last column shows the price of each width: the fraction of truly free points the robot may still enter.
