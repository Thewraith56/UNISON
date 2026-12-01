# Paper tables, rebuilt from results/raw/

Frozen UNISON parameters (`configs/frozen_params.json`): `{"labels": "clean", "clean_margin": 0.1, "noise_var": 0.3, "tau": 1.0, "sub_margin": 0.05}`

## Table 1: main comparison (150 test episodes, 1200 robot-runs)

| Method | Success | SPL | Time steps | Collided | Timed out | Map ms |
|---|---|---|---|---|---|---|
| OE-CLBF (reported) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | 4.0 |
| OE-CLBF (reproduction) | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 20 | 25 | 1.7 |
| **UNISON** | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 | 3 | 64.3 |

UNISON vs reproduction, Wilcoxon over 50 tasks: success p = 0.00028, SPL p = 1.2e-14, time steps p = 8e-10. Collision statistics: `results/tables/safety_stats.md`.

## Table 2: attribution  


| Map / labels / deadlock escape | Success | SPL | Time steps | Collided | Timed out | Map ms |
|---|---|---|---|---|---|---|
| SVM + GAT / OE-CLBF labels / exploration | 0.963 ± 0.014 | 0.784 ± 0.054 | 220.6 ± 27.3 | 21 | 24 | 1.1 |
| SVM + GAT / *our labels* / exploration | 0.970 ± 0.028 | 0.853 ± 0.035 | 183.1 ± 7.8 | 34 | 2 | 1.1 |
| SVM + GAT / sub-goal layer | 0.978 ± 0.023 | 0.847 ± 0.026 | 180.2 ± 19.8 | 3 | 24 | 0.9 |
| SVM + GAT / RTAA* | 0.963 ± 0.014 | 0.803 ± 0.047 | 207.7 ± 25.5 | 18 | 27 | 0.9 |
| Ours / exploration | 0.970 ± 0.010 | 0.849 ± 0.024 | 180.5 ± 7.3 | 36 | 0 | 14.5 |
| Ours / **sub-goal layer** | 0.993 ± 0.015 | 0.909 ± 0.015 | 154.9 ± 10.8 | 3 | 6 | 16.2 |
| Ours / RTAA* | 0.978 ± 0.017 | 0.910 ± 0.013 | 175.5 ± 10.0 | 12 | 15 | 14.8 |

Labels only (our labels vs OE-CLBF labels, same pipeline): SPL p = 7.2e-10, steps p = 1.2e-07. Labels fixed (ours / sub-goal vs SVM / our labels): success p = 0.0076. Sub-goal vs exploration on the SVM map: SPL p = 1.9e-06; on our map: success p = 0.0044. Our map vs SVM map: SPL p = 2.5e-06 (exploration), 4.8e-10 (sub-goal), 1.8e-09 (RTAA*).

## Table 3: with and without each method's deadlock escape

| Method | Success | SPL | Time steps | Collided | Timed out | QP infeasible / episode |
|---|---|---|---|---|---|---|
| OE-CLBF, exploration (reported) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | – |
| OE-CLBF, exploration (reproduction) | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 20 | 25 | – |
| OE-CLBF, none (reported) | 0.68 ± 0.24 | 0.62 ± 0.22 | 426.3 ± 208.4 | – | – | – |
| OE-CLBF, none (reproduction, earlier machine) | 0.705 ± 0.113 | 0.641 ± 0.108 | 386.1 ± 100.2 | 36 | 318 | – |
| UNISON, sub-goal layer | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 | 3 | 0 |
| UNISON, none | 0.805 ± 0.065 | 0.747 ± 0.061 | 267.7 ± 51.0 | 75 | 159 | 13.5 |

UNISON without the sub-goal layer: collisions in 54 of 150 episodes, kinds ['obstacle'].

## Appendix: offline accuracy of the safety function (5 environments x 5 repetitions)

| Readings | Method | Paper-style | Accuracy | False-safe | Over-cautious |
|---|---|---|---|---|---|
| 250 | SVM (OE-CLBF) | 0.911 | 0.937 | 0.574 | 0.012 |
| 250 | UNISON | 0.456 | 0.507 | 0.015 | 0.540 |
| 250 | UNISON, mean only | 0.911 | 0.936 | 0.540 | 0.018 |
| 1000 | SVM (OE-CLBF) | 0.948 | 0.970 | 0.196 | 0.014 |
| 1000 | UNISON | 0.795 | 0.886 | 0.021 | 0.123 |
| 1000 | UNISON, mean only | 0.956 | 0.972 | 0.179 | 0.013 |
| 5000 | SVM (OE-CLBF) | 0.971 | 0.986 | 0.017 | 0.014 |
| 5000 | UNISON | 0.963 | 0.979 | 0.006 | 0.022 |
| 5000 | UNISON, mean only | 0.978 | 0.984 | 0.057 | 0.012 |

Local-window check (100500 points): largest |Δh| at the robot 0.019, largest anywhere 0.838, sign changes 68 (0.07%).

## Appendix: which neighbours' scans are used

| Method | Success | SPL | Time steps | Collided | Timed out | Map ms |
|---|---|---|---|---|---|---|
| OE-CLBF (reported) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | 4.0 |
| OE-CLBF, GAT (reproduction) | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 20 | 25 | 1.7 |
| OE-CLBF, all neighbours (earlier machine) | 0.963 ± 0.016 | 0.806 ± 0.043 | 194.2 ± 16.8 | 44 | 0 | 2.0 |
| OE-CLBF, own scans only | 0.934 ± 0.019 | 0.759 ± 0.050 | 243.7 ± 24.9 | 20 | 59 | 1.5 |
| UNISON, all neighbours | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 | 3 | 64.3 |
| UNISON, own scans only | 0.968 ± 0.033 | 0.874 ± 0.028 | 182.1 ± 23.5 | 0 | 39 | 25.9 |

Positions are always shared (robot-robot CBFs); only the sharing of LiDAR scans changes.

## Appendix: sensitivity to each method's main hyperparameter

Reported OE-CLBF success for gamma = 0.3 ... 0.7: 0.99, 0.99, 0.99, 0.97, 0.94. Frozen values in bold.

| Setting | Success | SPL | Time steps | Collided | Timed out | Map ms |
|---|---|---|---|---|---|---|
| OE-CLBF, gamma = 0.3 | 0.961 ± 0.014 | 0.790 ± 0.046 | 207.2 ± 24.4 | 36 | 11 | 2.4 |
| OE-CLBF, gamma = 0.4 | 0.967 ± 0.016 | 0.790 ± 0.051 | 211.4 ± 31.1 | 24 | 16 | 2.2 |
| OE-CLBF, **gamma = 0.5** | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 20 | 25 | 1.7 |
| OE-CLBF, gamma = 0.6 | 0.952 ± 0.014 | 0.772 ± 0.048 | 226.9 ± 26.6 | 27 | 31 | 2.0 |
| OE-CLBF, gamma = 0.7 | 0.946 ± 0.023 | 0.770 ± 0.053 | 230.1 ± 25.8 | 24 | 41 | 2.0 |
| UNISON, beta = 0 | 0.975 ± 0.011 | 0.896 ± 0.011 | 158.2 ± 7.9 | 18 | 12 | 67.4 |
| UNISON, beta = 1 | 0.978 ± 0.022 | 0.898 ± 0.023 | 160.3 ± 18.1 | 12 | 15 | 67.3 |
| UNISON, **beta = 2** | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 | 3 | 64.3 |
| UNISON, beta = 3 | 0.985 ± 0.020 | 0.900 ± 0.019 | 163.7 ± 18.1 | 0 | 18 | 68.1 |
| UNISON, tau = 1/3 s | 0.998 ± 0.005 | 0.908 ± 0.005 | 155.1 ± 2.1 | 0 | 3 | 66.8 |
| UNISON, **tau = 1 s** | 0.998 ± 0.005 | 0.911 ± 0.007 | 154.0 ± 2.5 | 0 | 3 | 64.3 |
| UNISON, tau = 3 s | 0.970 ± 0.020 | 0.891 ± 0.016 | 150.6 ± 2.4 | 33 | 3 | 67.4 |

## Appendix: LiDAR update time T_u (control every 0.1 s)

Scans arrive every T_u seconds; positions still update every step.

| Setting | Reported succ. / SPL | OE-CLBF success | OE-CLBF SPL | OE coll. / t-out | UNISON success | UNISON SPL | UNISON coll. / t-out | p (success, SPL) |
|---|---|---|---|---|---|---|---|---|
| 0.10 s | 0.99 / 0.83 | 0.963 | 0.784 | 20 / 25 | 0.998 | 0.911 | 0 / 3 | 0.00028, 1.2e-14 |
| 0.15 s | 0.95 / 0.79 | 0.959 | 0.787 | 30 / 19 | 0.988 | 0.903 | 0 / 15 | 0.0049, 1.6e-10 |
| 0.20 s | 0.92 / 0.77 | 0.952 | 0.778 | 38 / 20 | 0.995 | 0.907 | 0 / 6 | 3.1e-05, 5.5e-13 |
| 0.25 s | 0.89 / 0.74 | 0.938 | 0.770 | 53 / 22 | 0.985 | 0.899 | 0 / 18 | 7.2e-05, 1e-10 |
| 0.30 s | 0.84 / 0.72 | 0.921 | 0.764 | 72 / 23 | 0.980 | 0.895 | 0 / 24 | 1.6e-05, 3.1e-10 |

## Appendix: LiDAR noise, uniform on [-eps, eps] per axis on every hit

The paper's noise was one-sided, [0, eps], so its reported values are not directly comparable.

| Setting | Reported succ. / SPL | OE-CLBF success | OE-CLBF SPL | OE coll. / t-out | UNISON success | UNISON SPL | UNISON coll. / t-out | p (success, SPL) |
|---|---|---|---|---|---|---|---|---|
| 0 m | 0.99 / 0.83 | 0.963 | 0.784 | 20 / 25 | 0.998 | 0.911 | 0 / 3 | 0.00028, 1.2e-14 |
| 0.005 m | 0.95 / 0.78 | 0.967 | 0.790 | 30 / 10 | 0.998 | 0.911 | 0 / 3 | 0.00042, 3.4e-14 |
| 0.01 m | 0.93 / 0.76 | 0.973 | 0.792 | 21 / 12 | 0.998 | 0.911 | 0 / 3 | 0.00016, 5.3e-15 |
| 0.025 m | 0.94 / 0.74 | 0.977 | 0.801 | 23 / 5 | 0.997 | 0.910 | 1 / 3 | 0.0014, 8.9e-15 |
| 0.05 m | 0.91 / 0.74 | 0.980 | 0.800 | 22 / 2 | 0.993 | 0.906 | 2 / 7 | 0.04, 5.7e-12 |
| 0.1 m | 0.86 / 0.72 | 0.965 | 0.768 | 39 / 3 | 0.991 | 0.904 | 2 / 9 | 0.0013, 4.4e-14 |

