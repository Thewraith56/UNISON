# Results

Every number in the paper is computed from the per-episode logs in `raw/` by the scripts in `scripts/analysis/`.
One line of a `.jsonl` file is one episode: `env`, `task`, `trial`, and per robot `status` (1 success, 2 collision,
0 timeout), `steps`, `success`, `spl`, `path_len`, `collision_kind`, plus `svm_ms` (safety-map time per robot per
step, for both methods).

| Folder | Paper | Runs |
|---|---|---|
| `raw/main/` | Table 1 | `A_oeclbf` (OE-CLBF reproduction), `F_final` (UNISON, frozen parameters) |
| `raw/attribution/` | Table 2 | labels swapped into OE-CLBF (`L_`), two maps x three deadlock escapes (`H1_`, `H2_`, `H3_`, `R_`, `P_unison_old_labels`), and the baseline from the same machine (`A_oeclbf_earlier_machine`) |
| `raw/deadlock/` | Table 3 | OE-CLBF without exploration (`D_`), UNISON without the sub-goal layer (`T6_`) |
| `raw/map_accuracy/` | Fig. 6, appendix table | offline accuracy for 5 environments x 5 repetitions, and the local-window check |
| `raw/sharing/` | appendix | all neighbours (`X_`), own scans only (`T4_`) |
| `raw/sensitivity/` | appendix | OE-CLBF attention threshold, UNISON's beta and memory time (`T5_`) |
| `raw/update_time/` | Fig. 7, appendix | slower LiDAR updates (`T7_`) |
| `raw/noise/` | Fig. 7, appendix | LiDAR noise (`T8_`) |
| `raw/development/` | appendices B, C | development sweeps, the likelihood fit of the noise variance, the labelling-margin study and the discarded m = 0.05 run |
| `tables/` | all tables | `paper_tables.md` and `safety_stats.md`, regenerated from `raw/` |
| `extra/` | not in the paper | coverage of the band mu +- beta sigma (offline; see below) |
| `models/` | | OE-CLBF's trained attention network, its training loss and the expert data it was trained on |
| `reproducibility/` | | the reproduction's original logs, the earlier-machine rerun, and the cloud session logs |

`extra/band_coverage.md` measures how often the interval mu +- beta sigma contains the true label. Two-sided coverage
looks healthy, but on unsafe points the upper edge reaches the label on only 0.90, 0.75 and 0.61 of points at 250, 1000
and 5000 readings, while the decision h <= 0 stays correct on 98-99.6% of them. The band is not a calibrated
confidence interval; the safety decision is what works. It is kept here as a measured property of the map.
