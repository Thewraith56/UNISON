# Reproducibility

## Protocol

- **Benchmark.** 8 robots in an 8 x 6 m arena with 6 obstacles; 50-beam LiDAR, 1.5 m range; communication radius 2.5 m;
  control every 0.1 s; at most 1000 steps. Every setting is in `configs/base.yaml`.
- **Test set.** 5 environments x 10 tasks x 3 trials = 150 episodes (1200 robot-runs), seeds from 1000 (environments),
  2000 (tasks) and 3000 (trials). Every method runs on exactly the same episodes.
- **Development set.** Seeds from 90000. Every design choice and parameter of UNISON was set on development episodes,
  by selection rules written down before the run they applied to (`results/raw/development/`). The expert data for the
  attention network uses seeds from 50000.
- **The one exception.** An early labelling variant (margin 0.05 m) was run on part of the test set before being
  discarded; its 63 episodes are kept in `results/raw/development/C_clean_m0.05_discarded_first63.jsonl` and the
  episode is reported in the paper's appendix.

## Determinism and the statistical unit

UNISON has no random component. Without sensor noise, its three trials of a task are identical (the script checks
this for every run), so the effective sample is 50 tasks and 400 distinct robot-runs, not 150 and 1200. Every
statistical test therefore uses the task as the unit:

- paired Wilcoxon signed-rank tests over the 50 tasks, with the three trials of a task averaged first
  (`scripts/analysis/make_paper_tables.py`);
- Fisher's exact test on the number of tasks with at least one collision, and exact Clopper-Pearson intervals on
  distinct robot-runs and on tasks (`scripts/analysis/safety_stats.py`).

OE-CLBF's exploration is random, so its trials differ and all 1200 robot-runs count.

## Machines

| Runs | Machine |
|---|---|
| UNISON (main, development, noise, own-scans-only, without sub-goal layer) and the main OE-CLBF baseline | Laptop, Python 3.12, versions in `requirements.txt` |
| OE-CLBF: all neighbours, without exploration; all attribution runs | An earlier machine with a different scikit-learn version |
| Sensitivity, LiDAR update time | Cloud CPU sessions, same versions as the laptop (`results/reproducibility/cloud_runs/`) |

On the earlier machine the main baseline had 21 collisions and 24 timeouts; on the laptop, 20 and 25. Both logs are
kept (`results/raw/attribution/A_oeclbf_earlier_machine.jsonl`, `results/raw/main/A_oeclbf.jsonl`), and each table
compares runs from the same machine where it matters (the attribution table uses the earlier-machine baseline).

UNISON's results do not depend on the machine: the deadlock run repeated on cloud matched the laptop in 150 of 150
episodes, and the reorganised code reproduces the logged test episodes exactly (status, steps and path length).
OE-CLBF's SVM can change slightly with the scikit-learn and numpy versions, so pin `requirements.txt` to reproduce
its logs exactly.

## Regression test

```bash
python -m tests.test_regression     # about 4 minutes; must print ALL PASS
```

It checks that the OE-CLBF and UNISON episode loops give bit-identical results to frozen reference copies
(`tests/reference/`), that the sensor model is a no-op at its default settings, that UNISON reproduces the first
logged episodes of `F_final` and `C_clean_m0.10`, and that the update-time and noise models behave as specified. Every
batch of runs made after the sensor model was added was preceded by this test.

## Reproduction logs

`results/reproducibility/reproduction_logs/` holds the per-episode logs shipped with the OE-CLBF reproduction before
UNISON existed; `results/reproducibility/rerun_earlier_machine/` is a later rerun of the baseline, identical in status
and steps in all 150 episodes.
