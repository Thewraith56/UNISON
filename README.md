# UNISON: UNcertainty-aware Information Sharing for Online Navigation

Safe multi-robot navigation in unknown environments, with no offline training.

Each robot keeps a Bayesian map of where it may go, built online from its own LiDAR scans and its neighbours'.
The map's uncertainty enters a control barrier function, so space nobody has scanned counts as unsafe. A
deterministic sub-goal layer leads robots out of dead ends. UNISON is a simpler alternative to
[OE-CLBF](https://proceedings.mlr.press/v270/gao25c.html) (Gao, Yang, Bayrooti and Prorok, CoRL 2024), which retrains an SVM at every
step, selects neighbours with an attention network trained offline, and escapes dead ends by random exploration. Both
methods are evaluated here in the same code, on the same 150 test episodes.

<p align="center"><img src="docs/figures/teaser.png" width="420" alt="Eight robots reaching their goals with UNISON"></p>

## Results

Main comparison on OE-CLBF's benchmark: 8 robots, 150 test episodes (1200 robot-runs).

| Method | Success ↑ | SPL ↑ | Time steps ↓ | Collided ↓ | Timed out ↓ | Map ms / step |
|---|---|---|---|---|---|---|
| OE-CLBF (reported in the paper) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | 4.0 |
| OE-CLBF (our reproduction) | 0.963 ± 0.012 | 0.784 ± 0.051 | 221.0 ± 25.6 | 20 | 25 | 1.7 |
| **UNISON** | **0.998 ± 0.005** | **0.911 ± 0.007** | **154.0 ± 2.5** | **0** | **3** | 64.3 |

- **Better on every reported metric.** UNISON beats both the reported and the reproduced OE-CLBF on success, path
  efficiency (SPL) and time to goal.
- **No collisions.** With 0 collisions in 400 distinct robot-runs, UNISON's collision rate is below 0.92% per robot-run (exact 95% bound).
- **Robust to slow sensing.** With LiDAR scans up to three times less frequent, UNISON stays collision-free while
  OE-CLBF's collisions rise from 20 to 72. Under LiDAR noise up to the robot radius, UNISON has at most 2 collisions,
  against 20–39.
- **The price is computation:** 64 ms per robot per step in unoptimised Python, against 1.7 ms for the SVM.

<p align="center"><img src="docs/figures/robustness.png" width="900" alt="Collisions and success under slower and noisier LiDAR"></p>

Further experiments separate the effects of the labels, the map and the deadlock escape, and test sensitivity,
information sharing, offline map accuracy and removing the deadlock escape. All of them are in
[`results/tables/paper_tables.md`](results/tables/paper_tables.md), regenerated from the raw logs.

## How it works

<p align="center"><img src="docs/figures/map_fields.png" width="900" alt="SVM safety value next to UNISON's mean, uncertainty and safety value"></p>

1. **Labelling.** Points along every LiDAR beam are labelled free (−1) or obstacle (+1). An empty gap of width 2m is
   left in front of every surface, so the learned boundary settles a margin m = 0.10 m before contact.
2. **Map.** Bayesian linear regression on a fixed grid of Gaussian bumps (0.2 m spacing), stored in information form.
   A new scan is added to two sums, so the update is exact and order-independent and keeps no past data. Old
   evidence fades with a memory time of 1 s.
3. **Sharing.** Robots exchange raw labelled scans, and add each in-range neighbour's scan once. There is
   no neighbour selection and nothing to train.
4. **Safety value.** h(z) = −(μ(z) + 2σ(z)). A point is safe only if the pessimistic end of the belief is free.
   Unscanned space keeps its prior uncertainty  and is unsafe. The SVM above, by contrast, calls much of
   the unseen space safe.
5. **Sub-goal layer.** Every 0.5 s, the robot picks a nearby point (2 rings x 24 directions) whose straight path the
   map calls safe. It prefers progress towards the goal and penalises places visited recently.
6. **Controller.** OE-CLBF's CBF-CLF-QP and robot-robot barrier functions, unchanged.

Every formula and parameter value is in [`docs/architecture.md`](docs/architecture.md).

## Installation

```bash
git clone <this repository> && cd unison
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
```

Python 3.10+. `requirements.txt` pins the versions used for every reported run. OE-CLBF's SVM can change slightly
with other scikit-learn or numpy versions; UNISON does not.

## Reproducing the paper

All commands run from the repository root. Every runner uses multiprocessing (`--workers`) and is deterministic given
the seeds. The times below are for a 4-core laptop.

```bash
python -m tests.test_regression                       # sanity check, about 4 min; must print ALL PASS

# rebuild every table and the safety statistics from the included logs (seconds)
python scripts/analysis/make_paper_tables.py          # -> results/tables/paper_tables.md
python scripts/analysis/safety_stats.py               # -> results/tables/safety_stats.md

# rerun the experiments themselves
python scripts/baseline/run_eval.py A_oeclbf --workers 4      # OE-CLBF, about 15 min
python scripts/experiments/run_unison.py --workers 4          # UNISON (frozen parameters), about 1 h
python scripts/experiments/run_label_swap.py                  # attribution: our labels inside OE-CLBF
python scripts/experiments/run_hybrids.py H1_svm_gat_plus_our_subgoal H2_our_map_plus_their_exploration \
       H3_svm_gat_plus_rtaa R_our_map_plus_rtaa               # attribution: map x deadlock escape
python scripts/experiments/run_tables.py --list               # sharing, sensitivity, deadlock, update time, noise
python scripts/experiments/run_tables.py --table T7 --workers 4
python scripts/experiments/map_accuracy.py --reps 5 --workers 4

# how the parameters were chosen (development episodes only)
python scripts/experiments/fit_noise_var.py && python scripts/experiments/dev_value_sweep.py
python scripts/experiments/dev_margin_sweep.py

# figures (written to results/figures/)
python scripts/figures/data_figs.py
python scripts/figures/run_traj.py unison 0 4 0 && python scripts/figures/traj_figs.py fig1
```

Every runner writes one JSON line per episode to `results/raw/` (and can resume after an interruption). The table
scripts read only those files. [`results/README.md`](results/README.md) maps each file to the paper's tables and
figures.

## Repository layout

```
unison/                 the package
  benchmark/            world and obstacle generator, LiDAR and sensor models, CBF-CLF-QP, evaluation protocol
  oeclbf/               the OE-CLBF baseline: SVM safety function, graph attention network, episode loop
  unison.py             UNISON: labelling, Bayesian map, safety value, sub-goal layer, episode loop
  planners/             RTAA* and the map x deadlock-escape hybrids used for attribution
  paths.py              every file location
configs/                benchmark settings (base.yaml) and UNISON's frozen parameters
scripts/                baseline/, experiments/, analysis/, figures/, cloud_runs/ (archived run records)
results/                raw per-episode logs, generated tables, trained attention network, reproducibility logs
prehistory/             the learner survey, the first prototype and its five-scene comparison (paper appendix B)
tests/                  regression test against frozen reference copies, unit tests
docs/                   architecture, the OE-CLBF reproduction, reproducibility notes
```

## Evaluation protocol in brief

- **Parameter selection.** Every design choice and parameter was set on development episodes (seeds from 90000),
  never on the test episodes (seeds from 1000). The selection rules were fixed before the runs they applied to.
- **Statistical unit.** UNISON is deterministic, so its three trials of each task are identical. Statistics therefore
  use the 50 tasks (and 400 distinct robot-runs) as the unit.
- **Baseline.** The baseline is an open reimplementation of OE-CLBF written for this study. It reaches 0.963 success
  against the reported 0.99, and reproduces its own logged episodes in 150 of 150 cases. Wherever the paper reports
  a value, we show it next to the reproduction.

Details: [`docs/reproducibility.md`](docs/reproducibility.md) and
[`docs/oeclbf_reproduction.md`](docs/oeclbf_reproduction.md).

## Limitations

- **Setting.** Single-integrator robots, static obstacles, and ideal communication and localisation.
- **Dependence on the sub-goal layer.** Closed-loop safety needs the map and the sub-goal layer together. Without the
  layer, UNISON had 75 collisions.
- **Evidence, not proof.** The safety evidence is empirical. The standard confidence bounds for this kind of map turned
  out to be either false or too wide to use (`results/extra/band_coverage.md`).
- **One benchmark.** All results come from one benchmark with open layouts and 8 robots, and from one baseline.

## Citation

If you use this code, please cite it (see [`CITATION.cff`](CITATION.cff)) and the OE-CLBF paper:

```bibtex
@inproceedings{gao2024provably,
  title     = {Provably Safe Online Multi-Agent Navigation in Unknown Environments},
  author    = {Gao, Zhan and Yang, Guang and Bayrooti, Jasmine and Prorok, Amanda},
  booktitle = {Proceedings of The 8th Conference on Robot Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {270},
  pages     = {5466--5486},
  year      = {2025}
}
```

## License

MIT; see [`LICENSE`](LICENSE).
