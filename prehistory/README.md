# Prehistory: the stages before the OE-CLBF benchmark

UNISON was designed in three stages before it was moved into the OE-CLBF reproduction (`unison/`). This folder keeps
the code of those stages because two results in the paper's Appendix B come from it. None of it is needed to reproduce
the main results. Python 3 with `numpy scipy scikit-learn matplotlib`; run each script from its own folder.

| Folder | Stage | Used in the paper |
|---|---|---|
| `survey/` | Which learner could replace the SVM? One static scene, LiDAR from several robots pooled, no control loop. | Learner-survey figure and the margin-bound table (App. B) |
| `prototype/` | The first closed-loop version of the whole architecture: one 10 x 10 m scene, 6 robots, own simulator and exact 2-D QP. | Cost-scaling figure (App. B; the timings are hard-coded in `scripts/figures/data_figs.py`) |
| `five_scene_comparison/` | The prototype against a literal SVM baseline on 5 scenes, before the OE-CLBF codebase existed. | Five-scene table (App. B) |

## survey/

| File | What it does |
|---|---|
| `sim.py`, `sim2.py` | Scene, simulated LiDAR, SVM on beam end points (and on points along each beam, `sim2.py`) |
| `bounds.py` | OE-CLBF's PAC margin bound against a sample-compression bound, on the same SVM (printed table) |
| `compare.py` | Nine learners on one pooled scan (SVM, GP mean, GP mean - 2 sd, Hilbert map, polynomial logistic, k-NN, MLP, GMM, DBSCAN + ellipses) -> `learner_comparison.png` |

The Gaussian process and the Hilbert map made the fewest false-safe errors; k-NN was jagged. That pointed to a kernel
map with an uncertainty, kept at constant memory by a fixed feature grid, which is what UNISON uses.

## prototype/

`sim.py` contains the whole prototype: world and analytic LiDAR, labelling, the Bayesian feature map (information form,
forgetting), a per-step SVM baseline, an exact 2-D CBF-QP, the sub-goal layer and OE-CLBF-style exploration.
`python sim.py bayes svm` runs the default scene; `fig.py` draws trajectories and the learned map.

## five_scene_comparison/

`python compare_architectures.py` (about 15 minutes) runs four variants on 5 scenes x 6 robots and writes `results/`.
One run per scene, so the table is indicative only; it is reported in the paper's appendix for that reason.

| Method | Robots reached goal | Scenes with a collision | Worst clearance (m) |
|---|---|---|---|
| UNISON prototype | 30/30 | 0 | +0.035 |
| SVM, OE-CLBF labels, exploration | 17/30 | 3 | -0.050 |
| SVM, our labels, exploration | 27/30 | 5 | -0.045 |
| SVM, our labels, our sub-goal layer | 26/30 | 3 | -0.007 |
