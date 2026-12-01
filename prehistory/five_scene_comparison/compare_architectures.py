"""
Proposed architecture vs the paper's architecture (Gao et al., CoRL 2024), closed loop, several scenes.

Methods compared (same robots, same LiDAR, same QP controller, same robot-robot CBFs):
  A  PROPOSED        : Bayesian feature-map (memory + uncertainty, h = -(mu + 2 sigma)),
                       inflated labels, shared scans, sub-goal layer
  B  PAPER-LITERAL   : SVM re-trained every step on current scans of self + ALL neighbours
                       (gamma = 0, i.e. the paper's best case without GAT pruning),
                       laser END-POINT labels exactly as in Sec. 4.1, paper's exploration (App. B, Alg. 1)
  C  PAPER + OUR LABELS : as B, but with our inflated / class-balanced labels
  D  PAPER MAP + OUR PLANNER : as C, but with our sub-goal layer instead of the paper's exploration

Not reproduced: the GAT (it can only REMOVE neighbour data, so B/C/D use all neighbours = upper bound
of the paper's map quality), and the CLF-with-slack form of the QP (all methods share one CBF-QP).

Usage:  python compare_architectures.py            (all scenes)
        python compare_architectures.py 0 2        (only scenes 0 and 2)
Outputs go to ./results/
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "prototype"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import sim

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)

S0 = np.array([[0.3,0.3],[9.7,0.3],[0.3,5.0],[0.3,9.7],[9.7,9.7],[5.0,0.2]])
G0 = np.array([[9.7,9.7],[0.3,9.7],[9.7,5.0],[9.7,0.3],[0.3,0.3],[5.0,9.8]])
ORIG = (sim.CIRC.copy(), sim.RECT.copy())

def random_scene(seed):
    """3 circles + 2 rectangles in the middle of a 10x10 field, non-overlapping, away from starts/goals."""
    rng = np.random.default_rng(seed)
    while True:
        C = np.c_[rng.uniform(2, 8, (3, 2)), rng.uniform(0.6, 1.1, 3)]
        R = []
        for _ in range(2):
            c = rng.uniform(2, 8, 2); w, h = rng.uniform(0.8, 2.0, 2)
            R.append([c[0]-w/2, c[1]-h/2, c[0]+w/2, c[1]+h/2])
        R = np.array(R)
        sim.CIRC, sim.RECT = C, R
        pts = np.r_[S0, G0]
        if min(sim.clearance(p) for p in pts) < 0.8: continue
        # obstacles must not overlap (keep >= 0.6 m corridors)
        blobs = [(c[:2], c[2]) for c in C] + [(((r[0]+r[2])/2, (r[1]+r[3])/2), 0.5*np.hypot(r[2]-r[0], r[3]-r[1])) for r in R]
        ok = all(np.linalg.norm(np.subtract(a[0], b[0])) > a[1]+b[1]+0.6 for i, a in enumerate(blobs) for b in blobs[i+1:])
        if ok: return C, R

SCENES = [("scene0_original", ORIG)] + [(f"scene{k}_random_seed{k}", random_scene(k)) for k in range(1, 5)]

METHODS = [
    ("A_PROPOSED",                 dict(method="bayes", labels="ours",  planner="subgoal")),
    ("B_PAPER_LITERAL",            dict(method="svm",   labels="paper", planner="paper_explore")),
    ("C_PAPER_plus_our_labels",    dict(method="svm",   labels="ours",  planner="paper_explore")),
    ("D_PAPER_map_plus_our_planner", dict(method="svm", labels="ours",  planner="subgoal")),
]

def world(ax):
    for cx, cy, r in sim.CIRC: ax.add_patch(Circle((cx, cy), r, color="0.7", zorder=0))
    for x0, y0, x1, y1 in sim.RECT: ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, color="0.7", zorder=0))
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

def main(which):
    rows = []
    for si, (sname, (C, R)) in enumerate(SCENES):
        if which and si not in which: continue
        sim.CIRC, sim.RECT = np.array(C), np.array(R)
        fig, axs = plt.subplots(1, len(METHODS), figsize=(5.2*len(METHODS), 5.6))
        for ax, (mname, kw) in zip(axs, METHODS):
            t0 = time.time()
            r = sim.run(**kw, S=S0, G=G0)
            wall = time.time() - t0
            row = dict(scene=sname, method=mname, success_rate=round(r["success"], 3),
                       reached=f"{int(round(r['success']*6))}/6", collided=r["collided"],
                       min_obstacle_clearance_m=round(r["min_obstacle_clearance"], 3),
                       min_robot_gap_m=round(r["min_agent_gap"], 3),
                       mean_arrival_s=None if np.isnan(r["mean_arrival_s"]) else round(r["mean_arrival_s"], 2),
                       steps=r["steps"], map_ms_per_robot_step=round(r["ms_per_agent_step"], 1),
                       explore_events=r["explore_events"], qp_infeasible=r["qp_infeasible"], wall_s=round(wall, 1))
            rows.append(row); print(json.dumps(row), flush=True)
            world(ax); T = r["traj"]; cols = plt.cm.tab10(np.arange(6))
            for i in range(6):
                ax.plot(T[:, i, 0], T[:, i, 1], c=cols[i], lw=1.8)
                ax.plot(*S0[i], "o", c=cols[i], ms=6); ax.plot(*G0[i], "*", c=cols[i], ms=13, mec="k")
                ax.plot(*T[-1, i], "s", c=cols[i], ms=6, mec="k")
            ax.set_title(f"{mname}\nreached {row['reached']} | min clearance {row['min_obstacle_clearance_m']:+.2f} m"
                         + (" | COLLISION" if r["collided"] else ""), fontsize=9.5)
        fig.suptitle(sname, fontsize=12); plt.tight_layout()
        fig.savefig(os.path.join(OUT, f"{sname}.png"), dpi=95); plt.close(fig)
    return rows

def summarise(rows):
    import collections
    lines = ["| Method | Scenes | Robots reached goal | Scenes with a collision | Worst min clearance (m) | Mean arrival time (s) | Map ms / robot-step |",
             "|---|---|---|---|---|---|---|"]
    by = collections.OrderedDict()
    for r in rows: by.setdefault(r["method"], []).append(r)
    for m, rs in by.items():
        reached = sum(int(x["reached"].split("/")[0]) for x in rs); total = 6*len(rs)
        arr = [x["mean_arrival_s"] for x in rs if x["mean_arrival_s"] is not None]
        lines.append(f"| {m} | {len(rs)} | {reached}/{total} ({100*reached/total:.0f}%) | {sum(x['collided'] for x in rs)} | "
                     f"{min(x['min_obstacle_clearance_m'] for x in rs):+.3f} | {np.mean(arr):.1f} | {np.mean([x['map_ms_per_robot_step'] for x in rs]):.1f} |")
    return "\n".join(lines)

if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]]
    rows = main(which)
    tag = "_".join(map(str, which)) if which else "all"
    with open(os.path.join(OUT, f"rows_{tag}.json"), "w") as f: json.dump(rows, f, indent=1)
    if not which:
        s = summarise(rows); print("\n" + s)
        with open(os.path.join(OUT, "summary.md"), "w") as f: f.write(s + "\n")
