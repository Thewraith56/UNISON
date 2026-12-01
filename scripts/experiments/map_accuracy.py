"""Offline (OE-CLBF paper Table 3 equivalent): accuracy of the learned safety function vs the number of training LiDAR readings,
for the SVM (OE-CLBF, its own labelling, C = 10, gamma = 4) and our Bayesian map (frozen parameters), plus the
local-window check of our map.

Protocol (paper App. E.1, made explicit). In each of the 5 test environments and for each repetition, robots are
placed at random free positions and take full 50-beam scans until N readings (beams) are collected,
N in {250, 500, 1000, 2500, 5000} (= 5 ... 100 scans). Both methods learn from exactly the same readings, each with
its own labelling rule. Evaluation:
  (a) paper-style: accuracy on 100 unseen readings (endpoints of beams from new random scans), label = hit / no hit,
      prediction = sign of h at the endpoint (h <= 0 -> "obstacle");
  (b) ground truth: 2000 random points in the arena; truly unsafe if the distance to an obstacle is < r (robot
      radius, configuration space). Reported: accuracy, FALSE-SAFE rate (truly unsafe but h > 0, the dangerous
      error) and OVER-CAUTIOUS rate (truly safe but h <= 0). Our map deliberately keeps a margin m = 0.10 m, so some
      over-caution is by design; we also report it against the m-inflated truth (distance < r + m).
Our map is evaluated with a global solve here (the question is about the map itself).
Local-window check: |h_window - h_global| for points within 0.8 m of the robot (the farthest point the controller and
sub-goal layer ever query), for 20 random robot positions after 50 scans.

    python scripts/experiments/map_accuracy.py --reps 5 --workers 4
Writes results/raw/map_accuracy/T3_map_accuracy.json and results/tables/T3_map_accuracy.md.
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os, yaml
import numpy as np
from multiprocessing import Pool
from scipy.linalg import cho_factor, cho_solve
from unison.benchmark.env import generate_world
from unison.benchmark.evaluate import ENV_SEED0
from unison.oeclbf.svm_cbf import SVMBarrier, lidar_samples
from unison.unison import BayesMap, scan_points_clean, scan_points, DEFAULTS

NS = (250, 500, 1000, 2500, 5000)


def free_points(rng, w, k, r):
    out = []
    while len(out) < k:
        p = rng.uniform([r, r], [w.width - r, w.height - r], size=(4 * k, 2))
        out += list(p[w.dist_to_obstacles(p) > r])
    return np.array(out[:k])


def global_h(mp, Q, beta):
    L = mp.c * mp.A.copy(); L[np.diag_indices(mp.K)] += mp.p0
    cf = cho_factor(L); m = cho_solve(cf, mp.c * mp.b)
    F = np.exp(-((Q[:, None, :] - mp.C[None]) ** 2).sum(-1) / (2 * mp.P["ls"] ** 2))
    var = np.einsum("ij,ji->i", F, cho_solve(cf, F.T))
    return -(F @ m + beta * np.sqrt(np.maximum(var, 1e-12)))


def rates(h, unsafe):
    safe_pred = h > 0
    return dict(acc=float(np.mean(safe_pred != unsafe)), false_safe=float(np.mean(safe_pred[unsafe])) if unsafe.any() else 0.0,
                over_cautious=float(np.mean(~safe_pred[~unsafe])))


def one(args):
    e, rep, P = args
    cfg = yaml.safe_load(open(str(CONFIG)))
    w = generate_world(np.random.default_rng(ENV_SEED0 + e), cfg["world"])
    rng = np.random.default_rng(1000 * e + rep + 555)
    r, d_max, L = cfg["agent"]["radius"], cfg["lidar"]["d_max"], cfg["lidar"]["n_rays"]
    ang = 2 * np.pi * np.arange(L) / L
    lab = scan_points_clean if P.get("labels") == "clean" else scan_points
    pos = free_points(rng, w, max(NS) // L, r)
    scans = [(p, w.lidar(p, ang, d_max)) for p in pos]
    # evaluation sets
    ev = []
    for p in free_points(rng, w, 10, r):
        d = w.lidar(p, ang, d_max); ev += [(p + d[l] * np.array([np.cos(ang[l]), np.sin(ang[l])]), d[l] < d_max - 1e-9) for l in range(L)]
    idx = rng.choice(len(ev), 100, replace=False)
    EZ = np.array([ev[i][0] for i in idx]); Ey = np.array([ev[i][1] for i in idx])
    Q = rng.uniform([0, 0], [w.width, w.height], size=(2000, 2)); dq = w.dist_to_obstacles(Q)
    rows = []
    for N in NS:
        k = N // L
        Zs, ys = zip(*[lidar_samples(p, d, ang, d_max, cfg["svm"]) for p, d in scans[:k]])
        bar = SVMBarrier(cfg["svm"]["C"], cfg["svm"]["gamma"]).fit(np.concatenate(Zs), np.concatenate(ys))
        mp = BayesMap(w.width, w.height, P)
        for p, d in scans[:k]:
            mp.update(*lab(p, d, ang, d_max, r, P))
        res = {}
        for name, hf in [("svm", lambda X: bar.value(X)), ("ours", lambda X: global_h(mp, X, P["beta"])),
                         ("ours_mean", lambda X: global_h(mp, X, 0.0))]:
            hz = hf(EZ); hq = hf(Q)
            res[name] = dict(paper_acc=float(np.mean((hz <= 0) == Ey)), **rates(hq, dq < r),
                             **{k2 + "_m": v for k2, v in rates(hq, dq < r + P.get("clean_margin", 0.1)).items()})
        rows.append(dict(env=e, rep=rep, N=N, **res))
    # local-window check after all scans
    err, at_robot, flips, n_pts = [], [], 0, 0
    for p in free_points(rng, w, 20, r):
        a = rng.uniform(0, 2 * np.pi, 200); rad = 0.8 * np.sqrt(rng.uniform(size=200))
        X = np.concatenate([p[None], p + np.stack([rad * np.cos(a), rad * np.sin(a)], 1)])
        hw, hg = mp.h_batch(X, p, P["beta"]), global_h(mp, X, P["beta"])
        err.append(np.max(np.abs(hw - hg))); at_robot.append(abs(hw[0] - hg[0]))
        flips += int(np.sum((hw > 0) != (hg > 0))); n_pts += len(X)
    return rows, dict(max=float(np.max(err)), median=float(np.median(err)), at_robot_max=float(np.max(at_robot)),
                      sign_flips=flips, points=n_pts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    P = dict(DEFAULTS, **json.load(open(str(FROZEN)))["params"])
    P.pop("record_traj", None)
    with Pool(a.workers) as pool:
        res = pool.map(one, [(e, k, P) for e in range(5) for k in range(a.reps)], chunksize=1)
    rows = [r for rr, _ in res for r in rr]
    W = [x for _, x in res]
    win = dict(max_abs_err=max(x["max"] for x in W), median_of_maxima=float(np.median([x["median"] for x in W])),
               at_robot_max=max(x["at_robot_max"] for x in W), sign_flips=sum(x["sign_flips"] for x in W),
               points=sum(x["points"] for x in W))
    (RAW / "map_accuracy").mkdir(parents=True, exist_ok=True); TABLES.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows, window_check=win), open(RAW / "map_accuracy" / "T3_map_accuracy.json", "w"), indent=1)
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    md = ["### Offline accuracy of the learned safety function vs number of training readings",
          f"(5 environments x {a.reps} repetitions; mean ± std; both methods learn from the same readings)", "",
          "| Readings | Method | Paper-style accuracy (100 readings) | Accuracy (2000 points) | False-safe | Over-cautious | Over-cautious vs r+m truth |",
          "|---|---|---|---|---|---|---|"]
    for N in NS:
        for name, lab in [("svm", "SVM (OE-CLBF)"), ("ours", "Ours, h = -(mu + beta sigma)"), ("ours_mean", "Ours, mean only (beta = 0)")]:
            R = [r[name] for r in rows if r["N"] == N]
            md.append(f"| {N} | {lab} | {f([x['paper_acc'] for x in R])} | {f([x['acc'] for x in R])} | "
                      f"{f([x['false_safe'] for x in R])} | {f([x['over_cautious'] for x in R])} | {f([x['over_cautious_m'] for x in R])} |")
    md += ["", "Local-window check (after 100 scans; 20 robot positions per run; 200 points within 0.8 m + the robot itself):",
           f"max |h_window - h_global| = {win['max_abs_err']:.3f}; median of per-position maxima = {win['median_of_maxima']:.3f}; "
           f"at the robot position (where the CBF is evaluated) max = {win['at_robot_max']:.3f}; "
           f"safe/unsafe sign disagreements = {win['sign_flips']} of {win['points']} points."]
    open(TABLES / "T3_map_accuracy.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
