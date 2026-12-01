"""Fit the label-noise variance sigma_n^2 of the Bayesian map by maximising the marginal likelihood (type-II
maximum likelihood, the standard way to set a Bayesian regression's noise level) on DEVELOPMENT scans only.

Data. For each development episode (seeds 90000+e / 91000+e, never the test episodes) the reference method
(clean labels, m = 0.10) is run once to obtain realistic robot positions. Every `--every` steps, for every active
robot i, the batch is exactly what robot i adds to its map in that step: its own scan + every in-range neighbour's
scan, labelled with the clean rule. Each batch is one regression data set (Phi, y).

Model (same as the map, with prior variance sigma_p^2 = 1 fixed, B4):  y = Phi w + e,  w ~ N(0, sp2 I),  e ~ N(0, sn2 I)
  log p(y | sn2) = -1/2 [ y'y/sn2 - b' Lam^-1 b ] - 1/2 [ N log sn2 + K log sp2 + log|Lam| ] - N/2 log(2 pi)
  with Lam = I/sp2 + Phi'Phi/sn2,  b = Phi'y/sn2,  K = number of features the batch touches (the others cancel).
The objective is the sum over all batches; sn2 is chosen on a log grid, then refined.

    python scripts/fit_noise_var.py --workers 4
Writes results/raw/development/noise_var_fit.json (value + full curve) and noise_var_fit.png.
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, yaml
import numpy as np
from multiprocessing import Pool
from scipy.linalg import cho_factor, cho_solve
import scipy.sparse as sps
from unison.benchmark.env import generate_world, sample_task
from unison.unison import run_episode_unison, scan_points_clean, BayesMap, DEFAULTS

REF = dict(labels="clean", clean_margin=0.10)
GRID = np.logspace(-2, 1, 31)           # 0.01 ... 10


def batch_stats(mp, Z, Y):
    """Sufficient statistics of one batch restricted to the features it touches."""
    k, v = mp._sparse(Z)
    nz = v > 0
    cols, inv = np.unique(k[nz], return_inverse=True)
    rows = np.repeat(np.arange(len(Z)), k.shape[1]).reshape(k.shape)[nz]
    Phi = sps.csr_matrix((v[nz], (rows, inv)), shape=(len(Z), len(cols)))      # duplicates are summed
    return (Phi.T @ Phi).toarray(), Phi.T @ Y, float(Y @ Y), len(Y)


def log_ev(stats, sn2, sp2=1.0):
    G, c, yy, N = stats
    Lam = G / sn2 + np.eye(len(G)) / sp2
    cf = cho_factor(Lam, lower=True)
    b = c / sn2
    quad = yy / sn2 - b @ cho_solve(cf, b)
    logdet = 2 * np.log(np.diag(cf[0])).sum()
    return -0.5 * quad - 0.5 * (N * np.log(sn2) + len(G) * np.log(sp2) + logdet) - 0.5 * N * np.log(2 * np.pi)


def one(args):
    e, every = args
    cfg = yaml.safe_load(open(str(CONFIG)))
    w = generate_world(np.random.default_rng(90000 + e), cfg["world"])
    S, G, L = sample_task(np.random.default_rng(91000 + e), w, cfg["n_agents"], cfg["task"], cfg["agent"]["radius"])
    o = run_episode_unison(w, S, G, L, cfg, seed=0, params=dict(REF, record_traj=True))
    Pm = dict(DEFAULTS, **REF)
    mp = BayesMap(w.width, w.height, Pm)
    n_r = cfg["lidar"]["n_rays"]; d_max = cfg["lidar"]["d_max"]; r = cfg["agent"]["radius"]
    ang = 2 * np.pi * np.arange(n_r) / n_r
    curve = np.zeros(len(GRID))
    SP2 = [0.25, 0.5, 1.0, 2.0, 4.0]
    jc = np.zeros((len(SP2), len(GRID))); nb = 0
    for t in range(0, len(o["traj"]), every):
        P, st = o["traj"][t]
        scans = [scan_points_clean(P[i], w.lidar(P[i], ang, d_max), ang, d_max, r, Pm) for i in range(len(P))]
        for i in range(len(P)):
            if st[i] != 0: continue
            nb_ = [j for j in range(len(P)) if np.linalg.norm(P[i] - P[j]) <= cfg["comm_radius"]]
            Z = np.concatenate([scans[j][0] for j in nb_]); Y = np.concatenate([scans[j][1] for j in nb_])
            s = batch_stats(mp, Z, Y)
            curve += [log_ev(s, g) for g in GRID]
            for a, sp2 in enumerate(SP2):
                jc[a] += [log_ev(s, g, sp2) for g in GRID]
            nb += 1
    return curve, jc, nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--n_dev", type=int, default=10)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        res = pool.map(one, [(e, a.every) for e in range(a.n_dev)], chunksize=1)
    curve = sum(r[0] for r in res); jc = sum(r[1] for r in res); nb = sum(r[2] for r in res)
    k = int(np.argmax(curve))
    # refine: parabola in log(sn2) through the three grid points around the maximum
    if 0 < k < len(GRID) - 1:
        x = np.log(GRID[k - 1:k + 2]); y = curve[k - 1:k + 2]
        A = np.polyfit(x, y, 2); best = float(np.exp(-A[1] / (2 * A[0])))
    else:
        best = float(GRID[k])
    a_j, g_j = np.unravel_index(np.argmax(jc), jc.shape)
    SP2 = [0.25, 0.5, 1.0, 2.0, 4.0]
    out = dict(noise_var=round(best, 4), n_batches=int(nb), n_dev_episodes=a.n_dev, every_steps=a.every,
               grid=GRID.tolist(), log_evidence=curve.tolist(),
               log_evidence_at_0p3=float(np.interp(np.log(0.3), np.log(GRID), curve)),
               log_evidence_at_best=float(curve.max()),
               joint_check=dict(prior_var=SP2[a_j], noise_var=float(GRID[g_j]),
                                note="joint (sp2, sn2) grid optimum, reported only; sp2 stays 1 (B4)"))
    json.dump(out, open(DEV / "noise_var_fit.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 3.2)); plt.semilogx(GRID, curve - curve.max(), "o-", ms=3)
    plt.axvline(best, ls="--", c="k", lw=1, label=f"fitted {best:.3g}"); plt.axvline(0.3, ls=":", c="r", lw=1, label="old 0.3")
    plt.xlabel(r"label-noise variance $\sigma_n^2$"); plt.ylabel("log evidence (rel. to max)"); plt.legend(); plt.tight_layout()
    plt.savefig(DEV / "noise_var_fit.png", dpi=150)
    print(f"batches {nb}; fitted noise_var = {best:.4f}  (grid max {GRID[k]:.4f}); "
          f"log-evidence gain over 0.3: {out['log_evidence_at_best'] - out['log_evidence_at_0p3']:.1f}; joint check {out['joint_check']}")
