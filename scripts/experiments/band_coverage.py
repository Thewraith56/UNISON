"""Empirical check of the confidence band behind UNISON's safety function h = -(mu + beta sigma).

Question: how often does the TRUE label lie inside the map's band mu(z) +- beta sigma(z)? This is measured at two
widths: beta = 2 (used by the method) and the theoretical width of the self-normalised bound (Abbasi-Yadkori et al.
2011), for delta = 0.05.

The true label follows the method's own (clean) labelling convention, defined everywhere from the exact geometry:
    f(z) = +1  if dist(z, obstacles) <= r            (grown obstacle; points inside obstacles included)
    f(z) = -1  if dist(z, obstacles) >  r + 2m       (free with margin)
    points with r < dist <= r + 2m are the deliberate unlabelled gap and are excluded.

Two coverages are reported:
  two-sided   |f - mu| <= beta sigma                     (what a standard confidence band claims)
  safety-side f <= mu + beta sigma on f = +1 points      (the only side safety needs: a failure here means h > 0 on
                                                          a truly unsafe point, i.e. the band failed in the dangerous
                                                          direction)
They are computed over all points, and separately over "seen" points (within the LiDAR range d_max of at least one
scan position), because the band is only expected to be tight where there is data.

Theoretical width. The map's posterior is Lambda = I / sp2 + Phi'Phi / sn2, i.e. ridge regression with lambda = sn2 / sp2
and V = sn2 Lambda. The bound states |f - mu| <= b_AY ||phi||_{V^-1} = (b_AY / sn) sigma(z), with
    b_AY = R sqrt(2 ln(det(V)^1/2 det(lambda I)^-1/2 / delta)) + sqrt(lambda) S,
    ln(det(V) / det(lambda I)) = ln det(sp2 Lambda).
The constants are plug-ins: R = sn (the model's own noise level) and S = ||posterior mean weights||. The true S is
unknown, so beta_theory is an estimate of the theory's width, not a certified constant.

Same data protocol as the map-accuracy experiment: 5 test environments x reps, random free scan positions, N readings; global solve; no
forgetting (offline, static map).
    python scripts/experiments/band_coverage.py --reps 5 --workers 4
Writes results/extra/band_coverage.json and .md (not in the paper).
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os, yaml
import numpy as np
from multiprocessing import Pool
from scipy.linalg import cho_factor, cho_solve
from unison.benchmark.env import generate_world
from unison.benchmark.evaluate import ENV_SEED0
from unison.unison import BayesMap, scan_points_clean, DEFAULTS
from map_accuracy import free_points

NS = (250, 1000, 5000)
DELTA = 0.05


def posterior(mp):
    L = mp.c * mp.A.copy(); L[np.diag_indices(mp.K)] += mp.p0
    cf = cho_factor(L); m = cho_solve(cf, mp.c * mp.b)
    return cf, m, 2 * np.log(np.diag(cf[0])).sum()


def one(args):
    e, rep, P = args
    cfg = yaml.safe_load(open(str(CONFIG)))
    w = generate_world(np.random.default_rng(ENV_SEED0 + e), cfg["world"])
    rng = np.random.default_rng(1000 * e + rep + 777)
    r, d_max, Lb = cfg["agent"]["radius"], cfg["lidar"]["d_max"], cfg["lidar"]["n_rays"]
    m_c = P.get("clean_margin", 0.10)
    ang = 2 * np.pi * np.arange(Lb) / Lb
    pos = free_points(rng, w, max(NS) // Lb, r)
    Q = rng.uniform([0, 0], [w.width, w.height], size=(3000, 2)); dq = w.dist_to_obstacles(Q)
    keep = (dq <= r) | (dq > r + 2 * m_c); Q, dq = Q[keep], dq[keep]
    f = np.where(dq <= r, 1.0, -1.0)
    sp2, sn2 = P["prior_var"], P["noise_var"]
    rows = []
    for N in NS:
        k = N // Lb
        mp = BayesMap(w.width, w.height, P)
        for p in pos[:k]:
            mp.update(*scan_points_clean(p, w.lidar(p, ang, d_max), ang, d_max, r, P))
        cf, mw, logdetL = posterior(mp)
        F = np.exp(-((Q[:, None, :] - mp.C[None]) ** 2).sum(-1) / (2 * P["ls"] ** 2))
        mu = F @ mw
        sig = np.sqrt(np.maximum(np.einsum("ij,ji->i", F, cho_solve(cf, F.T)), 1e-12))
        lam = sn2 / sp2
        logdet_ratio = logdetL + mp.K * np.log(sp2)            # ln det(sp2 * Lambda) = ln det(V) - ln det(lambda I)
        b_ay = np.sqrt(sn2) * np.sqrt(2 * (0.5 * logdet_ratio + np.log(1 / DELTA))) + np.sqrt(lam) * np.linalg.norm(mw)
        beta_th = b_ay / np.sqrt(sn2)
        seen = np.min(np.linalg.norm(Q[:, None] - pos[:k][None], axis=2), axis=1) <= d_max
        res = dict(env=e, rep=rep, N=N, beta_theory=float(beta_th), n_points=int(len(Q)), n_seen=int(seen.sum()))
        for bn, b in (("b2", 2.0), ("bth", beta_th)):
            two = np.abs(f - mu) <= b * sig
            safe_side = (f <= mu + b * sig)
            un = f > 0
            res[bn] = dict(two_all=float(two.mean()), two_seen=float(two[seen].mean()),
                           decision_all=float(np.mean(mu[un] + b * sig[un] >= 0)) if un.any() else 1.0,
                           free_usable=float(np.mean(-(mu[~un] + b * sig[~un]) > 0)),
                           safe_all=float(safe_side[un].mean()) if un.any() else 1.0,
                           safe_seen=float(safe_side[un & seen].mean()) if (un & seen).any() else 1.0)
        rows.append(res)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    P = dict(DEFAULTS, **json.load(open(str(FROZEN)))["params"]); P.pop("record_traj", None)
    with Pool(a.workers) as pool:
        rows = [r for rr in pool.map(one, [(e, k, P) for e in range(5) for k in range(a.reps)], chunksize=1) for r in rr]
    EXTRA.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows, delta=DELTA, params=P), open(EXTRA / "band_coverage.json", "w"), indent=1, default=str)
    f = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    md = ["### Empirical coverage of the confidence band mu ± beta sigma",
          f"(5 environments x {a.reps} repetitions; noise_var = {P['noise_var']}, prior_var = {P['prior_var']}; "
          f"theory width for delta = {DELTA} with plug-in constants, see scripts/experiments/band_coverage.py)", "",
          "| Readings | beta | Two-sided coverage, all | Two-sided, seen | Safety-side coverage, all | Safety-side, seen | Decision-level: h <= 0 on unsafe | Free space usable (h > 0 on free) |",
          "|---|---|---|---|---|---|---|---|"]
    for N in NS:
        R = [r for r in rows if r["N"] == N]
        for bn, lab in (("b2", "2 (used)"), ("bth", f"theory ≈ {np.mean([r['beta_theory'] for r in R]):.1f}")):
            X = [r[bn] for r in R]
            md.append(f"| {N} | {lab} | {f([x['two_all'] for x in X])} | {f([x['two_seen'] for x in X])} | "
                      f"{f([x['safe_all'] for x in X])} | {f([x['safe_seen'] for x in X])} | "
                      f"{f([x['decision_all'] for x in X])} | {f([x['free_usable'] for x in X])} |")
    md += ["", "A safety-side coverage below 1 means points that are truly unsafe (under the labelling convention) and still "
           "lie above the band's upper edge (mu + beta sigma < 1). The controller itself only needs mu + beta sigma >= 0 there "
           "(h <= 0); that weaker, decision-level rate is 1 - false-safe in the map-accuracy table. A two-sided coverage well below 1 - delta = 0.95 for "
           "beta_theory would indicate the realisability or noise assumptions are badly violated. The last column shows the price "
           "of each width: the fraction of truly free points the robot may still enter."]
    open(EXTRA / "band_coverage.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
