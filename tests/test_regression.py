"""Regression test for the table infrastructure. Must print ALL PASS before any table run.
    python -m tests.test_regression        (from the repository root)
1. OE-CLBF loop with the new sensing code and default settings == the untouched original loop (tests/sim_original.py),
   bit-for-bit, on the first 3 episodes; also checked against the logged results/raw/main/A_oeclbf.jsonl (informational:
   a different scikit-learn version can change the SVM slightly).
2. Same with the explicit defaults update_time = 0.1, noise_beta = 0.
3. Our loop with the frozen parameters == the original loop (tests/reference/unison_original.py) on the first episode, and
   our loop with C_clean_m0.10's parameters == results/raw/development/C_clean_m0.10.jsonl's first episode.
4. Sensing unit checks: refresh gaps, noise bounds and zero mean, hit flags kept, identical noise for both methods.
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import json, yaml
import numpy as np
from unison.benchmark.evaluate import episodes
from unison.benchmark.sensing import refresh_mask, noisy_scans
from unison.oeclbf.attention import make_attention
import unison.oeclbf.sim as S_new, tests.reference.sim_original as S_old
import unison.unison as P_new, tests.reference.unison_original as P_old

cfg = yaml.safe_load(open(str(CONFIG))); eps = list(episodes(cfg))
att = make_attention("gat", cfg, str(GAT))
same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in ("status", "steps", "path_len"))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, flush=True)


logA = [json.loads(l) for l in open(run_path("A_oeclbf"))]
logA = {(r["env"], r["task"], r["trial"]): r for r in logA}
for ep in eps[:3]:
    a = S_new.run_episode(ep["world"], ep["S"], ep["G"], ep["L"], cfg, att, 0.5, seed=ep["seed"])
    b = S_old.run_episode(ep["world"], ep["S"], ep["G"], ep["L"], cfg, att, 0.5, seed=ep["seed"])
    c = S_new.run_episode(ep["world"], ep["S"], ep["G"], ep["L"], cfg, att, 0.5, seed=ep["seed"],
                          sensing=dict(update_time=0.1, noise_beta=0.0))
    k = (ep["env"], ep["task"], ep["trial"])
    check(f"OE-CLBF new == original, episode {k}", same(a, b))
    check(f"OE-CLBF explicit defaults == original, episode {k}", same(c, b))
    lg = logA[k]
    print(f"     (info) matches logged A_oeclbf: {a['status'].tolist() == lg['status'] and a['steps'].tolist() == lg['steps']}")

ep = eps[0]
fp = json.load(open(str(FROZEN)))["params"]
a = P_new.run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], cfg, seed=ep["seed"], params=fp)
b = P_old.run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], cfg, seed=ep["seed"], params=fp)
c = P_new.run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], cfg, seed=ep["seed"],
                               params=dict(fp, update_time=0.1, noise_beta=0.0, share_scans=True))
check("ours (frozen) new == original, episode (0,0,0)", same(a, b))
check("ours (frozen) explicit defaults == original", same(c, b))
d = P_new.run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], cfg, seed=ep["seed"], params=dict(labels="clean", clean_margin=0.10))
import os
lc = json.loads(open(run_path("C_clean_m0.10")).readline()) if run_path("C_clean_m0.10").exists() else None
if lc is None: print("     (skip) C_clean_m0.10.jsonl not found")
else: check("ours (clean m=0.10) == logged C_clean_m0.10 episode (0,0,0)", d["status"].tolist() == lc["status"] and d["steps"].tolist() == lc["steps"])
fr = json.loads(open(run_path("F_final")).readline()) if run_path("F_final").exists() else None
if fr: check("ours (frozen) == logged F_final episode (0,0,0)", a["status"].tolist() == fr["status"] and a["steps"].tolist() == fr["steps"])

g = np.diff(np.nonzero(refresh_mask(100, 0.1, 0.15))[0])
check("update time 0.15 s: gaps alternate 2,1 (mean 1.5)", abs(g.mean() - 1.5) < 0.02 and set(g) == {1, 2})
check("update time 0.3 s: every 3 steps", set(np.diff(np.nonzero(refresh_mask(100, 0.1, 0.3))[0])) == {3})
check("update time 0.1 s: every step", refresh_mask(100, 0.1, 0.1).all())
ang = 2 * np.pi * np.arange(50) / 50
w = ep["world"]; Pp = ep["S"].astype(float)
D = np.stack([w.lidar(p, ang, 1.5) for p in Pp])
Dn, An = noisy_scans(Pp, D, ang, 1.5, 0.05, ep["seed"], 7)
Dn2, An2 = noisy_scans(Pp, D, ang, 1.5, 0.05, ep["seed"], 7)
hit = D < 1.5 - 1e-9
z = Pp[:, None] + D[..., None] * np.stack([np.cos(ang), np.sin(ang)], 1)[None]
zn = Pp[:, None] + Dn[..., None] * np.stack([np.cos(An), np.sin(An)], 2)
nz = (zn - z)[hit]
check("noise per axis within [-beta, beta]", np.all(np.abs(nz) <= 0.05 + 1e-9))
check("no-return beams unchanged; hits stay hits", np.array_equal(Dn[~hit], D[~hit]) and np.all(Dn[hit] < 1.5 - 1e-9))
check("same (seed, step) -> identical noise (both methods)", np.array_equal(Dn, Dn2) and np.array_equal(An, An2))
big = np.concatenate([(lambda r: (Pp[:, None] + r[0][..., None] * np.stack([np.cos(r[1]), np.sin(r[1])], 2) - z)[hit])(
    noisy_scans(Pp, D, ang, 1.5, 0.05, s, 0)) for s in range(200)])
check(f"noise mean ~ 0 (got {big.mean(0).round(4)})", np.all(np.abs(big.mean(0)) < 0.002))
check("beta = 0 returns inputs untouched", noisy_scans(Pp, D, ang, 1.5, 0.0, 1, 1)[1] is ang)
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED - do not run the tables")
