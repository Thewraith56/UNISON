"""Development sweep for the clean-labelling safety margin (development seeds 90000+, never the test episodes).
    python scripts/dev_margin_sweep.py --workers 4
Writes results/raw/development/dev_margin_sweep.json and prints the table + the selected margin (rule fixed in advance:
smallest margin with zero collisions; else fewest collisions; ties -> higher SPL)."""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.env import generate_world, sample_task
from unison.unison import run_episode_unison

SETTINGS = [("current labels", {})] + [(f"clean m={m:.2f}", dict(labels="clean", clean_margin=m)) for m in (0.05, 0.10, 0.15)]

def one(args):
    name, prm, e = args
    cfg = yaml.safe_load(open(str(CONFIG)))
    w = generate_world(np.random.default_rng(90000 + e), cfg["world"])
    S, G, L = sample_task(np.random.default_rng(91000 + e), w, cfg["n_agents"], cfg["task"], cfg["agent"]["radius"])
    o = run_episode_unison(w, S, G, L, cfg, seed=0, params=prm)
    return name, e, o["status"].tolist(), float(o["spl"].mean()), float(o["steps"].mean())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--n_dev", type=int, default=10)
    a = ap.parse_args()
    jobs = [(n, p, e) for n, p in SETTINGS for e in range(a.n_dev)]
    with Pool(a.workers) as pool: res = pool.map(one, jobs, chunksize=1)
    out = {}
    for n, _ in SETTINGS:
        R = [r for r in res if r[0] == n]; st = np.concatenate([r[2] for r in R])
        out[n] = dict(success=float(np.mean(st == 1)), collisions=int((st == 2).sum()), timeouts=int((st == 0).sum()),
                      spl=float(np.mean([r[3] for r in R])), steps=float(np.mean([r[4] for r in R])))
    json.dump(out, open(DEV / "dev_margin_sweep.json", "w"), indent=1)
    print("| Setting | Success | Collisions | Timeouts | SPL | Steps |\n|---|---|---|---|---|---|")
    for n, v in out.items(): print(f"| {n} | {v['success']:.3f} | {v['collisions']} | {v['timeouts']} | {v['spl']:.3f} | {v['steps']:.1f} |")
    cands = [(v["collisions"], float(n.split("=")[1]) if v["collisions"] == 0 else 0, -v["spl"], n) for n, v in out.items() if n.startswith("clean")]
    zero = sorted([c for c in cands if c[0] == 0], key=lambda c: (c[1], c[2]))
    pick = zero[0][3] if zero else sorted(cands, key=lambda c: (c[0], c[2]))[0][3]
    print("\nSELECTED:", pick, "-> run:  python scripts/run_hybrids.py C_clean_m%s --workers 4" % pick.split("=")[1])
