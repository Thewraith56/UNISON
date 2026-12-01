"""Run UNISON on the OE-CLBF evaluation protocol (the same 150 episodes and seeds as the baseline).

    python scripts/experiments/run_unison.py               # frozen method   -> results/raw/main/F_final.jsonl
    python scripts/experiments/run_unison.py --old-labels  # earlier labels  -> results/raw/attribution/P_unison_old_labels.jsonl
"""
from unison.paths import CONFIG, FROZEN, run_path
import argparse, json, time, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.evaluate import episodes
from unison.unison import run_episode_unison


def one(args):
    ep, cfg, prm = args
    t0 = time.time()
    out = run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], cfg, seed=ep["seed"], params=prm)
    return dict(env=ep["env"], task=ep["task"], trial=ep["trial"],
                success=out["success"].tolist(), spl=out["spl"].tolist(), steps=out["steps"].tolist(),
                status=out["status"].tolist(), collision_kind=out["collision_kind"],
                path_len=out["path_len"].tolist(), L_star=ep["L"].tolist(),
                svm_ms=out["map_ms"], svm_train_size=0.0, used_nbrs=0.0, explore_triggers=0,
                qp_infeasible=out["qp_infeasible"], wall_s=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--old-labels", action="store_true", help="the earlier labelling rule used in the attribution table")
    ap.add_argument("--base", default=str(CONFIG)); a = ap.parse_args()
    name = "P_unison_old_labels" if a.old_labels else "F_final"
    prm = None if a.old_labels else json.load(open(FROZEN))["params"]
    cfg = yaml.safe_load(open(a.base)); eps = list(episodes(cfg)); t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(one, [(ep, cfg, prm) for ep in eps], chunksize=1)
    with open(run_path(name), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(name, "episodes", len(rows), "succ %.3f" % np.mean([np.mean(r["success"]) for r in rows]), "time %.0fs" % (time.time() - t0))
