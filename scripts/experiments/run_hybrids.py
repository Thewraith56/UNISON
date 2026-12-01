"""Run the attribution study (H1, H2) on the OE-CLBF evaluation protocol. Resumable: every finished episode is
appended to <name>.partial.jsonl and skipped on restart; the final <name>.jsonl (results/raw/) is written at the end.
    python scripts/run_hybrids.py H1_svm_gat_plus_our_subgoal H2_our_map_plus_their_exploration --workers 2
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os, time, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.evaluate import episodes
from unison.planners.hybrids import run_H1, run_H2

CFG = None; ATT = None


def init(base):
    global CFG, ATT
    CFG = yaml.safe_load(open(base))
    from unison.oeclbf.attention import make_attention
    ATT = make_attention("gat", CFG, str(GAT))


def one(args):
    name, ep = args
    t0 = time.time()
    if name.startswith("H1"):
        out = run_H1(ep["world"], ep["S"], ep["G"], ep["L"], CFG, ATT, CFG["attention"]["gamma"], seed=ep["seed"])
    elif name.startswith("H3"):      # SVM + GAT map + RTAA*
        out = run_H1(ep["world"], ep["S"], ep["G"], ep["L"], CFG, ATT, CFG["attention"]["gamma"], seed=ep["seed"],
                     params=dict(planner="rtaa"))
    elif name.startswith("C"):       # our map + our sub-goal, CLEAN labelling
        from unison.unison import run_episode_unison
        prm = dict(labels="clean")
        import re
        mm = re.search(r"_m([0-9.]+)$", name)                                 # e.g. C_clean_m0.10
        if mm: prm["clean_margin"] = float(mm.group(1))
        o = run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], CFG, seed=ep["seed"], params=prm)
        out = dict(o, used_nbrs=0.0, explore_triggers=0)
    elif name.startswith("F"):       # FROZEN final method: parameters from configs/frozen_params.json
        from unison.unison import run_episode_unison
        prm = json.load(open(str(FROZEN)))["params"]
        o = run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], CFG, seed=ep["seed"], params=prm)
        out = dict(o, used_nbrs=0.0, explore_triggers=0)
    elif name.startswith("R"):       # our map + RTAA*
        from unison.unison import run_episode_unison
        o = run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], CFG, seed=ep["seed"], params=dict(planner="rtaa"))
        out = dict(o, used_nbrs=0.0, explore_triggers=0)
    else:
        out = run_H2(ep["world"], ep["S"], ep["G"], ep["L"], CFG, seed=ep["seed"])
    return dict(env=ep["env"], task=ep["task"], trial=ep["trial"], success=out["success"].tolist(),
                spl=out["spl"].tolist(), steps=out["steps"].tolist(), status=out["status"].tolist(),
                collision_kind=out["collision_kind"], path_len=out["path_len"].tolist(), L_star=ep["L"].tolist(),
                svm_ms=out["map_ms"], svm_train_size=0.0, used_nbrs=out["used_nbrs"],
                explore_triggers=out["explore_triggers"], wall_s=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--base", default=str(CONFIG))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.base)); eps = list(episodes(cfg))
    for name in a.names:
        part = run_path(name, partial=True)
        done = set()
        if os.path.exists(part):
            for l in open(part):
                try: r = json.loads(l); done.add((r["env"], r["task"], r["trial"]))
                except Exception: pass
        todo = [ep for ep in eps if (ep["env"], ep["task"], ep["trial"]) not in done]
        print(f"{name}: {len(done)} done, {len(todo)} to run", flush=True)
        t0 = time.time()
        with Pool(a.workers, initializer=init, initargs=(a.base,)) as pool, open(part, "a") as f:
            for k, r in enumerate(pool.imap_unordered(one, [(name, ep) for ep in todo], chunksize=1)):
                f.write(json.dumps(r) + "\n"); f.flush()
                if (k + 1) % 10 == 0: print(f"  {name}: {len(done) + k + 1}/150  ({time.time() - t0:.0f}s)", flush=True)
        rows = [json.loads(l) for l in open(part)]
        rows = sorted({(r["env"], r["task"], r["trial"]): r for r in rows}.values(), key=lambda r: (r["env"], r["task"], r["trial"]))
        with open(run_path(name), "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print(f"{name} DONE episodes {len(rows)} succ {np.mean([np.mean(r['success']) for r in rows]):.3f}", flush=True)
