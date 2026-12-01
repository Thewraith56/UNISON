"""Run one evaluation configuration on the full protocol and write per-episode results.

Configs:  A_oeclbf          OE-CLBF (GAT attention, gamma = 0.5, exploration)   -> main comparison
          D_no_exploration  OE-CLBF without exploration                        -> deadlock table
          X_all_neighbours  OE-CLBF with every neighbour (no attention)        -> sharing table
    python scripts/baseline/run_eval.py A_oeclbf --workers 4
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, time, yaml
import numpy as np
import torch
from multiprocessing import Pool
from unison.oeclbf.attention import make_attention
from unison.benchmark.evaluate import episodes
from unison.oeclbf.sim import run_episode

CONFIGS = {
    "A_oeclbf": dict(attention="gat", exploration=True),
    "D_no_exploration": dict(attention="gat", exploration=False),
    "X_all_neighbours": dict(attention="all", exploration=True),  # gamma=0 expert, for reference only
}
_ATT = None
# Variants: alternative readings of the paper where it is ambiguous (README), each justified by the paper itself.
VARIANTS = {
    # Fig. 2d: gamma=0.5 saves "almost half" of SVM computation -> weights normalised over neighbours;
    # Fig. 1b / App. E.2: starts on one side, goals on the other, obstacles in between.
    "v2_nbr_norm_top_bottom": ["attention.normalize=neighbours_only", "task.layout=top_bottom",
                               "world.obstacle_margin=1.3"],
    # GAT matching the architecture table (single-layer attention, NN(x_i, m_i), softmax over neighbours)
    "v3_paper_gat_random": ["gat.arch=paper_table"],
    "v3_paper_gat_top_bottom": ["gat.arch=paper_table", "task.layout=top_bottom", "world.obstacle_margin=1.3"],
}




def init(name, cfg, gat_path):
    global _ATT
    _ATT = make_attention(name, cfg, gat_path)


def one(args):
    ep, cfg, gamma = args
    t0 = time.time()
    out = run_episode(ep["world"], ep["S"], ep["G"], ep["L"], cfg, _ATT, gamma, seed=ep["seed"])
    return dict(env=ep["env"], task=ep["task"], trial=ep["trial"],
                success=out["success"].tolist(), spl=out["spl"].tolist(), steps=out["steps"].tolist(),
                status=out["status"].tolist(), collision_kind=out["collision_kind"],
                path_len=out["path_len"].tolist(), L_star=ep["L"].tolist(),
                svm_ms=out["svm_ms"], svm_train_size=out["svm_train_size"], used_nbrs=out["used_nbrs"],
                explore_triggers=out["explore_triggers"], wall_s=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=list(CONFIGS))
    ap.add_argument("--base", default=str(CONFIG))
    ap.add_argument("--gat", default=str(GAT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variant", default=None, help="alternative reading of the paper (docs/oeclbf_reproduction.md)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.base))
    if args.variant:
        import os
        for kv in VARIANTS[args.variant]:
            k, v = kv.split("=")
            d = cfg; ks = k.split(".")
            for kk in ks[:-1]: d = d[kk]
            d[ks[-1]] = yaml.safe_load(v)
    spec = CONFIGS[args.config]
    cfg["exploration"]["enabled"] = spec["exploration"]
    gamma = 0.0 if spec["attention"] == "all" else cfg["attention"]["gamma"]
    eps = list(episodes(cfg))
    t0 = time.time()
    with Pool(args.workers, initializer=init, initargs=(spec["attention"], cfg, args.gat)) as pool:
        rows = pool.map(one, [(ep, cfg, gamma) for ep in eps], chunksize=1)
    out = run_path(args.config) if not args.variant else RAW / "variants" / args.variant / (args.config + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(args.config, "episodes", len(rows), "succ %.3f" % np.mean([np.mean(r["success"]) for r in rows]),
          "time %.0fs" % (time.time() - t0))
