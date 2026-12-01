"""Generate imitation-learning data (paper App. E.2): the expert is OE-CLBF using all neighbours
(gamma = 0). Seeds 50000+ are reserved for expert data (disjoint from dev 90000+ and eval)."""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, copy, time, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.env import generate_world, sample_task
from unison.oeclbf.sim import run_episode
from unison.oeclbf.attention import AllNeighbours


def one(args):
    k, cfg = args
    seed = 50000 + k
    rng = np.random.default_rng(seed)
    wcfg = dict(cfg["world"], obstacle_margin=cfg["expert"]["obstacle_margin"])
    tcfg = dict(cfg["task"], layout=cfg["expert"]["layout"])
    w = generate_world(rng, wcfg)
    S, G, L = sample_task(rng, w, cfg["n_agents"], tcfg, cfg["agent"]["radius"])
    out = run_episode(w, S, G, L, cfg, AllNeighbours(), 0.0, seed=seed, record=True,
                      max_steps=cfg["expert"]["n_steps"])
    return out["record"], out["success"].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", default=str(EXPERT))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(one, [(k, cfg) for k in range(cfg["expert"]["n_trajectories"])])
    rec = {key: np.concatenate([r[0][key] for r in res]) for key in res[0][0]}
    np.savez_compressed(args.out, **rec)
    print("samples", len(rec["X"]), "expert success %.3f" % np.mean([r[1] for r in res]),
          "time %.0fs" % (time.time() - t0))
