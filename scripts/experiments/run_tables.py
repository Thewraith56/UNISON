"""Experiment registry + resumable runner for the appendix experiments (OE-CLBF protocol: 150 episodes x 8 robots).

Every run is one entry of REGISTRY: method "oeclbf" (the paper's method, exactly as A_oeclbf, plus one change) or
"ours" (the FROZEN method from configs/frozen_params.json, plus one change). Each row changes ONE thing.

    python scripts/experiments/run_tables.py --list
    python scripts/experiments/run_tables.py --table T8 --workers 4
    python scripts/experiments/run_tables.py --all --workers 4          # everything, in PRIORITY order
    python scripts/experiments/run_tables.py T7_oe_u0.20 T7_ours_u0.20  # single runs
Resumable: finished episodes go to results/raw/<table>/<name>.partial.jsonl; re-run the same command after an interruption.
Run names: T4 = own scans only, T5 = sensitivity, T6 = without the sub-goal layer, T7 = LiDAR update time, T8 = noise.
The reference runs A_oeclbf and F_final (main comparison) are reused, not rerun.
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os, time, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.evaluate import episodes

REGISTRY = {}            # name -> (table, method, settings)


def oe(table, name, gamma=0.5, exploration=True, sensing=None):
    REGISTRY[name] = (table, "oeclbf", dict(gamma=gamma, exploration=exploration, sensing=sensing))


def ours(table, name, **change):
    REGISTRY[name] = (table, "ours", change)


# ---- T4 (which neighbours' scans): own scans only, for both methods
oe("T4", "T4_oe_no_sharing", gamma=2.0)                  # attention weights are <= 1, so no neighbour passes
ours("T4", "T4_ours_no_sharing", share_scans=False)
# ---- T8 = OE-CLBF paper Table 8 (sensor noise, symmetric Uniform[-beta, beta] per axis)  -- highest priority
for b in (0.005, 0.01, 0.025, 0.05, 0.1):
    oe("T8", f"T8_oe_n{b:.3f}", sensing=dict(noise_beta=b))
    ours("T8", f"T8_ours_n{b:.3f}", noise_beta=b)
# ---- T7 = OE-CLBF paper Table 7 (LiDAR update time)
for u in (0.15, 0.2, 0.25, 0.3):
    oe("T7", f"T7_oe_u{u:.2f}", sensing=dict(update_time=u))
    ours("T7", f"T7_ours_u{u:.2f}", update_time=u)
# ---- T6 = OE-CLBF paper Table 6 (planner / exploration): D_no_exploration exists for OE-CLBF
ours("T6", "T6_ours_no_planner", planner="none")
# ---- T5 = OE-CLBF paper Table 5 (hyperparameters): OE-CLBF gamma (0.5 = A_oeclbf); ours beta (2 = F_final) and tau (frozen /3, x3)
for g in (0.3, 0.4, 0.6, 0.7):
    oe("T5", f"T5_oe_g{g:.1f}", gamma=g)
for b in (1.0, 3.0, 0.0):
    ours("T5", f"T5_ours_beta{b:g}", beta=b)
ours("T5", "T5_ours_tau_div3", tau_scale=1 / 3)
ours("T5", "T5_ours_tau_x3", tau_scale=3.0)
PRIORITY = ["T8", "T7", "T4", "T6", "T5"]

CFG = ATT = FROZEN = None


def frozen():
    return json.load(open(str(FROZEN)))["params"]


def init(base):
    global CFG, ATT, FROZEN
    CFG = yaml.safe_load(open(base))
    from unison.oeclbf.attention import make_attention
    ATT = make_attention("gat", CFG, str(GAT))
    FROZEN = frozen()


def one(args):
    name, ep = args
    t0 = time.time()
    _, method, st = REGISTRY[name]
    if method == "oeclbf":
        from unison.oeclbf.sim import run_episode
        cfg = json.loads(json.dumps(CFG)); cfg["exploration"]["enabled"] = st["exploration"]
        out = run_episode(ep["world"], ep["S"], ep["G"], ep["L"], cfg, ATT, st["gamma"], seed=ep["seed"],
                          sensing=st["sensing"])
        extra = dict(svm_ms=out["svm_ms"], svm_train_size=out["svm_train_size"], used_nbrs=out["used_nbrs"],
                     explore_triggers=out["explore_triggers"])
    else:
        from unison.unison import run_episode_unison
        prm = dict(FROZEN, **{k: v for k, v in st.items() if k != "tau_scale"})
        if "tau_scale" in st:
            prm["tau"] = FROZEN["tau"] * st["tau_scale"]
        out = run_episode_unison(ep["world"], ep["S"], ep["G"], ep["L"], CFG, seed=ep["seed"], params=prm)
        extra = dict(svm_ms=out["map_ms"], svm_train_size=0.0, used_nbrs=0.0, explore_triggers=0,
                     qp_infeasible=out["qp_infeasible"])
    return dict(env=ep["env"], task=ep["task"], trial=ep["trial"], success=out["success"].tolist(),
                spl=out["spl"].tolist(), steps=out["steps"].tolist(), status=out["status"].tolist(),
                collision_kind=out["collision_kind"], path_len=out["path_len"].tolist(), L_star=ep["L"].tolist(),
                wall_s=time.time() - t0, **extra)


def run(name, eps, workers, base):
    part, final = run_path(name, partial=True), run_path(name)
    if os.path.exists(final) and sum(1 for _ in open(final)) == len(eps):
        print(f"{name}: complete, skipped", flush=True); return
    done = set()
    if os.path.exists(part):
        for l in open(part):
            try: r = json.loads(l); done.add((r["env"], r["task"], r["trial"]))
            except Exception: pass
    todo = [ep for ep in eps if (ep["env"], ep["task"], ep["trial"]) not in done]
    print(f"{name}: {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(workers, initializer=init, initargs=(base,)) as pool, open(part, "a") as f:
        for k, r in enumerate(pool.imap_unordered(one, [(name, ep) for ep in todo], chunksize=1)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 25 == 0: print(f"  {name}: {len(done) + k + 1}/{len(eps)}  ({time.time() - t0:.0f}s)", flush=True)
    rows = [json.loads(l) for l in open(part)]
    rows = sorted({(r["env"], r["task"], r["trial"]): r for r in rows}.values(), key=lambda r: (r["env"], r["task"], r["trial"]))
    with open(final, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    st = np.concatenate([r["status"] for r in rows])
    print(f"{name} DONE {len(rows)} eps  success {np.mean(st == 1):.3f}  collided {(st == 2).sum()}  "
          f"timed out {(st == 0).sum()}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*")
    ap.add_argument("--table", default=None); ap.add_argument("--all", action="store_true"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--base", default=str(CONFIG))
    a = ap.parse_args()
    if a.list:
        for n, (t, m, s) in REGISTRY.items(): print(f"{t}  {n:24s} {m:7s} {s}")
        raise SystemExit
    if not FROZEN.exists():
        raise SystemExit("configs/frozen_params.json missing: run scripts/experiments/dev_value_sweep.py first")
    names = a.names or [n for t in PRIORITY for n, v in REGISTRY.items() if v[0] == t and (a.all or t == a.table)]
    unknown = [n for n in names if n not in REGISTRY]
    if unknown: raise SystemExit(f"unknown runs: {unknown}")
    cfg = yaml.safe_load(open(a.base)); eps = list(episodes(cfg))
    for n in names:
        run(n, eps, a.workers, a.base)
