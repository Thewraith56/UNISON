"""Development sweep that fixes the last three open values (noise variance, memory time tau, sub-goal margin).
Development episodes only (seeds 90000+e / 91000+e); never the test episodes.

All settings use the clean labelling with m = 0.10 (selected by the clean-margin study).
  REF                    : noise_var 0.3, forget 0.9 (tau ~ 0.95 s), sub_margin 0.05   (= results/raw/development/C_clean_m0.10)
  fit,tau1,d0.05         : fitted noise_var (results/raw/development/noise_var_fit.json), tau 1 s, sub_margin 0.05
  fit,tau3,d0.05         : fitted, tau 3 s (= sensor range / max speed = 1.5 / 0.5), sub_margin 0.05
  fit,tau1,d0 / tau3,d0  : same with sub_margin 0

Selection rules (fixed in advance; "worse" = more collided agents, then more timed-out agents, then lower SPL):
  noise variance:  adopt the fitted noise_var if fit,tau1,d0.05 has no more collisions than REF; otherwise keep 0.3 and
      re-run the tau / margin settings with 0.3.
  memory time:     pick tau in {1, 3} with sub_margin 0.05: fewest collisions, then fewest timeouts, then higher SPL; tie -> 3.
  sub-goal margin: with that tau, use sub_margin 0 unless it has more collisions, or more timeouts, or SPL lower by > 0.01.

    python scripts/dev_value_sweep.py --workers 4
Writes results/raw/development/dev_value_sweep.{json,md} and configs/frozen_params.json (the frozen method).
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, yaml
import numpy as np
from multiprocessing import Pool
from unison.benchmark.env import generate_world, sample_task
from unison.unison import run_episode_unison

BASE = dict(labels="clean", clean_margin=0.10)


def one(args):
    name, prm, e = args
    cfg = yaml.safe_load(open(str(CONFIG)))
    w = generate_world(np.random.default_rng(90000 + e), cfg["world"])
    S, G, L = sample_task(np.random.default_rng(91000 + e), w, cfg["n_agents"], cfg["task"], cfg["agent"]["radius"])
    o = run_episode_unison(w, S, G, L, cfg, seed=0, params=prm)
    return name, e, o["status"].tolist(), float(o["spl"].mean()), float(o["steps"].mean())


def run(settings, n_dev, workers):
    jobs = [(n, p, e) for n, p in settings.items() for e in range(n_dev)]
    with Pool(workers) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for n in settings:
        R = [r for r in res if r[0] == n]; st = np.concatenate([r[2] for r in R])
        out[n] = dict(params=settings[n], success=float(np.mean(st == 1)), collisions=int((st == 2).sum()),
                      timeouts=int((st == 0).sum()), spl=float(np.mean([r[3] for r in R])),
                      steps=float(np.mean([r[4] for r in R])))
        print(f"  {n}: {out[n]['success']:.3f} coll {out[n]['collisions']} to {out[n]['timeouts']} spl {out[n]['spl']:.3f}", flush=True)
    return out


def worse_key(v): return (v["collisions"], v["timeouts"], -v["spl"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--n_dev", type=int, default=20)
    a = ap.parse_args()
    nv = json.load(open(DEV / "noise_var_fit.json"))["noise_var"]
    S = {"REF (0.3, forget 0.9, d0.05)": dict(BASE)}
    for tau in (1.0, 3.0):
        for d in (0.05, 0.0):
            S[f"fit {nv:.3g}, tau{tau:g}, d{d:g}"] = dict(BASE, noise_var=nv, tau=tau, sub_margin=d)
    out = run(S, a.n_dev, a.workers)
    log = []
    ref = out["REF (0.3, forget 0.9, d0.05)"]
    use_fit = out[f"fit {nv:.3g}, tau1, d0.05"]["collisions"] <= ref["collisions"]
    log.append(f"noise variance: fitted noise_var {nv:.4g} {'ADOPTED' if use_fit else 'REJECTED (more collisions than REF), keep 0.3'}")
    nv_use = nv if use_fit else 0.3
    if not use_fit:
        S2 = {f"0.3, tau{tau:g}, d{d:g}": dict(BASE, noise_var=0.3, tau=tau, sub_margin=d) for tau in (1.0, 3.0) for d in (0.05, 0.0)}
        out.update(run(S2, a.n_dev, a.workers))
    lab = (lambda tau, d: f"fit {nv:.3g}, tau{tau:g}, d{d:g}") if use_fit else (lambda tau, d: f"0.3, tau{tau:g}, d{d:g}")
    t1, t3 = out[lab(1.0, 0.05)], out[lab(3.0, 0.05)]
    tau = 3.0 if worse_key(t3) <= worse_key(t1) else 1.0
    log.append(f"memory time: tau = {tau:g} s  (tau1 {worse_key(t1)}, tau3 {worse_key(t3)}; key = collisions, timeouts, -SPL)")
    d5, d0 = out[lab(tau, 0.05)], out[lab(tau, 0.0)]
    bad0 = d0["collisions"] > d5["collisions"] or d0["timeouts"] > d5["timeouts"] or d0["spl"] < d5["spl"] - 0.01
    sub_margin = 0.05 if bad0 else 0.0
    log.append(f"sub-goal margin: sub_margin = {sub_margin:g}  (0.05: {worse_key(d5)}, 0: {worse_key(d0)})")
    frozen = dict(BASE, noise_var=nv_use, tau=tau, sub_margin=sub_margin)
    json.dump(out, open(DEV / "dev_value_sweep.json", "w"), indent=1)
    json.dump(dict(params=frozen, decisions=log, n_dev=a.n_dev), open(FROZEN, "w"), indent=1)
    md = ["## Development sweep: noise variance, memory time, sub-goal margin", f"({a.n_dev} development episodes x 8 agents per setting)", "",
          "| Setting | Success | Collided | Timed out | SPL | Steps |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {v['success']:.3f} | {v['collisions']} | {v['timeouts']} | {v['spl']:.3f} | {v['steps']:.1f} |" for n, v in out.items()]
    md += ["", "Decisions (rules fixed in advance):", ""] + [f"- {l}" for l in log] + ["", f"Frozen parameters: `{json.dumps(frozen)}`"]
    open(DEV / "dev_value_sweep.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
