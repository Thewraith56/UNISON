"""Compare finished test runs on the OE-CLBF protocol. The first name is compared with every other name.
    python scripts/compare_runs.py F_final C_clean_m0.10 A_oeclbf --out results/raw/development/final_vs_previous.md
Table: success, SPL, time steps (mean +- std of the 5 per-environment means), collided / timed-out agents.
Tests: task-level paired Wilcoxon signed-rank (each task's 3 trials averaged first; 50 tasks)."""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os
import numpy as np
from scipy.stats import wilcoxon

key = lambda r: (r["env"], r["task"], r["trial"])
load = lambda n: sorted([json.loads(l) for l in open(run_path(n))], key=key)
m = lambda r, k: float(np.mean(r[k]))


def stat(rows, k):
    em = [np.mean([m(r, k) for r in rows if r["env"] == e]) for e in sorted({r["env"] for r in rows})]
    return np.mean([m(r, k) for r in rows]), np.std(em)


def task_vec(rows, k):
    ts = sorted({(r["env"], r["task"]) for r in rows})
    return np.array([np.mean([m(r, k) for r in rows if (r["env"], r["task"]) == t]) for t in ts])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    D = {n: load(n) for n in a.names}
    o = ["| Run | Episodes | Success | SPL | Time steps | Collided | Timed out |", "|---|---|---|---|---|---|---|"]
    for n, rows in D.items():
        st = np.concatenate([r["status"] for r in rows]); s, sp, ts = stat(rows, "success"), stat(rows, "spl"), stat(rows, "steps")
        o.append(f"| {n} | {len(rows)} | {s[0]:.3f} ± {s[1]:.3f} | {sp[0]:.3f} ± {sp[1]:.3f} | {ts[0]:.1f} ± {ts[1]:.1f} | "
                 f"{(st == 2).sum()} / {st.size} | {(st == 0).sum()} / {st.size} |")
    o += ["", "| Comparison | d success | p | d SPL | p | d time steps | p |", "|---|---|---|---|---|---|---|"]
    first = a.names[0]
    for n in a.names[1:]:
        cells = []
        for k in ("success", "spl", "steps"):
            x, y = task_vec(D[first], k), task_vec(D[n], k)
            try: p = wilcoxon(x, y).pvalue
            except ValueError: p = 1.0
            cells += [f"{np.mean(x - y):+.3f}" if k != "steps" else f"{np.mean(x - y):+.1f}", f"{p:.2g}"]
        o.append(f"| {first} - {n} | " + " | ".join(cells) + " |")
    txt = "\n".join(o) + "\n"; print(txt)
    if a.out: open(a.out, "w", encoding="utf-8").write(txt)
