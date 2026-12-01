"""Clean-labelling margin study: compare results/raw/development/C_clean_m<M>.jsonl with P_unison_old_labels (current labels) and the OE-CLBF baseline from the same machine.
    python scripts/compare_clean_margin.py 0.10
Prints the test table and task-level paired Wilcoxon tests (style of scripts/compare_planners.py)."""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

key = lambda r: (r["env"], r["task"], r["trial"])
M = sys.argv[1] if len(sys.argv) > 1 else "0.10"
RUNS = [(f"Clean labels, m = {M}", f"C_clean_m{M}"), ("Current labels (P_unison_old_labels)", "P_unison_old_labels"), ("OE-CLBF (A_oeclbf, same machine as the earlier runs)", "A_oeclbf_earlier_machine")]


def load(n): return sorted([json.loads(l) for l in open(run_path(n))], key=key)
def m(r, k): return float(np.mean(r[k]))


def stat(rows, k):
    v = [m(r, k) for r in rows]
    em = [np.mean([m(r, k) for r in rows if r["env"] == e]) for e in range(5)]
    return np.mean(v), np.std(em)


def task_vec(rows, k):
    ts = sorted({(r["env"], r["task"]) for r in rows})
    return np.array([np.mean([m(r, k) for r in rows if (r["env"], r["task"]) == t]) for t in ts])


D = {n: load(f) for n, f in RUNS}
out = ["| Method | Episodes | Success | SPL | Time steps | Collided / 1200 | Timed out / 1200 |", "|---|---|---|---|---|---|---|"]
for n, _ in RUNS:
    rows = D[n]; st = np.concatenate([r["status"] for r in rows])
    s, sp, ts = stat(rows, "success"), stat(rows, "spl"), stat(rows, "steps")
    out.append(f"| {n} | {len(rows)} | {s[0]:.3f} ± {s[1]:.3f} | {sp[0]:.3f} ± {sp[1]:.3f} | {ts[0]:.1f} ± {ts[1]:.1f} | "
               f"{(st == 2).sum()} | {(st == 0).sum()} |")
out += ["", "| Comparison | Δ success | p | Δ SPL | p | Δ time steps | p |", "|---|---|---|---|---|---|---|"]
c = RUNS[0][0]
for name, b in [("clean − current", RUNS[1][0]), ("clean − paper", RUNS[2][0])]:
    cells = []
    for k in ["success", "spl", "steps"]:
        x, y = task_vec(D[c], k), task_vec(D[b], k)
        try: p = wilcoxon(x, y).pvalue
        except ValueError: p = 1.0
        cells += [f"{np.mean(x - y):+.3f}" if k != "steps" else f"{np.mean(x - y):+.1f}", f"{p:.2g}"]
    out.append(f"| {name} | " + " | ".join(cells) + " |")
print("\n".join(out))
