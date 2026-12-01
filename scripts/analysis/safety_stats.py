"""Exact (Clopper-Pearson) safety statistics and matched collision tests for every 150-episode run.

    python scripts/analysis/safety_stats.py          -> results/tables/safety_stats.md

Units. The 150 test episodes are 50 tasks x 3 trials. When a method is deterministic (noise-free UNISON), its three
trials of a task are identical, so they are one observation, not three: the effective sample is 50 tasks and
50 x 8 = 400 distinct robot-runs. This script detects that automatically (all trials of every task identical) and
uses the distinct counts; otherwise it uses all 1200 robot-runs.

Reported per run: collided robots, the exact two-sided 95% interval for the per-robot-run collision probability,
the number of tasks with at least one collision and the exact interval for the per-task probability.
Matched comparisons (OE-CLBF vs UNISON at the same setting) use a two-sided Fisher exact test on the number of
tasks with at least one collision (out of 50), never on episodes, which would count deterministic repeats.
The intervals hold for the benchmark's distribution of environments and tasks, with no assumption on the map.
"""
import json
import numpy as np
from scipy.stats import beta, fisher_exact
from unison.paths import RAW, TABLES

key = lambda r: (r["env"], r["task"], r["trial"])


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def load_runs():
    runs = {}
    for p in sorted(RAW.rglob("*.jsonl")):
        if p.name.endswith(".partial.jsonl") or "development" in p.parts:
            continue
        rows = sorted(map(json.loads, open(p)), key=key)
        if len(rows) == 150:
            runs[p.stem] = rows
    return runs


def stats(rows):
    tasks = sorted({(r["env"], r["task"]) for r in rows})
    by_task = {t: [r for r in rows if (r["env"], r["task"]) == t] for t in tasks}
    det = all(all(r["status"] == rs[0]["status"] and r["steps"] == rs[0]["steps"] for r in rs) for rs in by_task.values())
    use = [rs[0] for rs in by_task.values()] if det else rows          # distinct robot-runs only
    st = np.array([r["status"] for r in use])                           # 1 success, 2 collision, 0 timeout
    k_rob, n_rob = int((st == 2).sum()), st.size
    k_task = sum(any(2 in r["status"] for r in rs) for rs in by_task.values())
    return dict(det=det, k_rob=k_rob, n_rob=n_rob, i_rob=cp(k_rob, n_rob), k_task=k_task, n_task=len(tasks),
                i_task=cp(k_task, len(tasks)), all_coll=int(sum(r["status"].count(2) for r in rows)))


PAIRS = [("Main comparison", "A_oeclbf", "F_final"), ("Own scans only", "T4_oe_no_sharing", "T4_ours_no_sharing")] + \
        [(f"LiDAR update {u:.2f} s", f"T7_oe_u{u:.2f}", f"T7_ours_u{u:.2f}") for u in (0.15, 0.2, 0.25, 0.3)] + \
        [(f"LiDAR noise {b} m", f"T8_oe_n{b:.3f}", f"T8_ours_n{b:.3f}") for b in (0.005, 0.01, 0.025, 0.05, 0.1)]

if __name__ == "__main__":
    S = {n: stats(r) for n, r in load_runs().items()}
    pct = lambda i: f"[{100 * i[0]:.2f}%, {100 * i[1]:.2f}%]"
    md = ["# Safety statistics", "",
          "Exact two-sided 95% Clopper-Pearson intervals. Deterministic runs (all trials of each task identical) are "
          "counted once per task: 400 distinct robot-runs and 50 tasks instead of 1200 and 150.", "",
          "| Run | Deterministic | Collided (all 1200) | Collided / distinct robot-runs | 95% CI per robot-run | Tasks with a collision | 95% CI per task |",
          "|---|---|---|---|---|---|---|"]
    for n, s in S.items():
        md.append(f"| {n} | {'yes' if s['det'] else 'no'} | {s['all_coll']} | {s['k_rob']} / {s['n_rob']} | {pct(s['i_rob'])} | "
                  f"{s['k_task']} / {s['n_task']} | {pct(s['i_task'])} |")
    md += ["", "## Matched comparisons: tasks with at least one collision (two-sided Fisher exact test)", "",
           "| Setting | OE-CLBF | UNISON | p |", "|---|---|---|---|"]
    for lab, a, b in PAIRS:
        A, B = S[a], S[b]
        p = fisher_exact([[A["k_task"], A["n_task"] - A["k_task"]], [B["k_task"], B["n_task"] - B["k_task"]]])[1]
        md.append(f"| {lab} | {A['k_task']} / {A['n_task']} | {B['k_task']} / {B['n_task']} | {p:.2g} |")
    F = S["F_final"]
    md += ["", f"Headline: UNISON (frozen, noise-free) had {F['k_rob']} collisions in {F['n_rob']} distinct robot-runs, so its "
           f"per-robot-run collision probability is below {100 * F['i_rob'][1]:.2f}% and its per-task probability below "
           f"{100 * F['i_task'][1]:.1f}% (exact 95%, two-sided)."]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "safety_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
