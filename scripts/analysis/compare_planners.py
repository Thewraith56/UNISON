"""2 maps x 3 planners on the OE-CLBF protocol (150 episodes, 8 agents, 6 obstacles).

             | their exploration (App. B) | our sub-goal layer           | RTAA*
  SVM + GAT  | A_oeclbf                   | H1_svm_gat_plus_our_subgoal  | H3_svm_gat_plus_rtaa
  our map    | H2_our_map_plus_their_expl | P_unison_old_labels                   | R_our_map_plus_rtaa

Writes results/tables/planners.md and planners.png.
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import json, os
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID = {("SVM + GAT (paper)", "Exploration (paper)"): "A_oeclbf_earlier_machine",
        ("SVM + GAT (paper)", "Sub-goal layer (ours)"): "H1_svm_gat_plus_our_subgoal",
        ("SVM + GAT (paper)", "RTAA*"): "H3_svm_gat_plus_rtaa",
        ("Bayesian map (ours)", "Exploration (paper)"): "H2_our_map_plus_their_exploration",
        ("Bayesian map (ours)", "Sub-goal layer (ours)"): "P_unison_old_labels",
        ("Bayesian map (ours)", "RTAA*"): "R_our_map_plus_rtaa"}
MAPS = ["SVM + GAT (paper)", "Bayesian map (ours)"]
PLANS = ["Exploration (paper)", "Sub-goal layer (ours)", "RTAA*"]
key = lambda r: (r["env"], r["task"], r["trial"])


def load(n):
    p = run_path(n)
    return sorted([json.loads(l) for l in open(p)], key=key) if os.path.exists(p) else None


def m(r, k): return float(np.mean(r[k]))


def stat(rows, k):
    v = [m(r, k) for r in rows]
    em = [np.mean([m(r, k) for r in rows if r["env"] == e]) for e in range(5)]
    return np.mean(v), np.std(em)


D = {c: load(n) for c, n in GRID.items()}
out = ["## 2 maps x 3 planners (150 episodes x 8 agents = 1200 agent-runs per cell)", "",
       "| Map | Planner | Success | SPL | Time steps | Collided | Timed out | Map ms/step |", "|---|---|---|---|---|---|---|---|"]
for mp in MAPS:
    for pl in PLANS:
        rows = D[(mp, pl)]
        if rows is None:
            out.append(f"| {mp} | {pl} | (not run) | | | | | |"); continue
        st = np.concatenate([r["status"] for r in rows])
        s, sp, ts, ms = stat(rows, "success"), stat(rows, "spl"), stat(rows, "steps"), stat(rows, "svm_ms")
        out.append(f"| {mp} | {pl} | {s[0]:.3f} ± {s[1]:.3f} | {sp[0]:.3f} ± {sp[1]:.3f} | {ts[0]:.1f} ± {ts[1]:.1f} | "
                   f"{(st == 2).sum()} | {(st == 0).sum()} | {ms[0]:.1f} |")

# main effects (task level: 3 trials averaged, 50 tasks)
def task_vec(rows, k):
    ts = sorted({(r["env"], r["task"]) for r in rows})
    return np.array([np.mean([m(r, k) for r in rows if (r["env"], r["task"]) == t]) for t in ts])

out += ["", "## Paired tests (50 tasks, trials averaged; Wilcoxon signed-rank)", "",
        "| Comparison | Δ success | p | Δ SPL | p | Δ time steps | p |", "|---|---|---|---|---|---|---|"]
pairs = [("Map effect, paper's exploration: ours - SVM", ("Bayesian map (ours)", "Exploration (paper)"), ("SVM + GAT (paper)", "Exploration (paper)")),
         ("Map effect, our sub-goal: ours - SVM", ("Bayesian map (ours)", "Sub-goal layer (ours)"), ("SVM + GAT (paper)", "Sub-goal layer (ours)")),
         ("Map effect, RTAA*: ours - SVM", ("Bayesian map (ours)", "RTAA*"), ("SVM + GAT (paper)", "RTAA*")),
         ("Planner effect on SVM map: sub-goal - exploration", ("SVM + GAT (paper)", "Sub-goal layer (ours)"), ("SVM + GAT (paper)", "Exploration (paper)")),
         ("Planner effect on SVM map: RTAA* - exploration", ("SVM + GAT (paper)", "RTAA*"), ("SVM + GAT (paper)", "Exploration (paper)")),
         ("Planner effect on our map: sub-goal - exploration", ("Bayesian map (ours)", "Sub-goal layer (ours)"), ("Bayesian map (ours)", "Exploration (paper)")),
         ("Planner effect on our map: RTAA* - sub-goal", ("Bayesian map (ours)", "RTAA*"), ("Bayesian map (ours)", "Sub-goal layer (ours)")),
         ("Full systems: ours+sub-goal - paper", ("Bayesian map (ours)", "Sub-goal layer (ours)"), ("SVM + GAT (paper)", "Exploration (paper)")),
         ("Full systems: ours+RTAA* - paper", ("Bayesian map (ours)", "RTAA*"), ("SVM + GAT (paper)", "Exploration (paper)"))]
for name, a, b in pairs:
    if D[a] is None or D[b] is None: continue
    cells = []
    for k in ["success", "spl", "steps"]:
        x, y = task_vec(D[a], k), task_vec(D[b], k)
        try: p = wilcoxon(x, y).pvalue
        except ValueError: p = 1.0
        cells += [f"{np.mean(x - y):+.3f}" if k != "steps" else f"{np.mean(x - y):+.1f}", f"{p:.2g}"]
    out.append(f"| {name} | " + " | ".join(cells) + " |")

txt = "\n".join(out) + "\n"
open(TABLES / "planners.md", "w").write(txt); print(txt)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (k, t) in zip(axs, [("success", "Success rate"), ("spl", "SPL"), ("steps", "Time steps (lower is better)")]):
    w = 0.38
    for mi, (mp, col) in enumerate(zip(MAPS, ["#9aa5b1", "#2a9d8f"])):
        vals = [stat(D[(mp, pl)], k) if D[(mp, pl)] else (np.nan, 0) for pl in PLANS]
        x = np.arange(3) + (mi - 0.5) * w
        ax.bar(x, [v[0] for v in vals], w, yerr=[v[1] for v in vals], capsize=3, color=col, label=mp)
        for xi, v in zip(x, vals):
            if not np.isnan(v[0]): ax.text(xi, v[0], f"{v[0]:.2f}" if k != "steps" else f"{v[0]:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(PLANS, fontsize=9); ax.set_title(t)
    if k == "success": ax.set_ylim(0.8, 1.02); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(TABLES / "planners.png", dpi=110)
