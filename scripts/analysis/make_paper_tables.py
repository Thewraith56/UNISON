"""Rebuild every results table of the paper from the per-episode logs in results/raw/.

    python scripts/analysis/make_paper_tables.py          -> results/tables/paper_tables.md

Conventions (as in the paper):
  * a cell is the mean over the 150 test episodes (each episode = mean over its 8 robots) +- the standard deviation
    of the 5 per-environment means; rounding is half-up (0.9625 -> 0.963);
  * "Collided" / "Timed out" count robots out of 1200; "Map ms" is the safety-map time per robot per step;
  * p-values are paired Wilcoxon signed-rank tests over the 50 tasks (the 3 trials of a task averaged first),
    UNISON against OE-CLBF at the same setting;
  * "reported" rows are the numbers printed in Gao et al. (CoRL 2024); the paper gives no collision counts.
Runs marked "earlier machine" come from a machine with a different scikit-learn version (docs/reproducibility.md).
"""
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy.stats import wilcoxon
from unison.paths import RAW, TABLES, FROZEN, run_path

key = lambda r: (r["env"], r["task"], r["trial"])
m = lambda r, k: float(np.mean(r[k]))


def load(name):
    p = run_path(name)
    rows = sorted(map(json.loads, open(p)), key=key) if p.exists() else []
    assert len(rows) == 150, f"{name}: {len(rows)} episodes"
    return rows


def rnd(x, d):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def cell(R, k, d):
    em = [np.mean([m(r, k) for r in R if r["env"] == e]) for e in range(5)]
    return f"{rnd(np.mean([m(r, k) for r in R]), d)} ± {rnd(np.std(em), d)}"


def counts(R):
    st = np.concatenate([r["status"] for r in R])
    return int((st == 2).sum()), int((st == 0).sum())


def ms(R):
    return rnd(np.mean([r["svm_ms"] for r in R]), 1)


def tv(R, k):
    ts = sorted({(r["env"], r["task"]) for r in R})
    return np.array([np.mean([m(r, k) for r in R if (r["env"], r["task"]) == t]) for t in ts])


def pval(a, b, k):
    try:
        return f"{wilcoxon(tv(a, k), tv(b, k)).pvalue:.2g}"
    except ValueError:
        return "1"


HEAD = "| {} | Success | SPL | Time steps | Collided | Timed out | Map ms |\n|---|---|---|---|---|---|---|"


def row(label, R, extra=""):
    c, t = counts(R)
    return f"| {label} | {cell(R, 'success', 3)} | {cell(R, 'spl', 3)} | {cell(R, 'steps', 1)} | {c} | {t} | {ms(R)}{extra} |"


REPORTED = "| OE-CLBF (reported) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | 4.0 |"
out = ["# Paper tables, rebuilt from results/raw/", "",
       f"Frozen UNISON parameters (`configs/frozen_params.json`): `{json.dumps(json.load(open(FROZEN))['params'])}`", ""]

# ---------------------------------------------------------------- Table 1
A, F = load("A_oeclbf"), load("F_final")
out += ["## Table 1: main comparison (150 test episodes, 1200 robot-runs)", "", HEAD.format("Method"), REPORTED,
        row("OE-CLBF (reproduction)", A), row("**UNISON**", F), "",
        f"UNISON vs reproduction, Wilcoxon over 50 tasks: success p = {pval(F, A, 'success')}, "
        f"SPL p = {pval(F, A, 'spl')}, time steps p = {pval(F, A, 'steps')}. "
        "Collision statistics: `results/tables/safety_stats.md`.", ""]

# ---------------------------------------------------------------- Table 2
A0 = load("A_oeclbf_earlier_machine")
L, H1, H3, H2, P, Rr = (load(n) for n in ["L_oeclbf_with_our_labels", "H1_svm_gat_plus_our_subgoal", "H3_svm_gat_plus_rtaa",
                                          "H2_our_map_plus_their_exploration", "P_unison_old_labels", "R_our_map_plus_rtaa"])
out += ["## Table 2: attribution (earlier labelling rule for UNISON's map; OE-CLBF rows from the earlier machine)", "",
        HEAD.format("Map / labels / deadlock escape"),
        row("SVM + GAT / OE-CLBF labels / exploration", A0), row("SVM + GAT / *our labels* / exploration", L),
        row("SVM + GAT / sub-goal layer", H1), row("SVM + GAT / RTAA*", H3),
        row("Ours / exploration", H2), row("Ours / **sub-goal layer**", P), row("Ours / RTAA*", Rr), "",
        f"Labels only (our labels vs OE-CLBF labels, same pipeline): SPL p = {pval(L, A0, 'spl')}, steps p = {pval(L, A0, 'steps')}. "
        f"Labels fixed (ours / sub-goal vs SVM / our labels): success p = {pval(P, L, 'success')}. "
        f"Sub-goal vs exploration on the SVM map: SPL p = {pval(H1, A0, 'spl')}; on our map: success p = {pval(P, H2, 'success')}. "
        f"Our map vs SVM map: SPL p = {pval(H2, A0, 'spl')} (exploration), {pval(P, H1, 'spl')} (sub-goal), {pval(Rr, H3, 'spl')} (RTAA*).", ""]

# ---------------------------------------------------------------- Table 3
D, T6 = load("D_no_exploration"), load("T6_ours_no_planner")
qp = lambda R: rnd(np.mean([r.get("qp_infeasible", 0) for r in R]), 1)
out += ["## Table 3: with and without each method's deadlock escape", "",
        "| Method | Success | SPL | Time steps | Collided | Timed out | QP infeasible / episode |", "|---|---|---|---|---|---|---|",
        "| OE-CLBF, exploration (reported) | 0.99 ± 0.02 | 0.83 ± 0.07 | 207.5 ± 36.8 | – | – | – |",
        f"| OE-CLBF, exploration (reproduction) | {cell(A, 'success', 3)} | {cell(A, 'spl', 3)} | {cell(A, 'steps', 1)} | {counts(A)[0]} | {counts(A)[1]} | – |",
        "| OE-CLBF, none (reported) | 0.68 ± 0.24 | 0.62 ± 0.22 | 426.3 ± 208.4 | – | – | – |",
        f"| OE-CLBF, none (reproduction, earlier machine) | {cell(D, 'success', 3)} | {cell(D, 'spl', 3)} | {cell(D, 'steps', 1)} | {counts(D)[0]} | {counts(D)[1]} | – |",
        f"| UNISON, sub-goal layer | {cell(F, 'success', 3)} | {cell(F, 'spl', 3)} | {cell(F, 'steps', 1)} | {counts(F)[0]} | {counts(F)[1]} | 0 |",
        f"| UNISON, none | {cell(T6, 'success', 3)} | {cell(T6, 'spl', 3)} | {cell(T6, 'steps', 1)} | {counts(T6)[0]} | {counts(T6)[1]} | {qp(T6)} |",
        "", f"UNISON without the sub-goal layer: collisions in {sum(r['status'].count(2) > 0 for r in T6)} of 150 episodes, "
        f"kinds {sorted(set(k for r in T6 for k in r['collision_kind'] if k))}.", ""]

# ---------------------------------------------------------------- appendix: map accuracy
acc = json.load(open(RAW / "map_accuracy" / "T3_map_accuracy.json"))
out += ["## Appendix: offline accuracy of the safety function (5 environments x 5 repetitions)", "",
        "| Readings | Method | Paper-style | Accuracy | False-safe | Over-cautious |", "|---|---|---|---|---|---|"]
for N in (250, 1000, 5000):
    for k, lab in (("svm", "SVM (OE-CLBF)"), ("ours", "UNISON"), ("ours_mean", "UNISON, mean only")):
        v = lambda f: rnd(np.mean([r[k][f] for r in acc["rows"] if r["N"] == N]), 3)
        out.append(f"| {N} | {lab} | {v('paper_acc')} | {v('acc')} | {v('false_safe')} | {v('over_cautious')} |")
w = acc["window_check"]
out += ["", f"Local-window check ({w['points']} points): largest |Δh| at the robot {rnd(w['at_robot_max'], 3)}, "
        f"largest anywhere {rnd(w['max_abs_err'], 3)}, sign changes {w['sign_flips']} ({100 * w['sign_flips'] / w['points']:.2f}%).", ""]

# ---------------------------------------------------------------- appendix: sharing
out += ["## Appendix: which neighbours' scans are used", "", HEAD.format("Method"), REPORTED,
        row("OE-CLBF, GAT (reproduction)", A), row("OE-CLBF, all neighbours (earlier machine)", load("X_all_neighbours")),
        row("OE-CLBF, own scans only", load("T4_oe_no_sharing")), row("UNISON, all neighbours", F),
        row("UNISON, own scans only", load("T4_ours_no_sharing")), "",
        "Positions are always shared (robot-robot CBFs); only the sharing of LiDAR scans changes.", ""]

# ---------------------------------------------------------------- appendix: sensitivity
fp = json.load(open(FROZEN))["params"]
out += ["## Appendix: sensitivity to each method's main hyperparameter", "",
        "Reported OE-CLBF success for gamma = 0.3 ... 0.7: 0.99, 0.99, 0.99, 0.97, 0.94. Frozen values in bold.", "",
        HEAD.format("Setting")]
out += [row(f"OE-CLBF, gamma = {g}" if n != "A_oeclbf" else f"OE-CLBF, **gamma = {g}**", load(n)) for g, n in
        [(0.3, "T5_oe_g0.3"), (0.4, "T5_oe_g0.4"), (0.5, "A_oeclbf"), (0.6, "T5_oe_g0.6"), (0.7, "T5_oe_g0.7")]]
out += [row(f"UNISON, beta = {b}" if n != "F_final" else f"UNISON, **beta = {b}**", load(n)) for b, n in
        [(0, "T5_ours_beta0"), (1, "T5_ours_beta1"), (2, "F_final"), (3, "T5_ours_beta3")]]
out += [row(f"UNISON, tau = {t}" if n != "F_final" else f"UNISON, **tau = {t}**", load(n)) for t, n in
        [("1/3 s", "T5_ours_tau_div3"), ("1 s", "F_final"), ("3 s", "T5_ours_tau_x3")]]
out.append("")


# ---------------------------------------------------------------- appendix: update time and noise
def paired(title, levels, rep, note):
    o = [f"## {title}", "", note, "",
         "| Setting | Reported succ. / SPL | OE-CLBF success | OE-CLBF SPL | OE coll. / t-out | UNISON success | UNISON SPL | UNISON coll. / t-out | p (success, SPL) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for (lab, a, b), r in zip(levels, rep):
        Ra, Rb = load(a), load(b); ca, ta = counts(Ra); cb, tb = counts(Rb)
        sm = lambda R, k: rnd(np.mean([m(x, k) for x in R]), 3)
        o.append(f"| {lab} | {r} | {sm(Ra, 'success')} | {sm(Ra, 'spl')} | {ca} / {ta} | {sm(Rb, 'success')} | {sm(Rb, 'spl')} | "
                 f"{cb} / {tb} | {pval(Rb, Ra, 'success')}, {pval(Rb, Ra, 'spl')} |")
    return o + [""]


out += paired("Appendix: LiDAR update time T_u (control every 0.1 s)",
              [("0.10 s", "A_oeclbf", "F_final")] + [(f"{u:.2f} s", f"T7_oe_u{u:.2f}", f"T7_ours_u{u:.2f}") for u in (0.15, 0.2, 0.25, 0.3)],
              ["0.99 / 0.83", "0.95 / 0.79", "0.92 / 0.77", "0.89 / 0.74", "0.84 / 0.72"],
              "Scans arrive every T_u seconds; positions still update every step.")
out += paired("Appendix: LiDAR noise, uniform on [-eps, eps] per axis on every hit",
              [("0 m", "A_oeclbf", "F_final")] + [(f"{b} m", f"T8_oe_n{b:.3f}", f"T8_ours_n{b:.3f}") for b in (0.005, 0.01, 0.025, 0.05, 0.1)],
              ["0.99 / 0.83", "0.95 / 0.78", "0.93 / 0.76", "0.94 / 0.74", "0.91 / 0.74", "0.86 / 0.72"],
              "The paper's noise was one-sided, [0, eps], so its reported values are not directly comparable.")

TABLES.mkdir(parents=True, exist_ok=True)
txt = "\n".join(out)
(TABLES / "paper_tables.md").write_text(txt + "\n", encoding="utf-8")
print(txt)
