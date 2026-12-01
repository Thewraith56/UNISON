"""Labelling ablation: the OE-CLBF pipeline UNCHANGED (SVM C=10, gamma=4, GAT gamma=0.5, their exploration, same QP),
except that LiDAR scans are labelled with OUR rule (unison.unison.scan_points, incl. class weights).
Writes results/raw/attribution/L_oeclbf_with_our_labels.jsonl (resumable via .partial.jsonl).
    python scripts/run_label_swap.py --workers 2
"""
from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import argparse, json, os, time, yaml
import numpy as np
from multiprocessing import Pool
from sklearn.svm import SVC
import unison.oeclbf.sim as S
from unison.oeclbf import svm_cbf
from unison.unison import scan_points, DEFAULTS
from unison.benchmark.evaluate import episodes

NAME = "L_oeclbf_with_our_labels"; CFG = None; ATT = None


def our_samples(p, dists, angles, d_max, svm_cfg):
    Z, y, w = scan_points(p, dists, angles, d_max, CFG["agent"]["radius"], DEFAULTS)
    return Z, y * w            # weights carried in |y|, sign is the label (decoded in fit below)


def weighted_fit(self, Z, y):
    t0 = time.perf_counter()
    y = np.asarray(y, float); lab = np.sign(y).astype(int); w = np.abs(y)
    if np.all(lab == -1): self.trivial = np.inf
    elif np.all(lab == 1): self.trivial = -np.inf
    else:
        self.trivial = None
        clf = SVC(C=self.C, kernel="rbf", gamma=self.gamma, tol=1e-3, cache_size=50).fit(Z, lab, sample_weight=w)
        self.sv = clf.support_vectors_; self.coef = clf.dual_coef_[0]; self.b = float(clf.intercept_[0])
    self.fit_time = time.perf_counter() - t0
    return self


def init(base):
    global CFG, ATT
    CFG = yaml.safe_load(open(base))
    from unison.oeclbf.attention import make_attention
    ATT = make_attention("gat", CFG, str(GAT))
    S.lidar_samples = our_samples                 # swap the labelling rule only
    svm_cbf.SVMBarrier.fit = weighted_fit         # use the class weights


def one(ep):
    t0 = time.time()
    out = S.run_episode(ep["world"], ep["S"], ep["G"], ep["L"], CFG, ATT, CFG["attention"]["gamma"], seed=ep["seed"])
    return dict(env=ep["env"], task=ep["task"], trial=ep["trial"], success=out["success"].tolist(),
                spl=out["spl"].tolist(), steps=out["steps"].tolist(), status=out["status"].tolist(),
                collision_kind=out["collision_kind"], path_len=out["path_len"].tolist(), L_star=ep["L"].tolist(),
                svm_ms=out["svm_ms"], svm_train_size=out["svm_train_size"], used_nbrs=out["used_nbrs"],
                explore_triggers=out["explore_triggers"], wall_s=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--base", default=str(CONFIG))
    a = ap.parse_args(); eps = list(episodes(yaml.safe_load(open(a.base))))
    part = run_path(NAME, partial=True)
    done = {(r["env"], r["task"], r["trial"]) for r in map(json.loads, open(part))} if os.path.exists(part) else set()
    todo = [ep for ep in eps if (ep["env"], ep["task"], ep["trial"]) not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True); t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.base,)) as pool, open(part, "a") as f:
        for k, r in enumerate(pool.imap_unordered(one, todo, chunksize=1)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if (k + 1) % 15 == 0: print(f"  {len(done) + k + 1}/150 ({time.time() - t0:.0f}s)", flush=True)
    rows = sorted({(r["env"], r["task"], r["trial"]): r for r in map(json.loads, open(part))}.values(),
                  key=lambda r: (r["env"], r["task"], r["trial"]))
    with open(run_path(NAME), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("DONE", len(rows), "succ %.3f" % np.mean([np.mean(r["success"]) for r in rows]), flush=True)
