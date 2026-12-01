"""UNISON: the safety map and the sub-goal layer, dropped into the OE-CLBF benchmark.

Everything except the safety function and the way out of deadlocks is shared with OE-CLBF:
same world, LiDAR, tasks, seeds, CBF-CLF-QP (unison.benchmark.qp.solve_cbf_clf_qp), robot-robot CBFs,
collision rules and metrics (success / SPL / time steps).

Replaced:
  SVM retrained every step + GAT neighbour filter   ->  BayesMap: fixed RBF grid, information-form Bayesian
                                                        linear regression with forgetting; each robot adds its
                                                        own and every in-range neighbour's new scan once;
                                                        h(p) = -(mu(p) + beta * sigma(p))
  Random exploration                                ->  deterministic sub-goal layer (subgoal)
No offline phase: no expert data, no attention network, no training.
The frozen parameter values are in configs/frozen_params.json; DEFAULTS are the earlier (attribution-table) values.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import scipy.sparse as sps

from .benchmark.qp import solve_cbf_clf_qp
from .benchmark.sensing import refresh_mask, noisy_scans

DEFAULTS = dict(
    spacing=0.2, ls=0.2, cut=3.0,          # RBF grid (m); features truncated at cut*ls
    prior_var=1.0, noise_var=0.3, beta=2.0,
    forget=0.9,                            # per-step forgetting factor; overridden by tau if tau is set
    tau=None,                              # memory time (s): forget = exp(-dt / tau)  (0.9 per 0.1 s <=> tau = 0.95 s)
    window=2.0,                            # half-width (m) of the local window solved around the agent
    infl_margin=0.1,                       # C-space inflation = agent radius + infl_margin
    occ_offsets=(0.0, 0.05, 0.10), n_free=4,
    planner="subgoal", rtaa_expand=300, rtaa_lookahead=0.6, rtaa_occ_mu=0.1,
    sub_every=5, sub_radii=(0.4, 0.8), sub_dirs=24, sub_margin=0.05, revisit_r=0.3, revisit_w=0.6,
    share_scans=True,                      # sharing experiment (OE-CLBF paper Table 4): False = use only the agent's own scans (positions still shared)
    update_time=None, noise_beta=0.0,      # Tables 7 / 8 (unison/benchmark/sensing.py); defaults = every step, no noise
)


# ------------------------------------------------------------------ M1: labelling
def scan_points(p, dists, angles, d_max, agent_r, P):
    dirs = np.stack([np.cos(angles), np.sin(angles)], 1)
    hit = dists < d_max - 1e-9
    infl = agent_r + P["infl_margin"]
    Z, Y, W = [], [], []
    for o in P["occ_offsets"]:                                  # occupied band at / just behind each hit
        Z.append(p + dirs[hit] * (dists[hit] + o)[:, None]); Y.append(np.ones(hit.sum()))
        W.append(np.full(hit.sum(), P["n_free"] / len(P["occ_offsets"])))
    reach = np.where(hit, np.maximum(dists - infl - 0.05, 0.0), dists)
    H = p + dirs[hit] * dists[hit, None]
    for f in np.linspace(0.15, 1.0, P["n_free"]):              # free samples, kept only if > infl from ANY hit
        F = p + dirs * (f * reach)[:, None]
        if len(H):
            F = F[np.min(np.linalg.norm(F[:, None] - H[None], axis=2), axis=1) > infl + 0.05]
        Z.append(F); Y.append(-np.ones(len(F))); W.append(np.ones(len(F)))
    return np.concatenate(Z), np.concatenate(Y), np.concatenate(W)


def scan_points_clean(p, dists, angles, d_max, agent_r, P):
    """CLEAN labelling: one sampling spacing, two physical distances, no weights.
      ds = ell / 2       sampling spacing along every beam (half the kernel width)
      r  = robot radius  obstacles are grown by r (configuration space; same convention as the OE-CLBF codebase)
      m  = r / 2         safety margin: a gap of +-m is left around the target boundary  b = hit - r - m
      obstacle (y=+1): samples from (hit - r) to (hit + r)         [grown obstacle surface + thickness r]
      free     (y=-1): samples from ds up to (hit - r - 2m), or up to d_max if no hit
      C-space        : a free sample is kept only if no observed hit lies within r + 2m of it
    Free and obstacle samples have equal density and leave a symmetric gap around b, so the learned zero crossing
    lies near b (r + m = 1.5 r in front of the real surface). No class weights."""
    r, m, ds = agent_r, P.get("clean_margin", agent_r / 2.0), P["ls"] / 2.0
    dirs = np.stack([np.cos(angles), np.sin(angles)], 1)
    hit = dists < d_max - 1e-9
    Hp = p + dirs[hit] * dists[hit, None]
    reach = np.where(hit, dists - r - 2 * m, dists)
    F = np.array([p + dirs[l] * s for l in range(len(dists)) for s in np.arange(ds, reach[l] + 1e-9, ds)]).reshape(-1, 2)
    if len(Hp) and len(F):
        F = F[np.min(np.linalg.norm(F[:, None] - Hp[None], axis=2), axis=1) > r + 2 * m]
    O = np.array([p + dirs[l] * (dists[l] + s) for l in np.nonzero(hit)[0] for s in np.arange(-r, r + 1e-9, ds)]).reshape(-1, 2)
    Z = np.concatenate([O, F]); Y = np.concatenate([np.ones(len(O)), -np.ones(len(F))])
    return Z, Y, np.ones(len(Y))


# ------------------------------------------------------------------ M2 + M4: Bayesian feature map
class BayesMap:
    def __init__(self, width, height, P):
        self.P = P
        s = P["spacing"]
        self.gx = np.arange(-2 * s, width + 2 * s + 1e-9, s)
        self.gy = np.arange(-2 * s, height + 2 * s + 1e-9, s)
        self.nx, self.ny = len(self.gx), len(self.gy)
        self.C = np.array(np.meshgrid(self.gx, self.gy)).reshape(2, -1).T     # index = iy*nx + ix
        self.K = len(self.C)
        self.p0 = 1.0 / P["prior_var"]
        # information matrix Lam = p0*I + c*A, information vector eta = c*b  (lazy scaling makes forgetting O(1))
        self.A = np.zeros((self.K, self.K)); self.b = np.zeros(self.K); self.c = 1.0
        n = int(np.ceil(2 * P["cut"] * P["ls"] / s)) + 1
        self.off = np.array([(a, b) for a in range(n) for b in range(n)])
        self.cache = None

    def _sparse(self, Z):
        s, cut, ls = self.P["spacing"], self.P["cut"] * self.P["ls"], self.P["ls"]
        i0 = np.floor((Z - [self.gx[0], self.gy[0]] - cut) / s).astype(int) + 1
        I = i0[:, None, :] + self.off[None]
        inb = (I[..., 0] >= 0) & (I[..., 0] < self.nx) & (I[..., 1] >= 0) & (I[..., 1] < self.ny)
        I[..., 0] = np.clip(I[..., 0], 0, self.nx - 1); I[..., 1] = np.clip(I[..., 1], 0, self.ny - 1)
        k = I[..., 1] * self.nx + I[..., 0]
        d2 = ((Z[:, None, :] - self.C[k]) ** 2).sum(-1)
        ok = inb & (d2 < cut ** 2)
        return k, np.where(ok, np.exp(-d2 / (2 * ls ** 2)), 0.0)

    def decay(self):
        self.c *= self.P["forget"]                  # Lam <- lam*Lam + (1-lam)*p0*I ,  eta <- lam*eta
        if self.c < 1e-8:
            self.A *= self.c; self.b *= self.c; self.c = 1.0
        self.cache = None

    def update(self, Z, Y, W):
        k, v = self._sparse(Z)
        nz = v > 0
        r = np.repeat(np.arange(len(Z)), k.shape[1]).reshape(k.shape)[nz]
        F = sps.csr_matrix((v[nz], (r, k[nz])), shape=(len(Z), self.K)); F.sum_duplicates()
        FW = sps.diags(W / self.P["noise_var"]) @ F
        M = (FW.T @ F).tocoo()                       # sum_n w_n psi_n psi_n^T  (sparse, unique entries)
        self.A[M.row, M.col] += M.data / self.c
        self.b += (FW.T @ Y) / self.c
        self.cache = None

    def _local(self, p):
        """Local window around p: solve the window block (features outside conditioned at the prior)."""
        key = (round(p[0], 3), round(p[1], 3))
        if self.cache is not None and self.cache[0] == key:
            return self.cache[1:]
        w = self.P["window"]
        idx = np.nonzero((np.abs(self.C[:, 0] - p[0]) <= w) & (np.abs(self.C[:, 1] - p[1]) <= w))[0]
        Lb = self.c * self.A[np.ix_(idx, idx)]; Lb[np.diag_indices(len(idx))] += self.p0
        cf = cho_factor(Lb)
        m = cho_solve(cf, self.c * self.b[idx])
        self.cache = (key, idx, cf, m)
        return idx, cf, m

    def h_batch(self, Q, centre, beta):
        idx, cf, m = self._local(centre)
        D = Q[:, None, :] - self.C[idx][None]
        F = np.exp(-(D ** 2).sum(-1) / (2 * self.P["ls"] ** 2))
        mu = F @ m
        var = np.einsum("ij,ji->i", F, cho_solve(cf, F.T))
        return -(mu + beta * np.sqrt(np.maximum(var, 1e-12)))

    def mu_batch(self, Q, centre):
        idx, cf, m = self._local(centre)
        D = Q[:, None, :] - self.C[idx][None]
        return np.exp(-(D ** 2).sum(-1) / (2 * self.P["ls"] ** 2)) @ m

    def h_and_grad(self, p, beta):
        idx, cf, m = self._local(p)
        D = p[None] - self.C[idx]
        f = np.exp(-(D ** 2).sum(-1) / (2 * self.P["ls"] ** 2))
        df = -(D / self.P["ls"] ** 2) * f[:, None]
        v = cho_solve(cf, f)
        mu = f @ m; sig = np.sqrt(max(f @ v, 1e-12))
        return -(mu + beta * sig), -(df.T @ m + beta * (df.T @ v) / sig)


# ------------------------------------------------------------------ M6: sub-goal layer
def subgoal(mp, p, goal, hist, P, beta, world, r):
    ang = np.linspace(0, 2 * np.pi, P["sub_dirs"], endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    cands = [goal] if np.linalg.norm(goal - p) < max(P["sub_radii"]) else []
    cands += [p + rr * d for rr in P["sub_radii"] for d in dirs]
    cands = [np.clip(c, [r, r], [world.width - r, world.height - r]) for c in cands]
    lin = np.linspace(0.1, 1.0, 6)
    segs = np.concatenate([p + lin[:, None] * (c - p) for c in cands])
    hv = mp.h_batch(segs, p, beta).reshape(len(cands), len(lin)).min(1)
    recent = np.array(hist[-120::5]) if hist else np.zeros((0, 2))
    best, bs = goal, np.inf
    for c, hc in zip(cands, hv):
        if hc < P["sub_margin"]:
            continue
        sc = np.linalg.norm(c - goal)
        if len(recent):
            sc += P["revisit_w"] * np.sum(np.linalg.norm(recent - c, axis=1) < P["revisit_r"])
        if sc < bs:
            best, bs = c, sc
    return best


# ------------------------------------------------------------------ episode loop (mirrors unison.oeclbf.sim.run_episode)
def run_episode_unison(world, S, G, L_star, cfg, seed, params=None, max_steps=None):
    Pm = dict(DEFAULTS, **(params or {}))
    a_cfg, l_cfg, c_cfg = cfg["agent"], cfg["lidar"], cfg["controller"]
    n = len(S); r, dt = a_cfg["radius"], cfg["dt"]; T = max_steps or cfg["max_steps"]
    angles = 2 * np.pi * np.arange(l_cfg["n_rays"]) / l_cfg["n_rays"]; d_max = l_cfg["d_max"]
    qcfg = dict(v_max=a_cfg["v_max"], agent_radius=r, agent_margin=c_cfg["agent_margin"],
                k_obs=c_cfg["k_obs"], k_agent=c_cfg["k_agent"], eps_clf=c_cfg["eps_clf"], xi=c_cfg["xi"])
    beta = Pm["beta"]
    if Pm.get("tau"):
        Pm["forget"] = float(np.exp(-dt / Pm["tau"]))
    traj = [] if Pm.get("record_traj") else None
    maps = [BayesMap(world.width, world.height, Pm) for _ in range(n)]
    if Pm["planner"] == "rtaa":
        from .planners.rtaa import RTAAStar
        planners = [RTAAStar(world.width, world.height, G[i], n_expand=Pm["rtaa_expand"],
                             lookahead=Pm["rtaa_lookahead"], window=d_max + 0.1, agent_r=r) for i in range(n)]
    P = S.astype(float).copy()
    status = np.zeros(n, int); end_step = np.full(n, T); path_len = np.zeros(n)
    sub = G.astype(float).copy(); hists = [[] for _ in range(n)]
    coll_kind = [""] * n; map_times = []; infeas = 0
    refresh = refresh_mask(T, dt, Pm.get("update_time"))
    lab = scan_points_clean if Pm.get("labels") == "clean" else scan_points
    for t in range(T):
        if traj is not None:
            traj.append((P.copy(), status.copy()))
        if refresh[t]:
            Dists = np.stack([world.lidar(P[i], angles, d_max) for i in range(n)])
            Dn, An = noisy_scans(P, Dists, angles, d_max, Pm["noise_beta"], Pm.get("noise_seed", seed), t)
            scans = [lab(P[i], Dn[i], An[i] if np.ndim(An) == 2 else An, d_max, r, Pm) for i in range(n)]
        U = np.zeros((n, 2))
        for i in range(n):
            if status[i] != 0:
                continue
            t0 = time.perf_counter()
            mp = maps[i]; mp.decay()
            nbrs = [j for j in range(n) if j != i and np.linalg.norm(P[i] - P[j]) <= cfg["comm_radius"]]
            if refresh[t]:                             # every in-range scan, each once (no attention filter)
                for j in ([i] + nbrs if Pm["share_scans"] else [i]):
                    mp.update(*scans[j])
            h, gh = mp.h_and_grad(P[i], beta)
            map_times.append(time.perf_counter() - t0)
            hists[i].append(P[i].copy())
            if t % Pm["sub_every"] == 0 and Pm["planner"] != "none":   # "none" (OE-CLBF paper Table 6): steer straight to the goal
                if Pm["planner"] == "rtaa":            # blocked = map MEAN says occupied (unknown = free)
                    planners[i].sense(P[i], lambda Q, mp=mp, c=P[i]: mp.mu_batch(Q, c) > Pm["rtaa_occ_mu"])
                    sub[i] = planners[i].plan(P[i])
                else:
                    sub[i] = subgoal(mp, P[i], G[i], hists[i], Pm, beta, world, r)
            u, ok = solve_cbf_clf_qp(P[i], sub[i], h, gh, [P[j] for j in nbrs], qcfg)
            if not ok:
                infeas += 1; u = np.zeros(2)
            U[i] = u
        active = status == 0
        path_len[active] += np.linalg.norm(U[active] * dt, axis=1)
        P = np.where(active[:, None], P + U * dt, P)
        d_obs = world.dist_to_obstacles(P)
        dd = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(n) * 1e9
        coll = (d_obs < r) | (dd.min(1) < 2 * r)
        for i in range(n):
            if status[i] == 0 and coll[i]:
                coll_kind[i] = "obstacle" if d_obs[i] < r else "agent"; status[i] = 2; end_step[i] = t + 1
            elif status[i] == 0 and np.linalg.norm(P[i] - G[i]) <= cfg["goal_tol"]:
                status[i] = 1; end_step[i] = t + 1
        if np.all(status != 0):
            break
    success = (status == 1).astype(float)
    spl = success * L_star / np.maximum(L_star, np.maximum(path_len, 1e-9))
    return dict(success=success, spl=spl, steps=end_step.astype(float), status=status, path_len=path_len,
                L_star=L_star, map_ms=float(np.mean(map_times) * 1e3) if map_times else 0.0,
                qp_infeasible=infeas, collision_kind=coll_kind, traj=traj)
