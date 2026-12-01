"""Attribution study: swap the map and the deadlock handling independently.

  H1  OE-CLBF map (SVM + GAT, gamma=0.5)  +  OUR sub-goal layer        (instead of their exploration)
  H2  OUR Bayesian feature map            +  THEIR exploration (App. B) (instead of our sub-goal layer)

Together with A_oeclbf (their map + their exploration) and P_unison_old_labels (our map + our sub-goal layer)
this is a 2x2 design that separates the effect of the map from the effect of the planner.
Everything else is identical to unison.oeclbf.sim.run_episode / unison.unison.run_episode_unison.
"""
from __future__ import annotations

import time
import numpy as np

from ..oeclbf.attention import adjacency
from ..benchmark.qp import solve_cbf_clf_qp
from ..oeclbf.svm_cbf import SVMBarrier, lidar_samples
from ..oeclbf.sim import _qp_cfg, _explore_step
from ..unison import DEFAULTS, BayesMap, scan_points, subgoal


class _SVMAdapter:
    """Lets our sub-goal layer query an SVMBarrier (no uncertainty term: beta is ignored)."""
    def __init__(self, bar): self.bar = bar
    def h_batch(self, Q, centre, beta): return np.asarray(self.bar.value(Q), float).reshape(-1)


class _BayesAdapter:
    """Lets THEIR _explore_step query our map (it calls .value(x)[0])."""
    def __init__(self, mp, centre, beta): self.mp, self.c, self.beta = mp, centre, beta
    def value(self, x): return self.mp.h_batch(np.atleast_2d(x), self.c, self.beta)


def _finish(status, end_step, path_len, L_star, times, extra):
    success = (status == 1).astype(float)
    spl = success * L_star / np.maximum(L_star, np.maximum(path_len, 1e-9))
    return dict(success=success, spl=spl, steps=end_step.astype(float), status=status, path_len=path_len,
                L_star=L_star, map_ms=float(np.mean(times) * 1e3) if times else 0.0, **extra)


def _step_physics(P, U, status, end_step, path_len, world, G, cfg, coll_kind, t):
    n, r, dt = len(P), cfg["agent"]["radius"], cfg["dt"]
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
    return P


def run_H1(world, S, G, L_star, cfg, attention, gamma, seed, params=None):
    """SVM + GAT map (exactly as OE-CLBF) driven by our sub-goal layer, or by RTAA* if params['planner']=='rtaa'."""
    Pm = dict(DEFAULTS, **(params or {}))
    if Pm["planner"] == "rtaa":
        from .rtaa import RTAAStar
        planners = [RTAAStar(world.width, world.height, G[i], n_expand=Pm["rtaa_expand"], lookahead=Pm["rtaa_lookahead"],
                             window=cfg["lidar"]["d_max"] + 0.1, agent_r=cfg["agent"]["radius"]) for i in range(len(S))]
    l_cfg, svm_cfg = cfg["lidar"], cfg["svm"]
    n, r, T = len(S), cfg["agent"]["radius"], cfg["max_steps"]
    angles = 2 * np.pi * np.arange(l_cfg["n_rays"]) / l_cfg["n_rays"]; d_max = l_cfg["d_max"]
    qcfg = _qp_cfg(cfg)
    P = S.astype(float).copy(); V = np.zeros((n, 2))
    status = np.zeros(n, int); end_step = np.full(n, T); path_len = np.zeros(n)
    sub = G.astype(float).copy(); hists = [[] for _ in range(n)]; coll_kind = [""] * n; times = []; used_n = []
    for t in range(T):
        Dists = np.stack([world.lidar(P[i], angles, d_max) for i in range(n)])
        samples = [lidar_samples(P[i], Dists[i], angles, d_max, svm_cfg) for i in range(n)]
        endpoints = [P[i][None] + Dists[i][:, None] * np.stack([np.cos(angles), np.sin(angles)], 1) for i in range(n)]
        A = adjacency(P, cfg["comm_radius"])
        W = attention.weights(P, V, G, Dists, A, endpoints)
        U = np.zeros((n, 2))
        for i in range(n):
            if status[i] != 0: continue
            nbrs = [j for j in np.nonzero(A[i])[0] if j != i]
            used = [j for j in nbrs if W[i, j] >= gamma] if gamma > 0 else nbrs
            Z = np.concatenate([samples[i][0]] + [samples[j][0] for j in used])
            y = np.concatenate([samples[i][1]] + [samples[j][1] for j in used])
            if svm_cfg.get("neighbour_positions_free", False) and used:
                Z = np.concatenate([Z, P[used]]); y = np.concatenate([y, -np.ones(len(used), int)])
            bar = SVMBarrier(svm_cfg["C"], svm_cfg["gamma"]).fit(Z, y)
            times.append(bar.fit_time); used_n.append(len(used))
            h, gh = bar.value_and_grad(P[i])
            hists[i].append(P[i].copy())
            if t % Pm["sub_every"] == 0:
                if Pm["planner"] == "rtaa":            # blocked = SVM says obstacle, only where the SVM has data
                    planners[i].sense(P[i], lambda Q, bar=bar: np.asarray(bar.value(Q), float).reshape(-1) <= 0)
                    sub[i] = planners[i].plan(P[i])
                else:
                    sub[i] = subgoal(_SVMAdapter(bar), P[i], G[i], hists[i], Pm, Pm["beta"], world, r)
            u, ok = solve_cbf_clf_qp(P[i], sub[i], h, gh, [P[j] for j in nbrs], qcfg)
            U[i] = u if ok else np.zeros(2)
        V = U.copy()
        P = _step_physics(P, U, status, end_step, path_len, world, G, cfg, coll_kind, t)
        if np.all(status != 0): break
    return _finish(status, end_step, path_len, L_star, times,
                   dict(collision_kind=coll_kind, used_nbrs=float(np.mean(used_n)) if used_n else 0.0, explore_triggers=0))


def run_H2(world, S, G, L_star, cfg, seed, params=None):
    """Our Bayesian feature map driven by THEIR exploration mechanism (same trigger and settings as OE-CLBF)."""
    Pm = dict(DEFAULTS, **(params or {}))
    rng = np.random.default_rng(seed)
    l_cfg, e_cfg = cfg["lidar"], cfg["exploration"]
    n, r, T = len(S), cfg["agent"]["radius"], cfg["max_steps"]
    angles = 2 * np.pi * np.arange(l_cfg["n_rays"]) / l_cfg["n_rays"]; d_max = l_cfg["d_max"]
    qcfg = _qp_cfg(cfg); beta = Pm["beta"]
    maps = [BayesMap(world.width, world.height, Pm) for _ in range(n)]
    P = S.astype(float).copy()
    status = np.zeros(n, int); end_step = np.full(n, T); path_len = np.zeros(n)
    hist = [P.copy()]; mode_left = np.zeros(n, int); exp_target = np.zeros((n, 2)); exp_target_left = np.zeros(n, int)
    coll_kind = [""] * n; times = []; triggers = 0
    for t in range(T):
        Dists = np.stack([world.lidar(P[i], angles, d_max) for i in range(n)])
        scans = [scan_points(P[i], Dists[i], angles, d_max, r, Pm) for i in range(n)]
        U = np.zeros((n, 2))
        for i in range(n):
            if status[i] != 0: continue
            t0 = time.perf_counter()
            mp = maps[i]; mp.decay()
            nbrs = [j for j in range(n) if j != i and np.linalg.norm(P[i] - P[j]) <= cfg["comm_radius"]]
            for j in [i] + nbrs: mp.update(*scans[j])
            h, gh = mp.h_and_grad(P[i], beta)
            times.append(time.perf_counter() - t0)
            nbr_pos = [P[j] for j in nbrs]
            def qp_to(target, i=i, h=h, gh=gh, nbr_pos=nbr_pos):
                return solve_cbf_clf_qp(P[i], target, h, gh, nbr_pos, qcfg)
            bar = _BayesAdapter(mp, P[i], beta)
            if mode_left[i] > 0:
                u, ok = _explore_step(i, P, world, bar, qp_to, exp_target, exp_target_left, rng, e_cfg, d_max, r)
                mode_left[i] -= 1
                if not ok: u = np.zeros(2)
            else:
                u, feasible = qp_to(G[i])
                stuck = False
                if len(hist) > e_cfg["stuck_window"]:
                    moved = np.linalg.norm(P[i] - hist[-e_cfg["stuck_window"] - 1][i])
                    stuck = np.linalg.norm(P[i] - G[i]) > e_cfg["stuck_goal_dist"] and moved < e_cfg["stuck_move"]
                if e_cfg["enabled"] and (not feasible or stuck):
                    triggers += 1; mode_left[i] = e_cfg["n_explore"]; exp_target_left[i] = 0
                    u, ok = _explore_step(i, P, world, bar, qp_to, exp_target, exp_target_left, rng, e_cfg, d_max, r)
                    mode_left[i] -= 1
                    if not ok: u = np.zeros(2)
                elif not feasible:
                    u = np.zeros(2)
            U[i] = u
        P = _step_physics(P, U, status, end_step, path_len, world, G, cfg, coll_kind, t)
        hist.append(P.copy())
        if len(hist) > e_cfg["stuck_window"] + 2: hist.pop(0)
        if np.all(status != 0): break
    return _finish(status, end_step, path_len, L_star, times,
                   dict(collision_kind=coll_kind, used_nbrs=0.0, explore_triggers=triggers))
