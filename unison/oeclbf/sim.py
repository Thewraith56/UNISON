"""Decentralised OE-CLBF episode simulation (paper Sec. 4, App. B).

Every control step each agent: scans LiDAR -> receives neighbours' states/readings within the
communication radius -> keeps neighbours whose attention weight >= gamma -> trains an RBF SVM on
the pooled readings -> solves the SVM-based CBF-CLF-QP -> (if infeasible or stuck) explores.
"""
from __future__ import annotations

import numpy as np

from .attention import adjacency, node_features
from ..benchmark.env import World
from ..benchmark.qp import solve_cbf_clf_qp
from .svm_cbf import SVMBarrier, lidar_samples
from ..benchmark.sensing import refresh_mask, noisy_scans


def _qp_cfg(cfg):
    a, c = cfg["agent"], cfg["controller"]
    return dict(v_max=a["v_max"], agent_radius=a["radius"], agent_margin=c["agent_margin"],
                k_obs=c["k_obs"], k_agent=c["k_agent"], eps_clf=c["eps_clf"], xi=c["xi"])


def run_episode(world: World, S, G, L_star, cfg, attention, gamma, seed, record=False,
                max_steps=None, sensing=None):
    """sensing: optional dict(update_time=s, noise_beta=m) for Tables 7/8 (see oeclbf/sensing.py); default = none."""
    rng = np.random.default_rng(seed)
    a_cfg, l_cfg, c_cfg, e_cfg = cfg["agent"], cfg["lidar"], cfg["controller"], cfg["exploration"]
    n = len(S)
    r, dt = a_cfg["radius"], cfg["dt"]
    T = max_steps or cfg["max_steps"]
    angles = 2 * np.pi * np.arange(l_cfg["n_rays"]) / l_cfg["n_rays"]
    d_max = l_cfg["d_max"]
    qcfg = _qp_cfg(cfg)
    svm_cfg = cfg["svm"]

    P = S.astype(float).copy()
    V = np.zeros((n, 2))
    status = np.zeros(n, int)          # 0 active, 1 reached, 2 collided
    end_step = np.full(n, T)
    path_len = np.zeros(n)
    hist = [P.copy()]                  # for stuck detection
    mode_left = np.zeros(n, int)       # >0: steps left in exploration mode
    exp_target = np.zeros((n, 2))
    exp_target_left = np.zeros(n, int)
    coll_kind = [""] * n
    svm_times, n_train, n_used_nbrs = [], [], []
    n_explore_triggers = 0
    rec = {"X": [], "A": [], "U": [], "active": []} if record else None
    sens = sensing or {}
    refresh = refresh_mask(T, dt, sens.get("update_time"))
    beta_n = sens.get("noise_beta", 0.0)
    bars = [None] * n

    for t in range(T):
        # 1) LiDAR scans and labelled readings Z_i  (A = adjacency is recomputed every step: positions are shared)
        A = adjacency(P, cfg["comm_radius"])
        if refresh[t]:
            Dists = np.stack([world.lidar(P[i], angles, d_max) for i in range(n)])
            Dn, An = noisy_scans(P, Dists, angles, d_max, beta_n, seed, t)
            ang_i = (lambda i: An[i]) if np.ndim(An) == 2 else (lambda i: An)
            samples = [lidar_samples(P[i], Dn[i], ang_i(i), d_max, svm_cfg) for i in range(n)]
            endpoints = [P[i][None] + Dn[i][:, None] * np.stack([np.cos(ang_i(i)), np.sin(ang_i(i))], 1)
                         for i in range(n)]
            # 2) communication graph and attention
            W = attention.weights(P, V, G, Dn, A, endpoints)
        U = np.zeros((n, 2))
        for i in range(n):
            if status[i] != 0:
                continue
            nbrs = [j for j in np.nonzero(A[i])[0] if j != i]
            if refresh[t] or bars[i] is None:
                used = [j for j in nbrs if W[i, j] >= gamma] if gamma > 0 else nbrs
                Z = np.concatenate([samples[i][0]] + [samples[j][0] for j in used])
                y = np.concatenate([samples[i][1]] + [samples[j][1] for j in used])
                if svm_cfg.get("neighbour_positions_free", False):
                    Z = np.concatenate([Z, P[used]]) if used else Z
                    y = np.concatenate([y, -np.ones(len(used), int)]) if used else y
                bars[i] = SVMBarrier(svm_cfg["C"], svm_cfg["gamma"]).fit(Z, y)
                svm_times.append(bars[i].fit_time)
                n_train.append(len(y))
                n_used_nbrs.append(len(used))
            bar = bars[i]                       # between refreshes: the last trained SVM (OE-CLBF paper Table 7)
            h, gh = bar.value_and_grad(P[i])
            nbr_pos = [P[j] for j in nbrs]

            def qp_to(target):
                return solve_cbf_clf_qp(P[i], target, h, gh, nbr_pos, qcfg)

            if mode_left[i] > 0:
                # ---- exploration mode (App. B, Alg. 1)
                u, ok = _explore_step(i, P, world, bar, qp_to, exp_target, exp_target_left, rng, e_cfg, d_max, r)
                mode_left[i] -= 1
                if not ok:
                    u = np.zeros(2)
            else:
                # ---- convergence mode
                u, feasible = qp_to(G[i])
                stuck = False
                if len(hist) > e_cfg["stuck_window"]:
                    moved = np.linalg.norm(P[i] - hist[-e_cfg["stuck_window"] - 1][i])
                    far = np.linalg.norm(P[i] - G[i]) > e_cfg["stuck_goal_dist"]
                    stuck = far and moved < e_cfg["stuck_move"]
                if e_cfg["enabled"] and (not feasible or stuck):
                    n_explore_triggers += 1
                    mode_left[i] = e_cfg["n_explore"]
                    exp_target_left[i] = 0
                    u, ok = _explore_step(i, P, world, bar, qp_to, exp_target, exp_target_left, rng, e_cfg, d_max, r)
                    mode_left[i] -= 1
                    if not ok:
                        u = np.zeros(2)
                elif not feasible:
                    u = np.zeros(2)
            U[i] = u

        if record:
            rec["X"].append(node_features(P, V, G, Dn, cfg))
            rec["A"].append(A.copy())
            rec["U"].append(U.copy())
            rec["active"].append(status == 0)

        # 3) integrate single-integrator dynamics
        active = status == 0
        newP = P + U * dt
        path_len[active] += np.linalg.norm(U[active] * dt, axis=1)
        V = U.copy()
        P = np.where(active[:, None], newP, P)
        hist.append(P.copy())
        if len(hist) > e_cfg["stuck_window"] + 2:
            hist.pop(0)
        # 4) collisions (agent-obstacle, agent-agent) and goal reaching
        d_obs = world.dist_to_obstacles(P)
        dd = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(n) * 1e9
        coll = (d_obs < r) | (dd.min(1) < 2 * r)
        for i in range(n):
            if status[i] == 0 and coll[i]:
                coll_kind[i] = "obstacle" if d_obs[i] < r else "agent"
                status[i] = 2
                end_step[i] = t + 1
            elif status[i] == 0 and np.linalg.norm(P[i] - G[i]) <= cfg["goal_tol"]:
                status[i] = 1
                end_step[i] = t + 1
        if np.all(status != 0) and not record:
            break

    success = (status == 1).astype(float)
    spl = success * L_star / np.maximum(L_star, np.maximum(path_len, 1e-9))
    out = dict(success=success, spl=spl, steps=end_step.astype(float), status=status,
               path_len=path_len, L_star=L_star, episode_steps=int(end_step.max()),
               svm_ms=float(np.mean(svm_times) * 1e3) if svm_times else 0.0,
               svm_train_size=float(np.mean(n_train)) if n_train else 0.0,
               used_nbrs=float(np.mean(n_used_nbrs)) if n_used_nbrs else 0.0,
               explore_triggers=n_explore_triggers, collision_kind=coll_kind)
    if record:
        out["record"] = {k: np.array(v) for k, v in rec.items()}
    return out


def _explore_step(i, P, world, bar, qp_to, exp_target, exp_target_left, rng, e_cfg, d_max, r):
    """One step of the exploration mode: steer towards a sampled nearby state; samples that
    are unsafe under the learned CBF, or whose QP is infeasible, are discarded and re-drawn."""
    for _ in range(e_cfg["max_resample"]):
        if exp_target_left[i] <= 0 or np.linalg.norm(P[i] - exp_target[i]) < 0.05:
            ang = rng.uniform(0, 2 * np.pi)
            rad = d_max * np.sqrt(rng.uniform())
            x = P[i] + rad * np.array([np.cos(ang), np.sin(ang)])
            x = np.clip(x, [r, r], [world.width - r, world.height - r])
            if bar.value(x)[0] <= 0:
                exp_target_left[i] = 0
                continue
            exp_target[i] = x
            exp_target_left[i] = e_cfg["steps_per_sample"]
        u, ok = qp_to(exp_target[i])
        if ok:
            exp_target_left[i] -= 1
            return u, True
        exp_target_left[i] = 0
    return np.zeros(2), False
