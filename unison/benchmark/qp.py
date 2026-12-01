"""CBF-CLF-QP (paper eq. 5) for a single-integrator agent  p' = u.

    min_{u, delta}  |u|^2 + xi * delta^2
    s.t.  grad h_obs(p) . u + k_obs * h_obs(p) >= 0          (SVM-based obstacle CBF)
          grad h_ij(p) . u + k_agent * h_ij / 2 >= 0         (pairwise agent CBFs, split 50/50)
          2 (p - g) . u + eps * |p - g|^2 <= delta           (CLF, V = |p - g|^2)
          |u| <= v_max                                       (polygonal inner approximation)
"""
from __future__ import annotations

import numpy as np
import osqp
from scipy import sparse

_N_BOX = 16
_ANG = 2 * np.pi * np.arange(_N_BOX) / _N_BOX
_BOX_N = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)


def solve_cbf_clf_qp(p, target, h_obs, grad_h_obs, nbr_pos, cfg):
    """Returns (u, feasible)."""
    v_max = cfg["v_max"]
    rows, lo, hi = [], [], []
    if h_obs is not None and np.isfinite(h_obs):
        rows.append([grad_h_obs[0], grad_h_obs[1], 0.0])
        lo.append(-cfg["k_obs"] * h_obs)
        hi.append(np.inf)
    D = 2 * cfg["agent_radius"] + cfg["agent_margin"]
    for q in nbr_pos:
        d = p - q
        h = d @ d - D ** 2
        rows.append([2 * d[0], 2 * d[1], 0.0])
        lo.append(-0.5 * cfg["k_agent"] * h)
        hi.append(np.inf)
    e = p - target
    rows.append([2 * e[0], 2 * e[1], -1.0])
    lo.append(-np.inf)
    hi.append(-cfg["eps_clf"] * (e @ e))
    for n in _BOX_N:
        rows.append([n[0], n[1], 0.0])
        lo.append(-np.inf)
        hi.append(v_max)  # outer polygon; the result is clipped to |u| <= v_max below
    A = sparse.csc_matrix(np.array(rows))
    P = sparse.csc_matrix(np.diag([2.0, 2.0, 2.0 * cfg["xi"]]))
    q = np.zeros(3)
    solver = osqp.OSQP()
    solver.setup(P, q, A, np.array(lo), np.array(hi), verbose=False, eps_abs=1e-6, eps_rel=1e-6,
                 max_iter=4000, polishing=True)
    res = solver.solve()
    status = res.info.status_val
    if status not in (1, 2):  # 1 solved, 2 solved inaccurate
        return np.zeros(2), False
    u = res.x[:2]
    n = np.linalg.norm(u)
    if n > v_max:
        u = u * v_max / n
    return u, True
