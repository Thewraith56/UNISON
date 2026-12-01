"""Sensing model shared by BOTH methods for the robustness tables (paper App. E.5, Tables 7 and 8).

Update time T_u (OE-CLBF paper Table 7). The control loop runs every dt = 0.1 s, but LiDAR readings are refreshed only every
T_u seconds. All agents scan synchronously at the refresh times t_k = k * T_u; control step t uses the most recent
refresh at or before t * dt. With T_u = 0.15 the gaps alternate 2, 1, 2, 1 ... steps (mean 1.5). Between refreshes
each method keeps using its last safety function (OE-CLBF: the last trained SVM; ours: the map, which keeps
forgetting with elapsed time but receives no new data). Positions are still exchanged every step (agent CBFs).

Sensor noise beta (OE-CLBF paper Table 8). Each LiDAR reading is a point z_l = p + d_l (cos a_l, sin a_l). Noise is added on each axis:
    z~_l = z_l + n_l,   n_l ~ Uniform[-beta, beta]^2   (zero mean; symmetric version of the paper's [0, beta])
applied to beams that returned a hit. Beams with no return are not measurements (they only say "nothing within
d_max") and are left unchanged; a noisy hit is kept a hit (its range is clipped just below d_max). The noisy reading
is passed to each method as a range and a bearing (d~_l = |z~_l - p|, a~_l = atan2), so both methods' own labelling
rules are applied unchanged. Noise is drawn from a generator seeded by (episode seed, step), independent of every
other random number, so both methods see exactly the same noise sequence for the same episode.

Defaults (update_time = dt, beta = 0) return the inputs untouched, so existing results are reproduced bit-for-bit.
"""
from __future__ import annotations

import numpy as np


def refresh_mask(T, dt, update_time):
    """Boolean (T,): True at control steps where a new LiDAR scan arrives."""
    if update_time is None or update_time <= dt + 1e-12:
        return np.ones(T, bool)
    k = np.floor(np.arange(T) * dt / update_time + 1e-9).astype(int)
    m = np.ones(T, bool)
    m[1:] = k[1:] > k[:-1]
    return m


def noisy_scans(P, Dists, angles, d_max, beta, seed, t):
    """P (n,2), Dists (n,L), angles (L,) -> (D~ (n,L), A~ (n,L) or angles (L,) when beta == 0)."""
    if not beta:
        return Dists, angles
    n, L = Dists.shape
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, int(t), 7919])
    noise = rng.uniform(-beta, beta, size=(n, L, 2))
    dirs = np.stack([np.cos(angles), np.sin(angles)], 1)
    hit = Dists < d_max - 1e-9
    rel = Dists[..., None] * dirs[None] + np.where(hit[..., None], noise, 0.0)
    D = np.linalg.norm(rel, axis=2)
    A = np.where(hit, np.arctan2(rel[..., 1], rel[..., 0]), angles[None])
    D = np.where(hit, np.clip(D, 1e-6, d_max - 1e-6), Dists)
    return D, A
