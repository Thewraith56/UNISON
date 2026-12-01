"""Online SVM-based control barrier function (paper Sec. 4.1, eqs. 6-7).

LiDAR endpoints are labelled +1 (laser hit an obstacle) or -1 (no hit within range).
An RBF-kernel SVM is fit to them; its decision function f(z) is positive on the obstacle
side, so the safety function used in the CBF is h(z) = -f(z)  (h > 0  <=>  safe).
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.svm import SVC


def lidar_samples(p: np.ndarray, dists: np.ndarray, angles: np.ndarray, d_max: float, cfg: dict):
    """Turn one LiDAR scan taken at position p into labelled training points.

    Returns (Z, y): Z (k,2) points in world coordinates, y (k,) in {+1, -1}.
    """
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    hit = dists < d_max - 1e-9
    # endpoint of every laser (paper: z_l), labelled by whether it hit something
    hit_shift = cfg.get("hit_shift", 0.0)  # move hit points toward the agent (accounts for its radius)
    d_end = np.where(hit, np.maximum(dists - hit_shift, 0.0), dists)
    Z = [p[None, :] + d_end[:, None] * dirs]
    y = [np.where(hit, 1, -1)]
    # optional extra free-space points: on each hit ray, `free_before_hit` metres before the hit
    fb = cfg.get("free_before_hit", None)
    if fb is not None:
        keep = hit & (dists - fb > 0.0)  # only when the free point lies between agent and hit
        dd = dists[keep] - fb
        Z.append(p[None, :] + dd[:, None] * dirs[keep])
        y.append(-np.ones(keep.sum(), int))
    if cfg.get("own_position_free", False):
        Z.append(p[None, :])
        y.append(np.array([-1]))
    return np.concatenate(Z), np.concatenate(y)


class SVMBarrier:
    """h(p) = -(sum_l dual_l K(sv_l, p) + b) with K(a,b) = exp(-gamma |a-b|^2)."""

    def __init__(self, C: float, gamma: float):
        self.C = C
        self.gamma = gamma
        self.sv = None
        self.coef = None
        self.b = 0.0
        self.trivial = None  # +inf if no obstacle points (everything safe), -inf if no free points
        self.fit_time = 0.0

    def fit(self, Z: np.ndarray, y: np.ndarray):
        t0 = time.perf_counter()
        if np.all(y == -1):
            self.trivial = np.inf
        elif np.all(y == 1):
            self.trivial = -np.inf
        else:
            self.trivial = None
            clf = SVC(C=self.C, kernel="rbf", gamma=self.gamma, tol=1e-3, cache_size=50)
            clf.fit(Z, y)
            self.sv = clf.support_vectors_
            self.coef = clf.dual_coef_[0]  # = y_l * beta_l
            self.b = float(clf.intercept_[0])
        self.fit_time = time.perf_counter() - t0
        return self

    def value_and_grad(self, p: np.ndarray):
        if self.trivial is not None:
            return self.trivial, np.zeros(2)
        diff = p[None, :] - self.sv  # (k,2)
        K = np.exp(-self.gamma * (diff ** 2).sum(1))
        f = float(self.coef @ K + self.b)
        grad_f = -2.0 * self.gamma * (self.coef * K) @ diff
        return -f, -grad_f

    def value(self, P: np.ndarray) -> np.ndarray:
        P = np.atleast_2d(P)
        if self.trivial is not None:
            return np.full(len(P), self.trivial)
        d2 = ((P[:, None, :] - self.sv[None, :, :]) ** 2).sum(2)
        return -(np.exp(-self.gamma * d2) @ self.coef + self.b)
