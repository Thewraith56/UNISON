from unison.paths import CONFIG, FROZEN, GAT, EXPERT, RAW, TABLES, EXTRA, DEV, run_path
import numpy as np
from unison.benchmark.env import World
from unison.oeclbf.svm_cbf import SVMBarrier, lidar_samples
from unison.benchmark.qp import solve_cbf_clf_qp


def world():
    return World(8, 6, rects=np.array([[3.0, 2.0, 4.0, 3.0]]), circles=np.array([[6.0, 3.0, 0.5]]))


def test_lidar_hits_rect_and_circle():
    w = world()
    ang = np.array([0.0, np.pi, np.pi / 2])
    d = w.lidar(np.array([2.0, 2.5]), ang, 1.5)
    assert abs(d[0] - 1.0) < 1e-9          # rect face at x=3
    assert d[1] == 1.5 and d[2] == 1.5     # nothing behind / above
    d = w.lidar(np.array([4.8, 3.0]), np.array([0.0]), 1.5)
    assert abs(d[0] - 0.7) < 1e-9          # circle at x=5.5


def test_distance_to_obstacles():
    w = world()
    assert abs(w.dist_to_obstacles(np.array([2.5, 2.5]))[0] - 0.5) < 1e-9
    assert abs(w.dist_to_obstacles(np.array([6.0, 4.0]))[0] - 0.5) < 1e-9


def test_svm_gradient_matches_finite_difference():
    w = world()
    ang = 2 * np.pi * np.arange(50) / 50
    p = np.array([2.3, 2.5])
    Z, y = lidar_samples(p, w.lidar(p, ang, 1.5), ang, 1.5, dict(hit_shift=0.1, free_before_hit=0.3))
    b = SVMBarrier(10.0, 4.0).fit(Z, y)
    q = np.array([2.5, 2.6])
    h, g = b.value_and_grad(q)
    eps = 1e-6
    fd = np.array([(b.value(q + eps * e)[0] - b.value(q - eps * e)[0]) / (2 * eps) for e in np.eye(2)])
    assert np.allclose(g, fd, atol=1e-4)
    assert abs(h - b.value(q)[0]) < 1e-9
    # the agent's position is classified safe, a point inside the rectangle unsafe
    assert b.value(p)[0] > 0 and b.value(np.array([3.2, 2.5]))[0] < 0


def test_qp_respects_constraints():
    cfg = dict(v_max=0.5, k_obs=1.0, k_agent=1.0, agent_radius=0.1, agent_margin=0.05, eps_clf=10.0, xi=1.0)
    p = np.zeros(2)
    gh = np.array([-1.0, 0.0])
    u, ok = solve_cbf_clf_qp(p, np.array([3.0, 0.0]), 0.1, gh, [np.array([0.4, 0.0])], cfg)
    assert ok
    assert gh @ u + 0.1 >= -1e-5
    d = p - np.array([0.4, 0.0])
    assert 2 * d @ u + 0.5 * (d @ d - 0.25 ** 2) >= -1e-5
    assert np.linalg.norm(u) <= 0.5 + 1e-9


def test_shortest_path():
    w = world()
    assert abs(w.shortest_path_length(np.array([0.5, 0.5]), np.array([0.5, 5.0]), 0.1) - 4.5) < 1e-9
    L = w.shortest_path_length(np.array([2.0, 2.5]), np.array([5.0, 2.5]), 0.1)
    assert 3.0 < L < 3.6
