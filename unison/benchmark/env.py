"""2D world: obstacles, LiDAR ray casting, collision checks, task generation, shortest paths.

Obstacles are axis-aligned rectangles and circles. Agents are disks with
single-integrator dynamics (handled in sim.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box


@dataclass
class World:
    width: float
    height: float
    # rects: (n, 4) array of [xmin, ymin, xmax, ymax]; circles: (m, 3) array of [cx, cy, R]
    rects: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    circles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    # ---------------------------------------------------------------- geometry
    def dist_to_obstacles(self, p: np.ndarray) -> np.ndarray:
        """Signed-ish distance (>=0 outside) from points p (k,2) to the nearest obstacle surface.
        Inside an obstacle the value is 0 for rects and negative for circles; we only use it to
        test `< r`, so that is sufficient."""
        p = np.atleast_2d(p)
        d = np.full(len(p), np.inf)
        if len(self.rects):
            r = self.rects
            dx = np.maximum(np.maximum(r[None, :, 0] - p[:, None, 0], 0.0), p[:, None, 0] - r[None, :, 2])
            dy = np.maximum(np.maximum(r[None, :, 1] - p[:, None, 1], 0.0), p[:, None, 1] - r[None, :, 3])
            d = np.minimum(d, np.sqrt(dx ** 2 + dy ** 2).min(axis=1))
        if len(self.circles):
            c = self.circles
            dc = np.linalg.norm(p[:, None, :] - c[None, :, :2], axis=2) - c[None, :, 2]
            d = np.minimum(d, dc.min(axis=1))
        return d

    def lidar(self, p: np.ndarray, angles: np.ndarray, d_max: float) -> np.ndarray:
        """Distances along each ray from p (2,), clipped to d_max. Returns (L,)."""
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (L,2)
        t = np.full(len(angles), d_max)
        if len(self.circles):
            c = self.circles
            oc = p[None, :] - c[:, :2]  # (m,2)
            b = dirs @ oc.T  # (L,m)
            cc = (oc ** 2).sum(1) - c[:, 2] ** 2  # (m,)
            disc = b ** 2 - cc[None, :]
            with np.errstate(invalid="ignore"):
                sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
                t1 = -b - sq
                t2 = -b + sq
            # if inside the circle (cc<0) the hit is t2, otherwise t1
            th = np.where(cc[None, :] < 0, t2, t1)
            th = np.where((disc >= 0) & (th >= 0), th, np.inf)
            t = np.minimum(t, th.min(axis=1))
        if len(self.rects):
            r = self.rects
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / dirs  # (L,2)
                tx1 = (r[None, :, 0] - p[0]) * inv[:, None, 0]
                tx2 = (r[None, :, 2] - p[0]) * inv[:, None, 0]
                ty1 = (r[None, :, 1] - p[1]) * inv[:, None, 1]
                ty2 = (r[None, :, 3] - p[1]) * inv[:, None, 1]
            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            hit = (tmax >= np.maximum(tmin, 0.0))
            th = np.where(tmin >= 0, tmin, tmax)  # inside the box -> exit distance
            th = np.where(hit, th, np.inf)
            t = np.minimum(t, th.min(axis=1))
        return np.minimum(t, d_max)

    # ---------------------------------------------------------------- shapely
    def shapes(self, inflate: float = 0.0, quad_segs: int = 8):
        geoms = [box(*r).buffer(inflate, quad_segs=quad_segs) if inflate > 0 else box(*r) for r in self.rects]
        geoms += [Point(c[0], c[1]).buffer(c[2] + inflate, quad_segs=quad_segs) for c in self.circles]
        return geoms

    def shortest_path_length(self, s: np.ndarray, g: np.ndarray, radius: float) -> float:
        """Shortest collision-free path for a disk of `radius` via a visibility graph over the
        inflated obstacles (polygonal approximation). Returns inf if no path exists."""
        blocked = shapely.union_all(self.shapes(radius))
        seg = LineString([s, g])
        if not seg.intersects(blocked):
            return float(np.linalg.norm(g - s))
        nodes = [np.asarray(s, float), np.asarray(g, float)]
        for poly in self.shapes(radius + 0.01, quad_segs=4):
            xy = np.asarray(poly.exterior.coords)[:-1]
            nodes.extend(list(xy))
        nodes = np.array(nodes)
        # drop nodes that lie inside the blocked region (overlapping obstacles) or outside the map
        ok = ~shapely.contains(blocked, shapely.points(nodes))
        ok[:2] = True
        idx = np.nonzero(ok)[0]
        nodes = nodes[idx]
        n = len(nodes)
        ii, jj = np.triu_indices(n, k=1)
        lines = shapely.linestrings(np.stack([nodes[ii], nodes[jj]], axis=1))
        vis = ~shapely.intersects(lines, blocked)
        D = np.full((n, n), np.inf)
        w = np.linalg.norm(nodes[ii] - nodes[jj], axis=1)
        D[ii[vis], jj[vis]] = w[vis]
        D[jj[vis], ii[vis]] = w[vis]
        # Dijkstra (dense)
        dist = np.full(n, np.inf)
        dist[0] = 0.0
        done = np.zeros(n, bool)
        for _ in range(n):
            u = np.argmin(np.where(done, np.inf, dist))
            if not np.isfinite(dist[u]):
                break
            if u == 1:
                break
            done[u] = True
            dist = np.minimum(dist, dist[u] + D[u])
        return float(dist[1])


# -------------------------------------------------------------------- generation

def generate_world(rng: np.random.Generator, cfg: dict) -> World:
    W, H = cfg["width"], cfg["height"]
    n_obs = cfg["n_obstacles"]
    gap = cfg["obstacle_gap"]
    m = cfg["obstacle_margin"]
    rects, circles = [], []
    placed = []  # shapely geoms for clearance checks
    tries = 0
    while len(placed) < n_obs:
        tries += 1
        if tries > 10000:
            raise RuntimeError("could not place obstacles")
        if rng.random() < cfg["p_rect"]:
            w = rng.uniform(*cfg["rect_side"])
            h = rng.uniform(*cfg["rect_side"])
            cx = rng.uniform(m + w / 2, W - m - w / 2)
            cy = rng.uniform(m + h / 2, H - m - h / 2)
            geom = box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            item = ("r", [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        else:
            R = rng.uniform(*cfg["circle_radius"])
            cx = rng.uniform(m + R, W - m - R)
            cy = rng.uniform(m + R, H - m - R)
            geom = Point(cx, cy).buffer(R)
            item = ("c", [cx, cy, R])
        if any(geom.distance(g) < gap for g in placed):
            continue
        placed.append(geom)
        (rects if item[0] == "r" else circles).append(item[1])
    return World(W, H, np.array(rects).reshape(-1, 4), np.array(circles).reshape(-1, 3))


def sample_task(rng: np.random.Generator, world: World, n_agents: int, cfg: dict, agent_radius: float):
    """Random start and goal positions: collision-free, separated, and connected."""
    W, H = world.width, world.height
    m = cfg["border_margin"]
    clear = agent_radius + cfg["obstacle_clearance"]
    sep = cfg["min_separation"]

    def sample_set(band=None):
        pts = []
        tries = 0
        while len(pts) < n_agents:
            tries += 1
            if tries > 20000:
                raise RuntimeError("could not sample positions")
            if band is None:
                q = np.array([rng.uniform(m, W - m), rng.uniform(m, H - m)])
            else:
                q = np.array([rng.uniform(m, W - m), rng.uniform(*band)])
            if world.dist_to_obstacles(q)[0] < clear:
                continue
            if any(np.linalg.norm(q - o) < sep for o in pts):
                continue
            pts.append(q)
        return np.array(pts)

    layout = cfg.get("layout", "random")
    for _ in range(200):
        if layout == "random":
            S, G = sample_set(), sample_set()
        elif layout == "top_bottom":
            S = sample_set((H - 1.0, H - m))
            G = sample_set((m, 1.0))
        else:
            raise ValueError(layout)
        L = np.array([world.shortest_path_length(S[i], G[i], agent_radius) for i in range(n_agents)])
        if np.all(np.isfinite(L)):
            return S, G, L
    raise RuntimeError("no connected task found")
