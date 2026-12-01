"""RTAA* (Real-Time Adaptive A*, Koenig & Likhachev, AAMAS 2006) as a waypoint generator for the CBF-CLF-QP.

One planner per agent (each agent has its own goal, hence its own heuristic table H).
Every `every` control steps:
  1. A* from the agent's cell with at most `n_expand` expansions on an 8-connected grid,
     where a cell is BLOCKED only if the map says it is occupied (free-space assumption: unknown = free).
     Other agents are NOT obstacles for the planner (the CBF handles them), so H never learns
     from temporary agent blockages.
  2. s* = the OPEN cell with minimal g + H (or the goal cell if it was expanded).
  3. RTAA* update for every CLOSED cell s:  H(s) <- g(s*) + H(s*) - g(s).
  4. Waypoint = the cell on the path to s* about `lookahead` metres ahead; the QP steers to it.
H is initialised with the Euclidean distance to the goal (consistent), so the RTAA* completeness result
for finite static graphs applies to the obstacle part of the problem.
"""
from __future__ import annotations

import heapq
import numpy as np

SQ2 = np.sqrt(2.0)
NB8 = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]


class RTAAStar:
    def __init__(self, width, height, goal, res=0.1, n_expand=300, lookahead=0.6, window=1.6, agent_r=0.1):
        self.res = res
        self.nx, self.ny = int(round(width / res)), int(round(height / res))
        self.goal = np.asarray(goal, float)
        self.gc = self.cell(goal)
        xs = (np.arange(self.nx) + 0.5) * res; ys = (np.arange(self.ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.centres = np.stack([X, Y], -1)                              # (nx, ny, 2)
        self.H = np.hypot(X - self.goal[0], Y - self.goal[1]) / res      # heuristic in cell units
        self.blocked = np.zeros((self.nx, self.ny), bool)                # persistent memory of blocked cells
        self.n_expand, self.look, self.window = n_expand, lookahead, window
        # border cells (closer than the agent radius to the walls) are not traversable
        m = int(np.ceil(agent_r / res))
        self.border = np.zeros_like(self.blocked); self.border[:m] = self.border[-m:] = True
        self.border[:, :m] = self.border[:, -m:] = True

    def cell(self, p):
        return (int(np.clip(p[0] / self.res, 0, self.nx - 1)), int(np.clip(p[1] / self.res, 0, self.ny - 1)))

    def sense(self, p, occupied_fn):
        """Refresh blocked flags for cells within `window` of p using the map (occupied_fn: (N,2)->bool)."""
        c = self.cell(p); k = int(np.ceil(self.window / self.res))
        x0, x1 = max(c[0] - k, 0), min(c[0] + k + 1, self.nx); y0, y1 = max(c[1] - k, 0), min(c[1] + k + 1, self.ny)
        sub = self.centres[x0:x1, y0:y1].reshape(-1, 2)
        near = np.linalg.norm(sub - p, axis=1) <= self.window
        occ = np.zeros(len(sub), bool)
        if near.any():
            occ[near] = occupied_fn(sub[near])
        blk = self.blocked[x0:x1, y0:y1].reshape(-1)
        blk[near] = occ[near]                                            # cells in view are overwritten (map may change)
        self.blocked[x0:x1, y0:y1] = blk.reshape(x1 - x0, y1 - y0)

    def plan(self, p):
        """One RTAA* episode; returns a waypoint (metres)."""
        s0 = self.cell(p)
        if s0 == self.gc:
            return self.goal.copy()
        g = {s0: 0.0}; parent = {s0: None}; closed = []
        openh = [(self.H[s0], 0.0, s0)]; in_closed = set(); expanded = 0; goal_found = False
        while openh and expanded < self.n_expand:
            f, gs, s = heapq.heappop(openh)
            if s in in_closed or gs > g.get(s, np.inf) + 1e-12:
                continue
            if s == self.gc:
                goal_found = True; heapq.heappush(openh, (f, gs, s)); break
            in_closed.add(s); closed.append(s); expanded += 1
            for dx, dy, c in NB8:
                t = (s[0] + dx, s[1] + dy)
                if not (0 <= t[0] < self.nx and 0 <= t[1] < self.ny) or t in in_closed:
                    continue
                if (self.blocked[t] or self.border[t]) and t != self.gc:
                    continue
                if dx and dy and (self.blocked[s[0] + dx, s[1]] or self.blocked[s[0], s[1] + dy]):
                    continue                                             # no corner cutting
                ng = gs + c
                if ng < g.get(t, np.inf):
                    g[t] = ng; parent[t] = s; heapq.heappush(openh, (ng + self.H[t], ng, t))
        # best OPEN state s*
        best = None
        while openh:
            f, gs, s = heapq.heappop(openh)
            if s not in in_closed and gs <= g.get(s, np.inf) + 1e-12:
                best = (f, s); break
        if best is None:                                                 # nothing reachable: stay (CBF keeps it safe)
            return p.copy()
        f_star, s_star = best
        for s in closed:                                                 # RTAA* heuristic update
            self.H[s] = max(self.H[s], f_star - g[s])
        path = [s_star]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path = path[::-1]                                                # s0 ... s*
        if goal_found and s_star == self.gc:
            pass
        steps = max(1, int(round(self.look / self.res)))
        wp = path[min(steps, len(path) - 1)]
        return self.goal.copy() if wp == self.gc else self.centres[wp].copy()
