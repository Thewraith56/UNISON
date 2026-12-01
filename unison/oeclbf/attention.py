"""Neighbour-importance (attention) mechanisms used to pick whose LiDAR readings train the SVM.

* GAT (paper Sec. 4.2, App. C.1): one graph-attention layer, eqs. (11)-(13), trained by imitation
  of the expert controller that uses all neighbours. Attention is a softmax over the neighbourhood
  N_i including the agent itself (the GAT self-loop), so w_ii + sum_j w_ij = 1.
* AllNeighbours: every in-range neighbour (no attention); used by the expert and the all-neighbours run.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def node_features(P, V, G, Dists, cfg):
    """Agent state x_i = {p_i, v_i, g_i, Z_i} (paper Sec. 4.2) as a flat, normalised vector."""
    s = np.array([cfg["world"]["width"], cfg["world"]["height"]])
    vmax = cfg["agent"]["v_max"]
    dmax = cfg["lidar"]["d_max"]
    return np.concatenate([P / s, V / vmax, G / s, (G - P) / s, Dists / dmax], axis=1).astype(np.float32)


class GAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, att_hidden: int = 64):
        super().__init__()
        self.H = nn.Linear(in_dim, hidden, bias=False)                     # eq. (11): H x
        self.att = nn.Sequential(nn.Linear(2 * hidden, att_hidden), nn.LeakyReLU(0.2),
                                 nn.Linear(att_hidden, 1))                 # a(Hx_i, Hx_j)
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def attention(self, X, A):
        """X (B,N,F), A (B,N,N) bool adjacency incl. self loops -> W (B,N,N), HX."""
        HX = self.H(X)
        Hd = HX.shape[-1]
        # a([Hx_i, Hx_j]) with a = Linear -> LeakyReLU -> Linear. The first linear layer acting on the
        # concatenation equals W_a Hx_i + W_b Hx_j + bias, computed per node and broadcast (same maths,
        # far cheaper than materialising all N x N concatenations).
        lin1, act, lin2 = self.att
        zi = HX @ lin1.weight[:, :Hd].T + lin1.bias
        zj = HX @ lin1.weight[:, Hd:].T
        e = lin2(act(zi.unsqueeze(2) + zj.unsqueeze(1))).squeeze(-1)       # e_ij
        e = e.masked_fill(~A, float("-inf"))
        W = torch.softmax(e, dim=-1)                                       # eq. (12)
        return W, HX

    def forward(self, X, A):
        W, HX = self.attention(X, A)
        agg = torch.relu(W @ HX)                                           # eq. (13)
        return self.readout(agg), W


def adjacency(P, comm_radius):
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    return d <= comm_radius  # includes self loops (d=0)


class GATPaper(nn.Module):
    """GAT exactly as in the architecture table (paper eqs. 11-13):
         e_ij  = LeakyReLU(a^T [Theta x_i || Theta x_j])
         w_ij  = softmax over the neighbours j in N_i (no self-loop)
         m_i   = sum_j w_ij Theta x_j          (all neighbours, no threshold, in training)
         u_hat = NN(x_i, m_i)
    """

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.Theta = nn.Linear(in_dim, hidden, bias=False)
        self.a = nn.Linear(2 * hidden, 1, bias=False)
        self.leaky = nn.LeakyReLU(0.2)
        self.head = nn.Sequential(nn.Linear(in_dim + hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def attention(self, X, A):
        TX = self.Theta(X)
        Hd = TX.shape[-1]
        # a^T [Theta x_i || Theta x_j] = a_1^T Theta x_i + a_2^T Theta x_j
        si = TX @ self.a.weight[0, :Hd]
        sj = TX @ self.a.weight[0, Hd:]
        e = self.leaky(si.unsqueeze(2) + sj.unsqueeze(1))
        N = A.shape[-1]
        nb = A & ~torch.eye(N, dtype=torch.bool, device=A.device)  # neighbours only
        e = e.masked_fill(~nb, float("-inf"))
        has = nb.any(-1, keepdim=True)
        W = torch.softmax(torch.where(has, e, torch.zeros_like(e)), dim=-1)
        W = torch.where(nb, W, torch.zeros_like(W))  # agents with no neighbours get all-zero weights
        return W, TX

    def forward(self, X, A):
        W, TX = self.attention(X, A)
        m = W @ TX
        return self.head(torch.cat([X, m], dim=-1)), W


def build_gat(arch: str, in_dim: int, hidden: int):
    return GATPaper(in_dim, hidden) if arch == "paper_table" else GAT(in_dim, hidden)


class GATAttention:
    name = "gat"

    def __init__(self, model: GAT, cfg, normalize="with_self"):
        self.model = model.eval()
        self.cfg = cfg
        self.normalize = normalize  # with_self: eq. 12 incl. self-loop; neighbours_only: self-loop removed

    @torch.no_grad()
    def weights(self, P, V, G, Dists, A, endpoints=None):
        X = torch.from_numpy(node_features(P, V, G, Dists, self.cfg))[None]
        W, _ = self.model.attention(X, torch.from_numpy(A)[None])
        W = W[0].numpy()
        if self.normalize == "neighbours_only":
            # w_ij / (1 - w_ii): the same softmax restricted to the neighbours
            n = len(W)
            off = W * (1 - np.eye(n))
            s = off.sum(1, keepdims=True)
            W = np.divide(off, s, out=np.zeros_like(off), where=s > 0)
        return W


class AllNeighbours:
    """gamma = 0 everywhere: the expert used for imitation learning."""
    name = "all"

    def weights(self, P, V, G, Dists, A, endpoints=None):
        n = len(P)
        return (A & ~np.eye(n, dtype=bool)).astype(float)


def make_attention(name, cfg, gat_path):
    """'gat': OE-CLBF's trained graph attention network; 'all': every in-range neighbour (no attention)."""
    if name == "gat":
        torch.set_num_threads(1)
        m = build_gat(cfg["gat"].get("arch", "legacy"), 58, cfg["gat"]["hidden"])
        m.load_state_dict(torch.load(gat_path, map_location="cpu"))
        return GATAttention(m, cfg, cfg["attention"].get("normalize", "with_self"))
    return AllNeighbours()
