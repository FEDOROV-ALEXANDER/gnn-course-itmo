"""GNN для ДЗ2: граф каждого среза строится только по history.csv с day < cutoff_day.

Оценка пары зависит лишь от графа истории и самих src/dst — не от других кандидатов батча.
"""
import warnings
warnings.filterwarnings("ignore")
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv

import lib

DEVICE = torch.device("cpu")


@lru_cache(maxsize=None)
def graph(c):
    """Вершины — все пользователи; рёбра — уникальные пары src→dst из истории до c; признаки вершин — активность и SVD."""
    p = lib.past(c)
    N = lib.N
    feats = []
    for w in (7, 30, 90, 365, 100000):
        win = p[p.day >= c - w]
        feats += [np.bincount(win.src, minlength=N), np.bincount(win.dst, minlength=N),
                  win.groupby("src").dst.nunique().reindex(range(N), fill_value=0).to_numpy(),
                  win.groupby("dst").src.nunique().reindex(range(N), fill_value=0).to_numpy()]
    X = np.log1p(np.stack(feats, 1).astype(np.float32))
    last_out = (c - p.groupby("src").day.max().reindex(range(N))).fillna(3000).to_numpy()
    last_in = (c - p.groupby("dst").day.max().reindex(range(N))).fillna(3000).to_numpy()
    X = np.concatenate([X, np.log1p(np.stack([last_out, last_in], 1)).astype(np.float32)], 1)
    U, S, V = lib.svd(c, "logA", 32)                      # тот же SVD, что в признаках бустинга
    X = np.concatenate([X, (U * np.sqrt(S)).astype(np.float32), (V * np.sqrt(S)).astype(np.float32)], 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    pairs = p.groupby(["src", "dst"]).agg(n=("day", "size"), last=("day", "max")).reset_index()
    ei = torch.tensor(np.stack([pairs.src, pairs.dst]), dtype=torch.long)
    ea = torch.tensor(np.stack([np.log1p(pairs.n), np.log1p(c - pairs["last"]) / 8.0], 1), dtype=torch.float32)
    return torch.tensor(X), ei, ea


class Encoder(nn.Module):
    """Два слоя; на каждом — отдельные свёртки по входящим и исходящим рёбрам (роли «отвечает» и «получает ответы»)."""

    def __init__(self, d_in, d, kind="gat", heads=4):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        def conv():
            if kind == "gat":
                return GATv2Conv(d, d // heads, heads=heads, edge_dim=2, add_self_loops=False)
            return SAGEConv(d, d)
        self.fwd = nn.ModuleList([conv(), conv()])
        self.bwd = nn.ModuleList([conv(), conv()])
        self.norm = nn.ModuleList([nn.LayerNorm(d), nn.LayerNorm(d)])
        self.kind = kind

    def forward(self, x, ei, ea):
        h = F.relu(self.inp(x))
        rev = ei.flip(0)
        for f, b, n in zip(self.fwd, self.bwd, self.norm):
            if self.kind == "gat":
                m = f(h, ei, ea) + b(h, rev, ea)
            else:
                m = f(h, ei) + b(h, rev)
            h = n(h + F.relu(m))                          # residual + LayerNorm (не BatchNorm: не зависит от батча)
        return h


class LinkModel(nn.Module):
    def __init__(self, d_in, d=64, kind="gat"):
        super().__init__()
        self.enc = Encoder(d_in, d, kind)
        self.dec = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2 * d, 1))

    def score(self, h, src, dst):
        hu, hv = h[src], h[dst]
        return self.dec(torch.cat([hu, hv, hu * hv, (hu - hv).abs()], 1)).squeeze(1)


def train_gnn(slices, kind="gat", epochs=60, d=64, lr=3e-3, seed=0, val=None, verbose=False):
    """slices: список (cutoff, DataFrame пар с target). Каждая эпоха проходит по всем срезам полным графом."""
    torch.manual_seed(seed); np.random.seed(seed)
    d_in = graph(slices[0][0])[0].shape[1]
    model = LinkModel(d_in, d, kind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    from sklearn.metrics import roc_auc_score
    hist = []
    for ep in range(epochs):
        model.train()
        for c, q in slices:
            x, ei, ea = graph(c)
            h = model.enc(x, ei, ea)
            src, dst = torch.tensor(q.src.values), torch.tensor(q.dst.values)
            loss = F.binary_cross_entropy_with_logits(model.score(h, src, dst), torch.tensor(q.target.values, dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None and (ep + 1) % 10 == 0:
            a = roc_auc_score(val.target, score_pairs(model, val))
            hist.append((ep + 1, a))
            if verbose:
                print(f"  эпоха {ep+1}: val ROC-AUC {a:.4f}", flush=True)
    return model, hist


@torch.no_grad()
def score_pairs(model, q):
    """Оценка пар; граф каждого среза — только из истории, кандидаты на него не влияют."""
    model.eval()
    out = pd.Series(0.0, index=q.index)
    for c, g in q.groupby("cutoff_day", sort=False):
        x, ei, ea = graph(c)
        h = model.enc(x, ei, ea)
        out.loc[g.index] = torch.sigmoid(model.score(h, torch.tensor(g.src.values), torch.tensor(g.dst.values))).numpy()
    return out.to_numpy()
