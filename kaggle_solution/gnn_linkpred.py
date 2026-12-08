"""GNN-эксперимент: GraphSAGE + MLP-декодер для link prediction.

Leakage-safe: для каждого cutoff_day граф и признаки вершин строятся
строго из history.day < cutoff. Обучение на трёх ранних срезах (train.csv),
валидация на срезе 2286 (validation.csv), финальный скор — 2316 (test.csv).
По правилам ДЗ победа GNN не обязательна — нужно корректное сравнение.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
if not (DATA / "history.csv").exists():
    DATA = ROOT / "data" / "kaggle"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAU = 30.0


def snapshot(history, cutoff, n_nodes):
    """edge_index (оба направления) + 10 log-признаков вершин из прошлого."""
    past = history[history.day < cutoff]
    src, dst, day = past.src.to_numpy(), past.dst.to_numpy(), past.day.to_numpy()
    edge_index = torch.tensor(np.stack([np.r_[src, dst], np.r_[dst, src]]),
                              dtype=torch.long)
    x = np.zeros((n_nodes, 10), dtype=np.float32)
    out_cnt = np.bincount(src, minlength=n_nodes)
    in_cnt = np.bincount(dst, minlength=n_nodes)
    w30 = day >= cutoff - 30
    out_w30 = np.bincount(src[w30], minlength=n_nodes)
    in_w30 = np.bincount(dst[w30], minlength=n_nodes)
    w_dec = np.exp(-(cutoff - 1 - day) / TAU)
    dec_out = np.bincount(src, weights=w_dec, minlength=n_nodes)
    dec_in = np.bincount(dst, weights=w_dec, minlength=n_nodes)
    last_out = np.full(n_nodes, -10_000)
    last_in = np.full(n_nodes, -10_000)
    np.maximum.at(last_out, src, day)
    np.maximum.at(last_in, dst, day)
    x[:, 0] = np.log1p(out_cnt)
    x[:, 1] = np.log1p(in_cnt)
    x[:, 2] = np.log1p(out_w30)
    x[:, 3] = np.log1p(in_w30)
    x[:, 4] = dec_out
    x[:, 5] = dec_in
    x[:, 6] = np.log1p(np.where(last_out > -10_000, cutoff - last_out, 3650))
    x[:, 7] = np.log1p(np.where(last_in > -10_000, cutoff - last_in, 3650))
    # уникальные партнёры
    x[:, 8] = np.log1p(np.array(pd.Series(dst).groupby(src).nunique().reindex(range(n_nodes), fill_value=0)))
    x[:, 9] = np.log1p(np.array(pd.Series(src).groupby(dst).nunique().reindex(range(n_nodes), fill_value=0)))
    return edge_index, torch.tensor(x)


class SAGELink(nn.Module):
    def __init__(self, in_dim, hid=128):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hid)
        self.c2 = SAGEConv(hid, hid)
        self.dec = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def encode(self, x, ei):
        h = torch.relu(self.c1(x, ei))
        return self.c2(h, ei)

    def score(self, z, u, v):
        return self.dec(torch.cat([z[u] * z[v], (z[u] - z[v]).abs()], dim=1)).squeeze(-1)


def main(seeds=(42, 43, 44, 45, 46), epochs=80):
    history = pd.read_csv(DATA / "history.csv")
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")
    n = int(max(history.src.max(), history.dst.max(),
                train.src.max(), train.dst.max(),
                val.src.max(), val.dst.max(),
                test.src.max(), test.dst.max())) + 1

    snaps = {}
    for cutoff in sorted(set(train.cutoff_day) | {2286, 2316}):
        t0 = time.time()
        ei, x = snapshot(history, cutoff, n)
        snaps[cutoff] = (ei.to(device), x.to(device))
        print(f"[snapshot] cutoff={cutoff}: {time.time()-t0:.0f}s", flush=True)

    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = SAGELink(10).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
        lossf = nn.BCEWithLogitsLoss()
        for epoch in range(1, epochs + 1):
            model.train()
            tot = 0.0
            for cutoff, q in train.groupby("cutoff_day"):
                ei, x = snaps[cutoff]
                z = model.encode(x, ei)
                logits = model.score(z, torch.tensor(q.src.to_numpy(), device=device),
                                     torch.tensor(q.dst.to_numpy(), device=device))
                loss = lossf(logits, torch.tensor(q.target.to_numpy(),
                                                  dtype=torch.float, device=device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            if epoch % 10 == 0:
                print(f"  seed {seed} epoch {epoch}: loss {tot:.3f}", flush=True)
        model.eval()
        with torch.no_grad():
            ei, x = snaps[2286]
            z = model.encode(x, ei)
            pv = model.score(z, torch.tensor(val.src.to_numpy(), device=device),
                             torch.tensor(val.dst.to_numpy(), device=device))
            auc = roc_auc_score(val.target, pv.cpu().numpy())
        results.append(auc)
        print(f"seed {seed}: validation ROC-AUC = {auc:.6f}", flush=True)
    print(f"\nGNN mean={np.mean(results):.6f} std={np.std(results):.6f}")


if __name__ == "__main__":
    main()
