"""Матричные эмбеддинги вершин (truncated SVD нормализованной матрицы смежности)
по снапшоту графа на каждый cutoff_day.

Для каждого среза строим граф строго из history.day < cutoff (без утечек),
считаем SVD симметрично нормализованной неориентированной смежности
и добавляем парные признаки: dot, cosine, L2.
Результат: cache/features_v2.pkl = features_all + 3 колонки эмбеддингов.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
if not (DATA / "history.csv").exists():
    DATA = ROOT / "data" / "kaggle"
CACHE = ROOT / "kaggle_solution" / "cache"

EMB_FEATURES = ["svd_dot", "svd_cos", "svd_l2"]


def build_embeddings(history, pairs, dim=64):
    out = pd.DataFrame(index=pairs.index, columns=EMB_FEATURES, dtype=float)
    n = int(max(history.src.max(), history.dst.max(),
                pairs.src.max(), pairs.dst.max())) + 1
    for cutoff, query in pairs.groupby("cutoff_day", sort=False):
        t0 = time.time()
        past = history[history.day < cutoff]
        a = sparse.coo_matrix(
            (np.ones(2 * len(past)),
             (np.r_[past.src, past.dst], np.r_[past.dst, past.src])),
            shape=(n, n)).tocsr()
        a.data[:] = 1.0
        deg = np.asarray(a.sum(axis=1)).ravel()
        dinv = sparse.diags(1.0 / np.sqrt(np.maximum(deg, 1e-9)))
        norm = (dinv @ a @ dinv).tocsc()
        k = min(dim, n - 2)
        U, S, _ = svds(norm, k=k)
        z = U * np.sqrt(S)                     # эмбеддинг = U·sqrt(Σ)
        u = z[query.src.to_numpy()]
        v = z[query.dst.to_numpy()]
        dot = (u * v).sum(1)
        cos = dot / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
        l2 = np.linalg.norm(u - v, axis=1)
        out.loc[query.index] = np.column_stack([dot, cos, l2])
        print(f"[svd] cutoff={cutoff}: {len(query)} пар, {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    history = pd.read_csv(DATA / "history.csv")
    base = pd.read_pickle(CACHE / "features_all.pkl")
    src_frames = [pd.read_csv(DATA / f"{name}.csv")
                  for name in ("train", "validation", "test")]
    all_pairs = pd.concat(src_frames)
    merged = base.reset_index(drop=True).merge(
        all_pairs[["id", "src", "dst", "cutoff_day"]], on="id")
    t0 = time.time()
    emb = build_embeddings(history, merged)
    v2 = pd.concat([merged.reset_index(drop=True),
                    emb.reset_index(drop=True)], axis=1)
    v2.to_pickle(CACHE / "features_v2.pkl")
    print(f"features_v2.pkl saved: {v2.shape} за {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
