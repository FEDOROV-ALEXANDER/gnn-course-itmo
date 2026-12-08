"""Признак syn_score: модель, обученная на синтетических срезах из истории, оценивает пару.

Для среза с cutoff C модель учится на n последних синтетических срезах c = C-30, C-60, ...,
у которых окно [c, c+30) целиком закончилось до C. Всё — только из history.csv; кандидаты батча не участвуют.
"""
import warnings; warnings.filterwarnings("ignore")
import os, pickle
from functools import lru_cache
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
import lib, synth
from exp_synth import feats

def syn_slice(c):
    path = f"cache/syn_{c}.pkl"
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    s = synth.make_slice(c); out = (feats(s), s.target.to_numpy())
    lib.mats.cache_clear(); lib.svd.cache_clear(); lib.co_svd.cache_clear()
    pickle.dump(out, open(path, "wb")); return out

@lru_cache(maxsize=None)
def syn_model(C, n=20, seed=0):
    parts = [syn_slice(C - 30 * k) for k in range(1, n + 1)]
    X = pd.concat([p[0] for p in parts], ignore_index=True); y = np.concatenate([p[1] for p in parts])
    return HGB(max_iter=800, learning_rate=0.05, l2_regularization=1.0, random_state=seed).fit(X, y)

def f_synscore(q, X=None, n=20):
    """X — уже посчитанные признаки feats(q) (если есть), чтобы не считать дважды."""
    X = feats(q) if X is None else X
    out = pd.Series(0.0, index=q.index)
    for C, g in q.groupby("cutoff_day", sort=False):
        out.loc[g.index] = syn_model(C, n).predict_proba(X.loc[g.index])[:, 1]
    return out.to_frame("syn_score")
