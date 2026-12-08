"""Проверка преподавателя: признаки пары не должны зависеть от того, подана она одна или вместе с другими кандидатами."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lib

BLOCKS = {
    "base": lib.f_base, "time": lib.f_time, "heur": lambda q: lib.f_heur(q, kind="B"),
    "svd": lambda q: pd.concat([lib.f_svd(q, kind=k, k=32) for k in ("logA", "B", "decay365")], axis=1),
    "co": lambda q: pd.concat([lib.f_co(q, k=32, days=0), lib.f_co(q, k=32, days=730)], axis=1),
    "nodefc": lib.f_nodefc,
    "query": lib.f_query, "qgraph": lib.f_qgraph, "qcomp": lib.f_qcomp,
}

def check(fn, q, n=200, seed=0, tol=1e-6):
    """Допуск 1e-6: нейросетевые признаки считаются в float32 (точность ~1e-7), и матричное умножение для одной пары
    и для батча складывает числа в разном порядке. Настоящая зависимость от соседей по батчу даёт расхождения
    порядка единиц и десятков (см. f_query, f_qgraph)."""
    idx = np.random.default_rng(seed).choice(q.index, n, replace=False)
    batch = fn(q).loc[idx]
    alone = pd.concat([fn(q.loc[[i]]) for i in idx]).loc[idx]
    diff = (batch - alone).abs()
    return diff.max().max(), (diff.max() > tol).sum(), batch.shape[1]

if __name__ == "__main__":
    for name, fn in BLOCKS.items():
        d, bad, n = check(fn, lib.TEST)
        print(f"{name:7} {'✅ инвариантен' if bad == 0 else '❌ ЗАВИСИТ ОТ БАТЧА'}  | признаков {n:>3}, зависящих {bad:>3}, макс. расхождение {d:.3g}", flush=True)
