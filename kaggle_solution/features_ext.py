"""Расширенные признаки направленных пар; только события day < cutoff_day.

Базовые 16 признаков — из выданного features.py (starter). Здесь добавляем:
оконные счётчики (7/30/90/180 дней), экспоненциальное затухание,
Adamic-Adar / Jaccard / preferential attachment по in/out-окрестностям,
относительные доли и спаны активности.
"""
import numpy as np
import pandas as pd
from scipy import sparse

WINDOWS = (7, 30, 90, 180)
DECAY_TAU = 30.0

NEW_FEATURES = (
    [f"pair_cnt_w{w}" for w in WINDOWS] + [f"rev_cnt_w{w}" for w in WINDOWS]
    + [f"src_out_w{w}" for w in WINDOWS] + [f"dst_in_w{w}" for w in WINDOWS]
    + ["pair_decay", "rev_decay", "src_decay", "dst_decay",
       "aa_out", "aa_in", "jac_out", "jac_in", "pref_attach",
       "pair_ratio_src", "pair_ratio_dst", "pair_span",
       "src_active_days", "dst_active_days", "two_hop_rev"]
)


def _pair_agg(frame, n, kind="size"):
    k = frame.src.to_numpy() * n + frame.dst.to_numpy()
    return pd.Series(frame.day.to_numpy(), index=k).groupby(level=0).agg(
        "size" if kind == "size" else kind)


def _lookup(series, ids, default=0.0):
    return series.reindex(ids, fill_value=default).to_numpy(dtype=float)


def extended_features(history, pairs):
    """DataFrame с NEW_FEATURES, выровненный по pairs.index. Без утечек:
    для каждого cutoff_day используется строго history.day < cutoff_day."""
    output = pd.DataFrame(index=pairs.index, columns=NEW_FEATURES, dtype=float)
    n = int(max(history.src.max(), history.dst.max(),
                pairs.src.max(), pairs.dst.max())) + 1
    for cutoff, query in pairs.groupby("cutoff_day", sort=False):
        past = history[history.day < cutoff]
        u, v = query.src.to_numpy(), query.dst.to_numpy()
        keys = u * n + v
        rkeys = v * n + u

        vals = []
        # --- оконные счётчики ---
        for w in WINDOWS:
            win = past[past.day >= cutoff - w]
            pc = _pair_agg(win, n)
            vals += [_lookup(pc, keys), _lookup(pc, rkeys),
                     _lookup(win.groupby("src").size(), u),
                     _lookup(win.groupby("dst").size(), v)]
        # --- экспоненциальное затухание (полураспад ~ tau*ln2 дней) ---
        w_dec = np.exp(-(cutoff - 1 - past.day.to_numpy()) / DECAY_TAU)
        dec = pd.DataFrame({"src": past.src.to_numpy(), "dst": past.dst.to_numpy(),
                            "w": w_dec})
        pk = dec.src.to_numpy() * n + dec.dst.to_numpy()
        pair_dec = pd.Series(dec.w.to_numpy(), index=pk).groupby(level=0).sum()
        vals += [_lookup(pair_dec, keys), _lookup(pair_dec, rkeys),
                 _lookup(dec.groupby("src").w.sum(), u),
                 _lookup(dec.groupby("dst").w.sum(), v)]
        # --- графовые меры по бинарной матрице смежности ---
        adj = sparse.coo_matrix((np.ones(len(past)), (past.src, past.dst)),
                                shape=(n, n)).tocsr()
        adj.data[:] = 1
        inc = adj.T.tocsr()
        out_deg = np.asarray(adj.getnnz(axis=1), dtype=float)
        in_deg = np.asarray(inc.getnnz(axis=1), dtype=float)
        inter_out = adj[u].multiply(adj[v])           # общие исходящие соседи
        inter_in = inc[u].multiply(inc[v])            # общие входящие соседи
        cn_out = np.asarray(inter_out.sum(axis=1)).ravel()
        cn_in = np.asarray(inter_in.sum(axis=1)).ravel()
        inv_log_in = sparse.diags(1.0 / np.log(in_deg + 2.0))
        inv_log_out = sparse.diags(1.0 / np.log(out_deg + 2.0))
        aa_out = np.asarray(inter_out.dot(inv_log_in).sum(axis=1)).ravel()
        aa_in = np.asarray(inter_in.dot(inv_log_out).sum(axis=1)).ravel()
        union_out = out_deg[u] + out_deg[v] - cn_out
        union_in = in_deg[u] + in_deg[v] - cn_in
        vals += [aa_out, aa_in,
                 cn_out / np.maximum(union_out, 1), cn_in / np.maximum(union_in, 1),
                 out_deg[u] * in_deg[v],
                 np.asarray(inc[u].multiply(adj[v]).sum(axis=1)).ravel()]  # two_hop_rev
        # pref_attach вставлен выше; порядок: aa_out, aa_in, jac_out, jac_in, pref, two_hop_rev
        # --- относительные доли и спаны ---
        counts = _pair_agg(past, n)
        first = _pair_agg(past, n, "min")
        last = _pair_agg(past, n, "max")
        src_actions = _lookup(past.groupby("src").size(), u)
        dst_received = _lookup(past.groupby("dst").size(), v)
        pair_cnt = _lookup(counts, keys)
        span = np.where(pair_cnt > 0,
                        _lookup(last, keys, cutoff) - _lookup(first, keys, cutoff), 0.0)
        src_days = _lookup(past.groupby("src").day.nunique(), u)
        dst_days = _lookup(past.groupby("dst").day.nunique(), v)
        vals += [pair_cnt / (src_actions + 1), pair_cnt / (dst_received + 1),
                 span, src_days, dst_days]

        # собираем в порядке NEW_FEATURES:
        # vals[0:16] окна, vals[16:20] decay, vals[20:25] aa/jac/pref,
        # vals[25] two_hop_rev, vals[26:31] ratio/span/active_days
        cols = vals[:25] + [vals[26], vals[27], vals[28], vals[29], vals[30], vals[25]]
        assert len(cols) == len(NEW_FEATURES), (len(cols), len(NEW_FEATURES))
        output.loc[query.index] = np.column_stack(cols)
    assert np.isfinite(output.to_numpy()).all()
    return output
