"""Общий конвейер ДЗ2: все признаки строго по событиям day < cutoff_day."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

ROOT = Path(__file__).parent
DATA = ROOT / "data"
if not (DATA / "history.csv").exists():
    DATA = ROOT.parent / "data"  # в этом репозитории данные лежат в kaggle_solution/data
sys.path.insert(0, str(DATA))
from features import pair_features  # noqa: E402  — стартовые признаки организатора

H = pd.read_csv(DATA / "history.csv")
TRAIN = pd.read_csv(DATA / "train.csv")
VAL = pd.read_csv(DATA / "validation.csv")
TEST = pd.read_csv(DATA / "test.csv")
N = int(max(H.src.max(), H.dst.max(), TEST.src.max(), TEST.dst.max())) + 1


def _v0(n):
    return np.random.default_rng(0).standard_normal(n)


def past(c):
    return H[H.day < c]


def adj(frame, weight=None):
    w = np.ones(len(frame)) if weight is None else weight
    return sparse.coo_matrix((w, (frame.src, frame.dst)), shape=(N, N)).tocsr()


@lru_cache(maxsize=None)
def mats(c):
    """Матрицы среза c: сырые счётчики, бинарная и с экспоненциальным затуханием по давности."""
    p = past(c)
    A = adj(p)
    B = A.copy(); B.data[:] = 1
    out = {"A": A, "B": B, "logA": A.copy()}
    out["logA"].data = np.log1p(out["logA"].data)
    for tau in (90, 365):
        out[f"decay{tau}"] = adj(p, np.exp(-(c - p.day.to_numpy()) / tau))
    return out


@lru_cache(maxsize=None)
def svd(c, kind, k):
    M = mats(c)[kind].astype(float)
    U, S, Vt = svds(M, k=k, v0=_v0(min(M.shape)))   # фиксированный старт ARPACK -> детерминизм
    return U, S, Vt.T


def _nrm(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


def per_cutoff(q, fn):
    parts = [fn(c, g) for c, g in q.groupby("cutoff_day", sort=False)]
    return pd.concat(parts).loc[q.index]


# ---------------------------------------------------------------- блоки признаков
def f_base(q):
    return pair_features(H, q).add_prefix("b_")


def f_svd(q, kind="logA", k=64, raw=0):
    """Сходства в пространстве SVD; raw>0 — ещё и сами первые raw компонент эмбеддингов."""
    def fn(c, g):
        U, S, V = svd(c, kind, k)
        u, v = g.src.values, g.dst.values
        Us, Vs = U * np.sqrt(S), V * np.sqrt(S)
        f = pd.DataFrame(index=g.index)
        t = f"{kind}{k}"
        f[f"{t}_score"] = (Us[u] * Vs[v]).sum(1)
        f[f"{t}_outcos"] = (_nrm(Us[u]) * _nrm(Us[v])).sum(1)
        f[f"{t}_incos"] = (_nrm(Vs[u]) * _nrm(Vs[v])).sum(1)
        f[f"{t}_crosscos"] = (_nrm(Us[u]) * _nrm(Vs[v])).sum(1)
        f[f"{t}_revscore"] = (Us[v] * Vs[u]).sum(1)
        f[f"{t}_unorm"] = np.linalg.norm(Us[u], axis=1)
        f[f"{t}_vnorm"] = np.linalg.norm(Vs[v], axis=1)
        order = np.argsort(-S)
        for i in range(raw):
            f[f"{t}_u{i}"] = U[u, order[i]]
            f[f"{t}_v{i}"] = V[v, order[i]]
        return f
    return per_cutoff(q, fn)


def f_heur(q, kind="B"):
    """Классические эвристики связи по разным путям, со степенной нормировкой."""
    def fn(c, g):
        M = mats(c)[kind].astype(float)
        MT = M.T.tocsr()
        u, v = g.src.values, g.dst.values
        outdeg = np.asarray((mats(c)["B"]).sum(1)).ravel()
        indeg = np.asarray((mats(c)["B"]).sum(0)).ravel()
        tot = outdeg + indeg
        f = pd.DataFrame(index=g.index)
        t = f"h{kind}"
        # пути длины 2 четырёх типов
        Mu, Mv, MTu, MTv = M[u], M[v], MT[u], MT[v]
        f[f"{t}_uwv"] = np.asarray(Mu.multiply(MTv).sum(1)).ravel()        # u→w и w→v
        f[f"{t}_coout"] = np.asarray(Mu.multiply(Mv).sum(1)).ravel()       # оба пишут w
        f[f"{t}_coin"] = np.asarray(MTu.multiply(MTv).sum(1)).ravel()      # w пишет обоим
        f[f"{t}_vwu"] = np.asarray(Mv.multiply(MTu).sum(1)).ravel()        # v→w→u
        # Adamic–Adar / Resource Allocation по неориентированному соседству
        Bu = mats(c)["B"]; Und = ((Bu + Bu.T) > 0).astype(float).tocsr()
        deg = np.asarray(Und.sum(1)).ravel()
        ra = sparse.diags(1.0 / np.maximum(deg, 1))
        aa = sparse.diags(1.0 / np.log(np.maximum(deg, 2)))
        Uu, Uv = Und[u], Und[v]
        f[f"{t}_ra"] = np.asarray((Uu @ ra).multiply(Uv).sum(1)).ravel()
        f[f"{t}_aa"] = np.asarray((Uu @ aa).multiply(Uv).sum(1)).ravel()
        cn = np.asarray(Uu.multiply(Uv).sum(1)).ravel()
        f[f"{t}_jacc"] = cn / np.maximum(deg[u] + deg[v] - cn, 1)
        f[f"{t}_pa"] = np.log1p(outdeg[u]) + np.log1p(indeg[v])
        return f
    return per_cutoff(q, fn)


def f_time(q):
    """Свежесть и ритм пары, активность узлов в нескольких окнах."""
    def fn(c, g):
        p = past(c)
        u, v = g.src.values, g.dst.values
        f = pd.DataFrame(index=g.index)
        key = p.src.to_numpy() * N + p.dst.to_numpy()
        days = p.day.to_numpy()
        s = pd.DataFrame({"k": key, "d": days})
        agg = s.groupby("k").d.agg(["max", "min", "count", "nunique"])
        for name, k in [("pair", u * N + v), ("rev", v * N + u)]:
            a = agg.reindex(k)
            f[f"t_{name}_since"] = (c - a["max"]).fillna(9999).to_numpy()
            f[f"t_{name}_first"] = (c - a["min"]).fillna(9999).to_numpy()
            f[f"t_{name}_days"] = a["nunique"].fillna(0).to_numpy()
            span = (a["max"] - a["min"]).fillna(0).to_numpy()
            gaps = span / np.maximum(a["nunique"].fillna(1).to_numpy() - 1, 1)
            f[f"t_{name}_gap"] = np.where(a["nunique"].fillna(0).to_numpy() > 1, gaps, 9999)
            f[f"t_{name}_overdue"] = f[f"t_{name}_since"] / np.maximum(f[f"t_{name}_gap"], 1)
            for w in (7, 14, 60, 180):
                kk = key[days >= c - w]
                f[f"t_{name}_{w}"] = pd.Series(1, index=kk).groupby(level=0).size().reindex(k, fill_value=0).to_numpy()
        for w in (3, 14, 60, 180):
            win = p[p.day >= c - w]
            f[f"t_src_out_{w}"] = win.groupby("src").size().reindex(u, fill_value=0).to_numpy()
            f[f"t_dst_in_{w}"] = win.groupby("dst").size().reindex(v, fill_value=0).to_numpy()
            f[f"t_dst_out_{w}"] = win.groupby("src").size().reindex(v, fill_value=0).to_numpy()
            f[f"t_src_in_{w}"] = win.groupby("dst").size().reindex(u, fill_value=0).to_numpy()
            f[f"t_src_partners_{w}"] = win.groupby("src").dst.nunique().reindex(u, fill_value=0).to_numpy()
            f[f"t_dst_askers_{w}"] = win.groupby("dst").src.nunique().reindex(v, fill_value=0).to_numpy()
        f["t_src_active_days_60"] = p[p.day >= c - 60].groupby("src").day.nunique().reindex(u, fill_value=0).to_numpy()
        f["t_dst_in_days_60"] = p[p.day >= c - 60].groupby("dst").day.nunique().reindex(v, fill_value=0).to_numpy()
        f["t_dst_last_in"] = (c - p.groupby("dst").day.max().reindex(v, fill_value=c - 9999)).to_numpy()
        f["t_dst_last_out"] = (c - p.groupby("src").day.max().reindex(v, fill_value=c - 9999)).to_numpy()
        f["t_src_last_in"] = (c - p.groupby("dst").day.max().reindex(u, fill_value=c - 9999)).to_numpy()
        return f
    return per_cutoff(q, fn)


def f_query(q):
    """Структура набора запросов своего среза (доступна и для test)."""
    def fn(c, g):
        f = pd.DataFrame(index=g.index)
        f["q_src_as_src"] = g.src.map(g.src.value_counts()).values
        f["q_dst_as_dst"] = g.dst.map(g.dst.value_counts()).values
        f["q_src_as_dst"] = g.src.map(g.dst.value_counts()).fillna(0).values
        f["q_dst_as_src"] = g.dst.map(g.src.value_counts()).fillna(0).values
        pairs = set(zip(g.src, g.dst))
        f["q_rev_in_q"] = [float((d, s) in pairs) for s, d in zip(g.src, g.dst)]
        return f
    return per_cutoff(q, fn)


def f_qgraph(q):
    """Граф, образованный самими запросами среза: степени, общие соседи, пути."""
    def fn(c, g):
        f = pd.DataFrame(index=g.index)
        Qm = sparse.coo_matrix((np.ones(len(g)), (g.src, g.dst)), shape=(N, N)).tocsr(); Qm.data[:] = 1
        QT = Qm.T.tocsr()
        u, v = g.src.values, g.dst.values
        f["qg_coout"] = np.asarray(Qm[u].multiply(Qm[v]).sum(1)).ravel()     # общие кандидаты-получатели
        f["qg_coin"] = np.asarray(QT[u].multiply(QT[v]).sum(1)).ravel()      # общие кандидаты-отправители
        f["qg_uwv"] = np.asarray(Qm[u].multiply(QT[v]).sum(1)).ravel()
        f["qg_vwu"] = np.asarray(Qm[v].multiply(QT[u]).sum(1)).ravel()
        # насколько кандидаты src связаны с dst в реальной истории
        B = mats(c)["B"]; BT = B.T.tocsr()
        f["qg_srccands_wrote_dst"] = np.asarray(Qm[u].multiply(BT[v]).sum(1)).ravel()   # кандидаты src уже писали dst
        f["qg_dstcands_got_src"] = np.asarray(QT[v].multiply(B[u]).sum(1)).ravel()      # src писал другим кандидатам dst
        f["qg_src_cand_hist_frac"] = 0.0
        # доля кандидатов src, с которыми у src есть история
        hist = np.asarray(B[u, v]).ravel() > 0
        tmp = pd.DataFrame({"u": u, "v": v, "h": hist})
        f["qg_src_cand_hist_frac"] = tmp.groupby("u").h.transform("mean").values
        f["qg_dst_cand_hist_frac"] = tmp.groupby("v").h.transform("mean").values
        return f
    return per_cutoff(q, fn)


def f_rank(q, feats, cols):
    """Ранг и отклонение от среднего внутри группы src и группы dst того же среза."""
    f = pd.DataFrame(index=q.index)
    key = q[["cutoff_day", "src", "dst"]]
    for col in cols:
        x = feats[col]
        for grp in ("src", "dst"):
            gk = [key.cutoff_day, key[grp]]
            f[f"r_{col}_{grp}_rank"] = x.groupby(gk).rank(pct=True)
            f[f"r_{col}_{grp}_dev"] = x - x.groupby(gk).transform("mean")
            f[f"r_{col}_{grp}_max"] = (x == x.groupby(gk).transform("max")).astype(float)
    return f


@lru_cache(maxsize=None)
def co_svd(c, side, k, days):
    """SVD матрицы совместной активности за последние `days` дней.
    side='src': похожесть отвечающих (общие адресаты), side='dst': похожесть получающих (общие отвечающие)."""
    p = past(c); p = p[p.day >= c - days] if days else p
    B = adj(p); B.data = np.log1p(B.data)
    M = B if side == "src" else B.T.tocsr()
    # нормируем строки по L2 и строим эмбеддинг из SVD самой матрицы — это SVD матрицы совместной встречаемости M M^T
    rn = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); rn[rn == 0] = 1
    M = sparse.diags(1 / rn) @ M
    U, S, _ = svds(M.astype(float), k=k, v0=_v0(min(M.shape)))
    return U * S


def f_co(q, k=32, days=0):
    def fn(c, g):
        u, v = g.src.values, g.dst.values
        Es, Ed = co_svd(c, "src", k, days), co_svd(c, "dst", k, days)
        f = pd.DataFrame(index=g.index); t = f"co{k}_{days}"
        f[f"{t}_srcsim"] = (_nrm(Es[u]) * _nrm(Es[v])).sum(1)   # похожи ли u и v как отвечающие
        f[f"{t}_dstsim"] = (_nrm(Ed[u]) * _nrm(Ed[v])).sum(1)   # похожи ли u и v как получатели
        # u похож на тех, кто уже писал v: среднее сходство u с отвечающими v
        B = mats(c)["B"]; BT = B.T.tocsr()
        P = BT[v]                                              # кто писал v
        cnt = np.asarray(P.sum(1)).ravel(); cnt[cnt == 0] = 1
        mean_writer = (P @ _nrm(Es)) / cnt[:, None]
        f[f"{t}_u_vs_writers_of_v"] = (_nrm(Es[u]) * mean_writer).sum(1)
        Pu = B[u]; cu = np.asarray(Pu.sum(1)).ravel(); cu[cu == 0] = 1
        mean_target = (Pu @ _nrm(Ed)) / cu[:, None]
        f[f"{t}_v_vs_targets_of_u"] = (_nrm(Ed[v]) * mean_target).sum(1)
        return f
    return per_cutoff(q, fn)


def f_norm(q, feats, cols):
    """Счётчики, нормированные на общую активность форума за 60 дней до среза."""
    f = pd.DataFrame(index=q.index)
    act = q.cutoff_day.map(lambda c: len(H[(H.day < c) & (H.day >= c - 60)]))
    for col in cols:
        f[f"n_{col}"] = feats[col] / act * 1e4
    return f


def f_qcomp(q):
    """Состав групп src и dst в наборе запросов: история, новые пары, «вес» соседей."""
    def fn(c, g):
        B = mats(c)["B"]
        d = pd.DataFrame({"u": g.src.values, "v": g.dst.values}, index=g.index)
        d["h"] = (np.asarray(B[d.u.values, d.v.values]).ravel() > 0).astype(float)
        d["un"] = d.u.map(d.u.value_counts()); d["vn"] = d.v.map(d.v.value_counts())
        d["u_as_dst"] = d.u.map(d.v.value_counts()).fillna(0); d["v_as_src"] = d.v.map(d.u.value_counts()).fillna(0)
        f = pd.DataFrame(index=g.index)
        for grp, other in (("u", "v"), ("v", "u")):
            G = d.groupby(grp)
            f[f"qc_{grp}_nhist"] = G.h.transform("sum")
            f[f"qc_{grp}_nnew"] = G.h.transform("size") - f[f"qc_{grp}_nhist"]
            f[f"qc_{grp}_other_n_mean"] = G[f"{other}n"].transform("mean")      # насколько частые «соседи» в запросах
            f[f"qc_{grp}_other_n_max"] = G[f"{other}n"].transform("max")
            f[f"qc_{grp}_other_single"] = G[f"{other}n"].transform(lambda x: (x == 1).mean())
        f["qc_un_x_vn"] = d.un * d.vn
        f["qc_u_as_dst"] = d.u_as_dst; f["qc_v_as_src"] = d.v_as_src
        # конкуренты: сколько других src запрашиваются к этому dst среди тех, кто уже писал dst
        return f
    return per_cutoff(q, fn)


def _node_X(c, nodes):
    """Признаки узла на момент c (только прошлое)."""
    p = past(c)
    X = pd.DataFrame(index=nodes)
    for w in (7, 30, 90, 365):
        win = p[p.day >= c - w]
        X[f"in_{w}"] = win.groupby("dst").size().reindex(nodes, fill_value=0)
        X[f"out_{w}"] = win.groupby("src").size().reindex(nodes, fill_value=0)
        X[f"in_u_{w}"] = win.groupby("dst").src.nunique().reindex(nodes, fill_value=0)
        X[f"out_u_{w}"] = win.groupby("src").dst.nunique().reindex(nodes, fill_value=0)
    X["last_in"] = c - p.groupby("dst").day.max().reindex(nodes, fill_value=c - 3000)
    X["last_out"] = c - p.groupby("src").day.max().reindex(nodes, fill_value=c - 3000)
    X["first_any"] = c - pd.concat([p.groupby("dst").day.min(), p.groupby("src").day.min()]).groupby(level=0).min().reindex(nodes, fill_value=c)
    X["in_days_90"] = p[p.day >= c - 90].groupby("dst").day.nunique().reindex(nodes, fill_value=0)
    X["out_days_90"] = p[p.day >= c - 90].groupby("src").day.nunique().reindex(nodes, fill_value=0)
    return X


def _node_y(c, nodes):
    fut = H[(H.day >= c) & (H.day < c + 30)]
    return (fut.groupby("dst").src.nunique().reindex(nodes, fill_value=0).to_numpy(float),
            fut.groupby("src").dst.nunique().reindex(nodes, fill_value=0).to_numpy(float))


@lru_cache(maxsize=None)
def node_models(C, n_cut=24):
    """Модели прогноза активности узла на 30 дней; обучены на моментах c с c+30 <= C."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
    Xs, yin, yout = [], [], []
    for k in range(1, n_cut + 1):
        c = C - 30 - 30 * (k - 1)            # окно [c, c+30) заканчивается не позже C
        p = past(c)
        nodes = np.unique(np.concatenate([p[p.day >= c - 180].src, p[p.day >= c - 180].dst]))
        Xs.append(_node_X(c, nodes)); a, b = _node_y(c, nodes); yin.append(a); yout.append(b)
    X = pd.concat(Xs)
    m_in = HGBR(loss="poisson", max_iter=400, learning_rate=0.05, random_state=0).fit(X, np.concatenate(yin))
    m_out = HGBR(loss="poisson", max_iter=400, learning_rate=0.05, random_state=0).fit(X, np.concatenate(yout))
    return m_in, m_out, len(X)


def f_nodefc(q):
    def fn(c, g):
        m_in, m_out, _ = node_models(c)
        nodes = np.unique(np.concatenate([g.src.values, g.dst.values]))
        Xn = _node_X(c, nodes)
        fin = pd.Series(m_in.predict(Xn), index=nodes); fout = pd.Series(m_out.predict(Xn), index=nodes)
        f = pd.DataFrame(index=g.index)
        f["fc_dst_in"] = fin.reindex(g.dst.values).values      # сколько людей напишет dst
        f["fc_src_out"] = fout.reindex(g.src.values).values    # скольким напишет src
        f["fc_dst_out"] = fout.reindex(g.dst.values).values
        f["fc_src_in"] = fin.reindex(g.src.values).values
        f["fc_prod"] = f.fc_dst_in * f.fc_src_out
        return f
    return per_cutoff(q, fn)


# ------------------------------------------------------------------ честные блоки из истории (2-я итерация)
@lru_cache(maxsize=None)
def win_mats(c, days):
    p = past(c); p = p[p.day >= c - days]
    B = adj(p); B.data[:] = 1
    Und = ((B + B.T) > 0).astype(float).tocsr()
    return B, B.T.tocsr(), Und


def f_heur_win(q, days):
    """Эвристики связей только по контактам последних `days` дней."""
    def fn(c, g):
        B, BT, Und = win_mats(c, days)
        u, v = g.src.values, g.dst.values
        deg = np.asarray(Und.sum(1)).ravel()
        Uu, Uv = Und[u], Und[v]
        f = pd.DataFrame(index=g.index); t = f"hw{days}"
        f[f"{t}_uwv"] = np.asarray(B[u].multiply(BT[v]).sum(1)).ravel()
        f[f"{t}_coin"] = np.asarray(BT[u].multiply(BT[v]).sum(1)).ravel()
        f[f"{t}_coout"] = np.asarray(B[u].multiply(B[v]).sum(1)).ravel()
        f[f"{t}_cn"] = np.asarray(Uu.multiply(Uv).sum(1)).ravel()
        f[f"{t}_ra"] = np.asarray((Uu @ sparse.diags(1.0 / np.maximum(deg, 1))).multiply(Uv).sum(1)).ravel()
        f[f"{t}_aa"] = np.asarray((Uu @ sparse.diags(1.0 / np.log(np.maximum(deg, 2)))).multiply(Uv).sum(1)).ravel()
        f[f"{t}_degu"], f[f"{t}_degv"] = deg[u], deg[v]
        return f
    return per_cutoff(q, fn)


def _pair_X(c, src, dst):
    """Признаки пары на момент c (только прошлое) — для модели повторов."""
    p = past(c)
    key = p.src.to_numpy() * N + p.dst.to_numpy(); d = p.day.to_numpy()
    k, kr = src * N + dst, dst * N + src
    X = pd.DataFrame(index=np.arange(len(src)))
    for w in (14, 30, 90, 365, 100000):
        m = d >= c - w
        cnt = pd.Series(1, index=key[m]).groupby(level=0).size()
        X[f"p{w}"] = cnt.reindex(k, fill_value=0).to_numpy(); X[f"r{w}"] = cnt.reindex(kr, fill_value=0).to_numpy()
    last = pd.Series(d, index=key).groupby(level=0).max()
    X["since"] = (c - last.reindex(k)).fillna(9999).to_numpy(); X["rsince"] = (c - last.reindex(kr)).fillna(9999).to_numpy()
    for w in (30, 90):
        win = p[p.day >= c - w]
        X[f"uo{w}"] = win.groupby("src").size().reindex(src, fill_value=0).to_numpy()
        X[f"vi{w}"] = win.groupby("dst").size().reindex(dst, fill_value=0).to_numpy()
        X[f"vo{w}"] = win.groupby("src").size().reindex(dst, fill_value=0).to_numpy()
    return X


@lru_cache(maxsize=None)
def pair_repeat_model(C, n_cut=12):
    """P(пара, общавшаяся за последний год, провзаимодействует в следующие 30 дней). Обучение на окнах с c+30 <= C."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HGBc
    Xs, ys = [], []
    for k in range(1, n_cut + 1):
        c = C - 30 * k
        p = past(c); rec = p[p.day >= c - 365][["src", "dst"]].drop_duplicates()
        fut = H[(H.day >= c) & (H.day < c + 30)]
        fk = set(zip(fut.src, fut.dst))
        Xs.append(_pair_X(c, rec.src.to_numpy(), rec.dst.to_numpy()))
        ys.append(np.array([(a, b) in fk for a, b in zip(rec.src, rec.dst)], dtype=int))
    X, y = pd.concat(Xs, ignore_index=True), np.concatenate(ys)
    return HGBc(max_iter=300, learning_rate=0.05, random_state=0).fit(X, y), len(X), y.mean()


def f_pairrep(q):
    def fn(c, g):
        m, _, _ = pair_repeat_model(c)
        src, dst = g.src.to_numpy(), g.dst.to_numpy()
        X = _pair_X(c, src, dst)
        f = pd.DataFrame(index=g.index)
        p = m.predict_proba(X)[:, 1]
        has = (X["p365"].to_numpy() + X["p100000"].to_numpy()) > 0
        f["rep_p"] = np.where(has, p, -1.0)          # для пар без истории модель повторов неприменима
        Xr = _pair_X(c, dst, src)
        f["rep_p_rev"] = np.where((Xr["p100000"].to_numpy()) > 0, m.predict_proba(Xr)[:, 1], -1.0)
        return f
    return per_cutoff(q, fn)
