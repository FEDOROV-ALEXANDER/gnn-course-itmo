import warnings; warnings.filterwarnings("ignore")
import os, time, pickle, numpy as np, pandas as pd, lib, synth
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score

def feats(q):   # чистые блоки без nodefc (дорог на десятках срезов)
    return pd.concat([lib.f_base(q), lib.f_time(q), lib.f_heur(q, kind="B"),
                      *[lib.f_svd(q, kind=k, k=32) for k in ("logA", "B", "decay365")],
                      lib.f_co(q, k=32, days=0), lib.f_co(q, k=32, days=730)], axis=1)

def cached(name, fn):
    path = f"cache/{name}.pkl"
    if os.path.exists(path): return pickle.load(open(path, "rb"))
    out = fn(); pickle.dump(out, open(path, "wb")); return out

if __name__ == "__main__":
    t = time.time()
    Xtr = cached("clean_tr", lambda: feats(lib.TRAIN)); Xva = cached("clean_va", lambda: feats(lib.VAL))
    syn_X, syn_y, syn_c = [], [], []
    for k in range(1, 21):
        c = 2196 - 30 * k
        def build():
            s = synth.make_slice(c); return feats(s), s.target.to_numpy()
        X, y = cached(f"syn_{c}", build)
        syn_X.append(X); syn_y.append(y); syn_c.append(np.full(len(y), c))
        lib.mats.cache_clear(); lib.svd.cache_clear(); lib.co_svd.cache_clear()
    print(f"синтетика: 20 срезов, {sum(len(y) for y in syn_y)} пар, {time.time()-t:.0f} c", flush=True)
    SX = pd.concat(syn_X, ignore_index=True); Sy = np.concatenate(syn_y); Sc = np.concatenate(syn_c)
    ytr, yva = lib.TRAIN.target.values, lib.VAL.target.values
    def ev(X, y, seeds=2):
        return np.mean([roc_auc_score(yva, HGB(max_iter=800, learning_rate=0.05, l2_regularization=1.0, random_state=s).fit(X, y).predict_proba(Xva)[:, 1]) for s in range(seeds)])
    print(f"A. только организатор (3 среза, {len(ytr)})        val {ev(Xtr, ytr):.4f}", flush=True)
    for n in (5, 10, 20):
        m = Sc >= 2196 - 30 * n
        print(f"B. только синтетика ({n} срезов, {m.sum()})        val {ev(SX[m], Sy[m]):.4f}", flush=True)
        print(f"C. организатор + синтетика ({n} срезов)          val {ev(pd.concat([Xtr, SX[m]], ignore_index=True), np.r_[ytr, Sy[m]]):.4f}", flush=True)
    # D. синтетика как признак: модель на синтетике (окна заканчиваются до 2196) оценивает пары организатора
    sm = HGB(max_iter=800, learning_rate=0.05, l2_regularization=1.0, random_state=0).fit(SX, Sy)
    Xtr2, Xva2 = Xtr.assign(syn_score=sm.predict_proba(Xtr)[:, 1]), Xva.assign(syn_score=sm.predict_proba(Xva)[:, 1])
    print(f"   оценка синтетической модели в одиночку: val {roc_auc_score(yva, Xva2.syn_score):.4f}")
    def ev2(X, y, seeds=2):
        return np.mean([roc_auc_score(yva, HGB(max_iter=800, learning_rate=0.05, l2_regularization=1.0, random_state=s).fit(X, y).predict_proba(Xva2)[:, 1]) for s in range(seeds)])
    print(f"D. организатор + признак syn_score               val {ev2(Xtr2, ytr):.4f}", flush=True)
