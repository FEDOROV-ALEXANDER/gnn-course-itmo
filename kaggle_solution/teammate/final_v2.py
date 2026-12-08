"""Финальная модель v2: чистые признаки + syn_score (бустинг на синтетике из истории) + gat_score (GAT на синтетике).
Все модели-признаки обучены на синтетических срезах с окнами, закончившимися до 2196, — раньше любого среза
train/validation/test. Оценка пары не зависит от состава батча."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, lib
torch.set_num_threads(4)
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
import final_clean, synscore, exp_synth
from gnnscore import f_gatscore

PARAMS = final_clean.PARAMS
SEEDS = [0, 1, 2, 3, 4]

def features(q):
    X = final_clean.features(q)
    sm = synscore.syn_model(2196)
    X["syn_score"] = sm.predict_proba(exp_synth.feats(q))[:, 1]
    X["gat_score"] = f_gatscore(q).gat_score.values
    return X

def fit(X, y): return [HGB(random_state=s, **PARAMS).fit(X, y) for s in SEEDS]
def predict(ms, X): return np.mean([m.predict_proba(X)[:, 1] for m in ms], 0)

if __name__ == "__main__":
    Xtr, Xva = features(lib.TRAIN), features(lib.VAL)
    ms = fit(Xtr, lib.TRAIN.target)
    per = [roc_auc_score(lib.VAL.target, m.predict_proba(Xva)[:, 1]) for m in ms]
    print(f"validation по seed: {[round(a, 4) for a in per]} -> {np.mean(per):.4f} ± {np.std(per, ddof=1):.4f} | ансамбль {roc_auc_score(lib.VAL.target, predict(ms, Xva)):.4f}", flush=True)
    ALL = pd.concat([lib.TRAIN, lib.VAL], ignore_index=True)
    final = fit(pd.concat([Xtr, Xva], ignore_index=True), ALL.target)
    Xte = features(lib.TEST); pt = predict(final, Xte)
    sub = pd.DataFrame({"id": lib.TEST.id, "target": pt})
    assert len(sub) == 7348 and sub.id.is_unique and sub.target.between(0, 1).all()
    sub.to_csv("submissions/v2_syn_gat_trval.csv", index=False); print("сохранено submissions/v2_syn_gat_trval.csv", flush=True)
    idx = np.random.default_rng(7).choice(len(lib.TEST), 30, replace=False)
    alone = np.array([predict(final, features(lib.TEST.iloc[[i]]))[0] for i in idx])
    d = np.abs(alone - pt[idx]).max()
    print(f"инвариантность на 30 парах: макс. расхождение {d:.2e}", "✅" if d < 1e-6 else "❌")
