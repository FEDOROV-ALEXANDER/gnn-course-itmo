"""Чистая модель ДЗ2: только признаки из history.csv до cutoff_day; оценка пары не зависит от состава батча."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lib
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score

PARAMS = dict(learning_rate=0.02, max_iter=2500, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=3.0, max_features=0.4)
SEEDS = [0, 1, 2, 3, 4]

def features(q):
    """Признаки пар запроса. Каждый блок использует только события day < cutoff_day и сами src/dst пары."""
    blocks = [lib.f_base(q), lib.f_time(q), lib.f_heur(q, kind="B"),
              *[lib.f_svd(q, kind=k, k=32) for k in ("logA", "B", "decay365")],
              lib.f_co(q, k=32, days=0), lib.f_co(q, k=32, days=730), lib.f_nodefc(q)]
    X = pd.concat(blocks, axis=1)
    assert X.columns.is_unique and np.isfinite(X.to_numpy()).all()
    return X

def fit_models(X, y):
    return [HGB(random_state=s, **PARAMS).fit(X, y) for s in SEEDS]

def predict(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], 0)

if __name__ == "__main__":
    Xtr, Xva = features(lib.TRAIN), features(lib.VAL)
    print("признаков:", Xtr.shape[1])
    models = fit_models(Xtr, lib.TRAIN.target)
    per = [roc_auc_score(lib.VAL.target, m.predict_proba(Xva)[:, 1]) for m in models]
    print(f"validation по seed: {[round(a, 4) for a in per]} -> {np.mean(per):.4f} ± {np.std(per, ddof=1):.4f}")
    print(f"validation ансамбля: {roc_auc_score(lib.VAL.target, predict(models, Xva)):.4f}")

    ALL = pd.concat([lib.TRAIN, lib.VAL], ignore_index=True)
    final = fit_models(pd.concat([Xtr, Xva], ignore_index=True), ALL.target)
    Xte = features(lib.TEST)
    pt = predict(final, Xte)
    sub = pd.DataFrame({"id": lib.TEST.id, "target": pt})
    assert len(sub) == 7348 and sub.id.is_unique and sub.target.between(0, 1).all()
    sub.to_csv(lib.ROOT / "submissions" / "clean_hgb5_trval.csv", index=False)
    print("сохранено submissions/clean_hgb5_trval.csv")

    # проверка преподавателя на итоговых предсказаниях: пара одна vs в составе всего test
    idx = np.random.default_rng(1).choice(len(lib.TEST), 100, replace=False)
    alone = np.array([predict(final, features(lib.TEST.iloc[[i]]))[0] for i in idx])
    d = np.abs(alone - pt[idx]).max()
    print(f"инвариантность предсказаний на 100 парах: макс. расхождение {d:.2e}", "✅" if d < 1e-9 else "❌")
