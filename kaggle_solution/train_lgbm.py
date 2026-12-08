"""GNN Kaggle HW2: обучение LightGBM на базовых (starter) + расширенных признаках.

Использование:
  uv run python kaggle_solution/train_lgbm.py            # обучение + validation + submission
  uv run python kaggle_solution/train_lgbm.py --seeds 5  # среднее/стд по seed для отчёта
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
if not (DATA / "history.csv").exists():
    DATA = ROOT / "data" / "kaggle"
CACHE = ROOT / "kaggle_solution" / "cache"
sys.path.insert(0, str(DATA))          # выданный features.py
sys.path.insert(0, str(ROOT / "kaggle_solution"))

from features import FEATURES as BASE_FEATURES, pair_features  # noqa: E402
from features_ext import NEW_FEATURES, extended_features  # noqa: E402

ALL_FEATURES = BASE_FEATURES + NEW_FEATURES


def build_features(force=False):
    CACHE.mkdir(exist_ok=True)
    cache = CACHE / "features_all.pkl"
    if cache.exists() and not force:
        return pd.read_pickle(cache)
    history = pd.read_csv(DATA / "history.csv")
    frames = []
    for name in ("train", "validation", "test"):
        pairs = pd.read_csv(DATA / f"{name}.csv")
        t0 = time.time()
        base = pair_features(history, pairs)
        ext = extended_features(history, pairs)
        X = pd.concat([base, ext], axis=1)
        X["id"] = pairs["id"].to_numpy()
        X["split"] = name
        if "target" in pairs:
            X["target"] = pairs["target"].to_numpy()
        frames.append(X)
        print(f"[features] {name}: {len(pairs)} rows, {time.time()-t0:.0f}s", flush=True)
    out = pd.concat(frames)
    out.to_pickle(cache)
    return out


BEST_PARAMS = dict(learning_rate=0.05, num_leaves=99, min_data_in_leaf=148,
                   feature_fraction=0.966, bagging_fraction=0.646,
                   lambda_l2=3.645)  # лучший прогон tune_lgbm.py: val 0.77393


def train_eval(X, features, seed=42, params=None, make_submission=False,
               trainval=False, fixed_iters=None):
    train = X[X.split == "train"]
    val = X[X.split == "validation"]
    test = X[X.split == "test"]
    p = dict(objective="binary", metric="auc", learning_rate=0.05,
             num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             verbose=-1, seed=seed, n_jobs=-1)
    if params:
        p.update(params)
    if trainval:
        full = pd.concat([train, val])
        dfull = lgb.Dataset(full[features], full.target)
        model = lgb.train(p, dfull, num_boost_round=fixed_iters)
        auc = float("nan")
    else:
        dtrain = lgb.Dataset(train[features], train.target)
        dval = lgb.Dataset(val[features], val.target, reference=dtrain)
        model = lgb.train(p, dtrain, num_boost_round=2000,
                          valid_sets=[dval],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        pred_val = model.predict(val[features])
        auc = roc_auc_score(val.target, pred_val)
    if make_submission:
        pred_test = model.predict(test[features])
        sub = pd.DataFrame({"id": test.id, "target": pred_test})
        sub.to_csv(ROOT / "kaggle_solution" / "submission.csv", index=False)
        print("submission.csv written:", len(sub), "rows")
    return auc, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--force-features", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--v2", action="store_true", help="добавить SVD-эмбеддинги")
    ap.add_argument("--best", action="store_true", help="настроенные параметры из tune_lgbm.py")
    ap.add_argument("--trainval", action="store_true",
                    help="финал: переобучить на train+validation (число итераций из прогона с val)")
    args = ap.parse_args()

    if args.v2:
        from embedding_features import EMB_FEATURES
        X = pd.read_pickle(CACHE / "features_v2.pkl")
        features = ALL_FEATURES + EMB_FEATURES
    else:
        X = build_features(force=args.force_features)
        features = ALL_FEATURES
    print("features:", X.shape, "| splits:", X.split.value_counts().to_dict())

    params = BEST_PARAMS if args.best else None
    if args.trainval:
        auc, probe = train_eval(X, features, params=params)
        iters = int(probe.best_iteration * 1.1)
        print(f"probe: val ROC-AUC={auc:.6f}, best_iteration={probe.best_iteration} -> trainval iters={iters}")
        _, model = train_eval(X, features, params=params, trainval=True,
                              fixed_iters=iters, make_submission=args.submit)
        print("trainval модель обучена; локальной валидации у неё нет (честная оценка — у probe)")
        return
    aucs = []
    for i in range(args.seeds):
        auc, model = train_eval(X, features, seed=42 + i, params=params,
                                make_submission=(args.submit and i == 0))
        aucs.append(auc)
        print(f"seed {42+i}: validation ROC-AUC = {auc:.6f}", flush=True)
    print(f"mean={np.mean(aucs):.6f} std={np.std(aucs):.6f}")
    imp = pd.Series(model.feature_importance("gain"), index=features)
    print("\nTop-15 важности:\n", imp.sort_values(ascending=False).head(15))


if __name__ == "__main__":
    main()
