"""Быстрый случайный поиск гиперпараметров LightGBM по кешированным признакам."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data" / "kaggle"))
sys.path.insert(0, str(ROOT / "kaggle_solution"))
from features import FEATURES as BASE_FEATURES  # noqa: E402
from features_ext import NEW_FEATURES  # noqa: E402

FEATURES = BASE_FEATURES + NEW_FEATURES
X = pd.read_pickle(ROOT / "kaggle_solution" / "cache" / "features_all.pkl")
train, val = X[X.split == "train"], X[X.split == "validation"]
dtrain = lgb.Dataset(train[FEATURES], train.target)
dval = lgb.Dataset(val[FEATURES], val.target, reference=dtrain)

rng = np.random.default_rng(0)
best = (0.0, None)
for i in range(20):
    p = dict(objective="binary", metric="auc", verbose=-1, seed=42, n_jobs=-1,
             feature_pre_filter=False,
             learning_rate=float(rng.choice([0.02, 0.03, 0.05, 0.08])),
             num_leaves=int(rng.integers(15, 128)),
             min_data_in_leaf=int(rng.integers(20, 200)),
             feature_fraction=float(rng.uniform(0.5, 1.0)),
             bagging_fraction=float(rng.uniform(0.6, 1.0)), bagging_freq=1,
             lambda_l2=float(rng.uniform(0.0, 5.0)))
    m = lgb.train(p, dtrain, num_boost_round=3000, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    auc = roc_auc_score(val.target, m.predict(val[FEATURES]))
    mark = ""
    if auc > best[0]:
        best = (auc, {k: v for k, v in p.items() if k not in ("metric", "verbose", "n_jobs")})
        mark = "  <- best"
    print(f"[{i:2d}] auc={auc:.6f} leaves={p['num_leaves']} lr={p['learning_rate']} "
          f"min_data={p['min_data_in_leaf']} ff={p['feature_fraction']:.2f} "
          f"bf={p['bagging_fraction']:.2f} l2={p['lambda_l2']:.2f} "
          f"iters={m.best_iteration}{mark}", flush=True)
print("\nBEST:", best[0], best[1])
