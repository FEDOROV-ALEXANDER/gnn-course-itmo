"""Build kaggle_solution/solution.ipynb — финальное воспроизводимое решение ДЗ2."""
import json
from pathlib import Path

CELLS = []


def md(src):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": src.splitlines(keepends=True)})


md("""# GNN ДЗ 2 — «Кто с кем будет общаться?» (MathOverflow link prediction)

**Команда:** Федоров Александр (соло), Kaggle: FEDOROV-ALEXANDER.

**Задача:** по истории ответов/комментариев MathOverflow оценить, будет ли направленное взаимодействие `src → dst` в окне `[cutoff_day, cutoff_day+30)`. Метрика — ROC-AUC.

**Структура решения:** данные и схема валидации → воспроизведение baseline → расширенные признаки + LightGBM → абляция SVD-эмбеддингов → подбор гиперпараметров → GNN (GraphSAGE) → таблица экспериментов → генерация финальных отправок → выводы.

**Кодовая база:** блокнот использует выданный `features.py` и наши модули `features_ext.py`, `embedding_features.py`, `gnn_linkpred.py` (приложены к письму).""")

md("## 1. Настройка и данные")

code("""import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Пути: работает и из репозитория (kaggle_solution/), и если блокнот лежит рядом с данными.
for cand in (Path("data"), Path("../data/kaggle"), Path("data/kaggle"), Path(".")):
    if (cand / "history.csv").exists():
        DATA = cand.resolve()
        break
sys.path.insert(0, str(DATA))          # выданный features.py
sys.path.insert(0, str(Path(".").resolve()))

SEED = 42
rng_global = np.random.default_rng(SEED)

history = pd.read_csv(DATA / "history.csv")
train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")
test = pd.read_csv(DATA / "test.csv")

print("history:", len(history), "событий, дни", history.day.min(), "-", history.day.max())
print("train:", len(train), "cutoffs", sorted(train.cutoff_day.unique()), "pos", round(train.target.mean(), 4))
print("validation:", len(val), "cutoff", val.cutoff_day.unique(), "pos", round(val.target.mean(), 4))
print("test:", len(test), "cutoff", test.cutoff_day.unique())""")

md("""## 2. Схема валидации и защита от утечек

- Срезы строго хронологические: train — cutoff 2196/2226/2256, validation — 2286, test — 2316. Обучаемся на более ранних срезах, оцениваемся на более позднем — случайное перемешивание запрещено самой постановкой.
- **Правило утечек:** для запроса с `cutoff_day = c` используются только события `day < c`. Выданный `features.py` и все наши признаки фильтруют историю по каждому срезу отдельно (`history[history.day < cutoff]`); `history.csv` доходит до дня 2315, поэтому для ранних срезов фильтрация обязательна — она выполняется внутри функций признаков.
- Классы в кандидатах сбалансированы организаторами 1:3; мы не переинтерпретируем score как вероятность — для ROC-AUC нужно только ранжирование.
- Стохастические модели прогоняем по нескольким seed и сообщаем среднее ± стандартное отклонение.""")

md("""## 3. Baseline (воспроизведение starter.ipynb)

16 признаков из выданного `features.py` + логистическая регрессия.""")

code("""from features import FEATURES as BASE_FEATURES, pair_features
from sklearn.pipeline import make_pipeline

X_train_base = pair_features(history, train)
X_val_base = pair_features(history, val)

# в точности как в starter.ipynb: log1p -> StandardScaler -> LogisticRegression(C=1, random_state=11)
model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=11))
model.fit(np.log1p(X_train_base), train.target)
pred = model.predict_proba(np.log1p(X_val_base))[:, 1]
auc_baseline = roc_auc_score(val.target, pred)
print(f"Baseline LogReg: validation ROC-AUC = {auc_baseline:.6f}  (starter: 0.697674, public LB 0.69319)")""")

md("""## 4. Расширенные признаки + LightGBM

К 16 базовым добавляем 30 признаков (`features_ext.py`), все — только из `day < cutoff`:

- **оконные счётчики** за 7/30/90/180 дней: активность пары `src→dst`, обратной пары, исходящая активность `src`, входящая — `dst`;
- **экспоненциальное затухание** (τ=30 дней) для пары и обоих пользователей;
- **графовые меры**: Adamic-Adar и Jaccard по исходящим/входящим окрестностям, preferential attachment, обратный two-hop;
- **относительные доли** (пара / активность пользователя), спан между первым и последним контактом пары, число активных дней пользователей.""")

code("""import lightgbm as lgb
from features_ext import NEW_FEATURES, extended_features

t0 = time.time()
X_train_ext = pd.concat([X_train_base, extended_features(history, train)], axis=1)
X_val_ext = pd.concat([X_val_base, extended_features(history, val)], axis=1)
X_test_ext = pd.concat([pair_features(history, test), extended_features(history, test)], axis=1)
X_train_ext["target"] = train.target.to_numpy()
X_val_ext["target"] = val.target.to_numpy()
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES
print(f"признаки построены за {time.time()-t0:.0f}s: {len(ALL_FEATURES)} штук")


def train_lgbm(params, seeds, train_df, val_df, label, feats=None):
    feats = feats or ALL_FEATURES
    aucs, models = [], []
    for seed in seeds:
        p = dict(objective="binary", metric="auc", verbose=-1, seed=seed, n_jobs=-1)
        p.update(params)
        m = lgb.train(p, lgb.Dataset(train_df[feats], train_df.target),
                      num_boost_round=2000,
                      valid_sets=[lgb.Dataset(val_df[feats], val_df.target)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        aucs.append(roc_auc_score(val_df.target, m.predict(val_df[feats])))
        models.append(m)
    print(f"{label}: val ROC-AUC = {np.mean(aucs):.6f} ± {np.std(aucs):.6f}  {np.round(aucs, 6)}")
    return aucs, models


DEFAULT_PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=1.0)
# лучшая конфигурация случайного поиска (tune_lgbm.py, 20 конфигураций);
# bagging_freq=1 обязателен: без него bagging_fraction молча игнорируется
BEST_PARAMS = dict(learning_rate=0.05, num_leaves=99, min_data_in_leaf=148,
                   feature_fraction=0.966, bagging_fraction=0.646, bagging_freq=1,
                   lambda_l2=3.645)
aucs_default, models_default = train_lgbm(DEFAULT_PARAMS, [42, 43, 44],
                                          X_train_ext, X_val_ext, "LightGBM default")""")

md("""## 5. Абляция: SVD-эмбеддинги вершин

Проверяем «эмбеддинговый» подход: truncated SVD (dim=64) симметрично нормализованной неориентированной смежности снапшота на каждый cutoff, парные признаки dot/cos/L2 (`embedding_features.py`). Сравниваем с default- и tuned-параметрами; в финал эмбеддинги включаем, только если дают прирост на tuned-конфигурации.""")

code("""from embedding_features import EMB_FEATURES, build_embeddings

all_q = pd.concat([train, val, test]).reset_index(drop=True)
emb_all = build_embeddings(history, all_q)   # снапшоты строго day < cutoff, как и остальные признаки
FEAT_V2 = ALL_FEATURES + EMB_FEATURES

n_tr, n_va = len(train), len(val)
Xtr_v2 = pd.concat([X_train_ext.reset_index(drop=True), emb_all.iloc[:n_tr].reset_index(drop=True)], axis=1)
Xva_v2 = pd.concat([X_val_ext.reset_index(drop=True), emb_all.iloc[n_tr:n_tr + n_va].reset_index(drop=True)], axis=1)
Xte_v2 = pd.concat([X_test_ext.reset_index(drop=True), emb_all.iloc[n_tr + n_va:].reset_index(drop=True)], axis=1)

aucs_v2, _ = train_lgbm(DEFAULT_PARAMS, [42, 43, 44], Xtr_v2, Xva_v2, "LightGBM + SVD, default", feats=FEAT_V2)
aucs_v2_tuned, models_v2_tuned = train_lgbm(BEST_PARAMS, [42, 43, 44], Xtr_v2, Xva_v2, "LightGBM + SVD, tuned", feats=FEAT_V2)""")

md("""## 6. Подбор гиперпараметров

Случайный поиск по 20 конфигурациям (`tune_lgbm.py`, фиксированный seed): лучшая — `num_leaves=99, min_data_in_leaf=148, feature_fraction=0.966, bagging_fraction=0.646, bagging_freq=1, lambda_l2=3.65, lr=0.05` (секция 4, `BEST_PARAMS`). Здесь — она же по трём seed.""")

code("""aucs_best, models_best = train_lgbm(BEST_PARAMS, [42, 43, 44], X_train_ext, X_val_ext, "LightGBM tuned")

imp = pd.Series(models_best[0].feature_importance("gain"), index=ALL_FEATURES)
print("\\nTop-12 признаков по gain:")
print(imp.sort_values(ascending=False).head(12).round(1).to_string())""")

md("""## 7. GNN: GraphSAGE + MLP-декодер

Корректное сравнение с графовой нейросетью (`gnn_linkpred.py`): двухслойный GraphSAGE (hidden=128) поверх снапшота графа на каждый cutoff; признаки вершин — 10 log-статистик активности из прошлого; декодер — MLP над `[z_u⊙z_v, |z_u−z_v|]`; обучение BCE на трёх train-срезах, 80 эпох, 5 seed. Те же правила фильтрации истории.""")

code("""import torch
from gnn_linkpred import SAGELink, snapshot

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_nodes = int(max(history.src.max(), history.dst.max(),
                  train.src.max(), train.dst.max(),
                  val.src.max(), val.dst.max(), test.src.max(), test.dst.max())) + 1
snaps = {c: (lambda t: (t[0].to(device), t[1].to(device)))(snapshot(history, c, n_nodes))
         for c in sorted(set(train.cutoff_day) | {2286})}

gnn_aucs = []
for seed in [42, 43, 44, 45, 46]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SAGELink(10).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    lossf = torch.nn.BCEWithLogitsLoss()
    for epoch in range(80):
        model.train()
        for cutoff, q in train.groupby("cutoff_day"):
            ei, x = snaps[cutoff]
            z = model.encode(x, ei)
            logits = model.score(z, torch.tensor(q.src.to_numpy(), device=device),
                                 torch.tensor(q.dst.to_numpy(), device=device))
            loss = lossf(logits, torch.tensor(q.target.to_numpy(), dtype=torch.float, device=device))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        ei, x = snaps[2286]
        z = model.encode(x, ei)
        pv = model.score(z, torch.tensor(val.src.to_numpy(), device=device),
                         torch.tensor(val.dst.to_numpy(), device=device))
    a = roc_auc_score(val.target, pv.cpu().numpy())
    gnn_aucs.append(a)
    print(f"  seed {seed}: {a:.6f}", flush=True)
print(f"GraphSAGE: val ROC-AUC = {np.mean(gnn_aucs):.6f} ± {np.std(gnn_aucs):.6f}")""")

md("## 8. Таблица экспериментов")

code("""table = pd.DataFrame([
    {"модель": "Baseline: LogReg, 16 признаков starter", "val ROC-AUC": f"{auc_baseline:.6f}", "seed": "1"},
    {"модель": "LightGBM, +30 признаков, default", "val ROC-AUC": f"{np.mean(aucs_default):.6f} ± {np.std(aucs_default):.6f}", "seed": "3"},
    {"модель": "LightGBM + SVD-эмбеддинги, default (абляция)", "val ROC-AUC": f"{np.mean(aucs_v2):.6f} ± {np.std(aucs_v2):.6f}", "seed": "3"},
    {"модель": "LightGBM tuned (random search 20 cfg)", "val ROC-AUC": f"{np.mean(aucs_best):.6f} ± {np.std(aucs_best):.6f}", "seed": "3"},
    {"модель": "LightGBM tuned + SVD-эмбеддинги (абляция)", "val ROC-AUC": f"{np.mean(aucs_v2_tuned):.6f} ± {np.std(aucs_v2_tuned):.6f}", "seed": "3"},
    {"модель": "GraphSAGE + MLP-декодер", "val ROC-AUC": f"{np.mean(gnn_aucs):.6f} ± {np.std(gnn_aucs):.6f}", "seed": "5"},
])
table""")

md("""## 9. Финальные отправки

Две финальные отправки (выбираются на Kaggle до дедлайна). Состав признаков — tuned LightGBM с эмбеддингами или без, по результату абляции выше:

1. **submission_v2_tuned.csv** — обучен на train (честная val-оценка выше);
2. **submission_v3_trainval.csv** — та же конфигурация, переобучена на train+validation (больше и свежее данные; число итераций = 1.1 × best_iteration прогона с валидацией).""")

code("""use_emb = bool(np.mean(aucs_v2_tuned) > np.mean(aucs_best))
print(f"tuned без эмбеддингов: {np.mean(aucs_best):.6f} vs tuned+SVD: {np.mean(aucs_v2_tuned):.6f}"
      f" -> финал {'С' if use_emb else 'БЕЗ'} эмбеддингов")
feats = FEAT_V2 if use_emb else ALL_FEATURES
Xtr_f, Xva_f, Xte_f = (Xtr_v2, Xva_v2, Xte_v2) if use_emb else (X_train_ext, X_val_ext, X_test_ext)
base_model = models_v2_tuned[0] if use_emb else models_best[0]

# отправка 1: tuned, train only
pred_test_v2 = base_model.predict(Xte_f[feats])
pd.DataFrame({"id": test.id, "target": pred_test_v2}).to_csv("submission_v2_tuned.csv", index=False)

# отправка 2: tuned, train+validation
probe_iters = base_model.best_iteration
X_full = pd.concat([Xtr_f, Xva_f], ignore_index=True)
y_full = pd.concat([train.target, val.target], ignore_index=True)
final_model = lgb.train(dict(objective="binary", verbose=-1, seed=SEED, n_jobs=-1, **BEST_PARAMS),
                        lgb.Dataset(X_full[feats], y_full),
                        num_boost_round=int(probe_iters * 1.1))
pred_test_v3 = final_model.predict(Xte_f[feats])
pd.DataFrame({"id": test.id, "target": pred_test_v3}).to_csv("submission_v3_trainval.csv", index=False)
print(f"submission_v2_tuned.csv и submission_v3_trainval.csv записаны ({len(test)} строк; iters={probe_iters}->{int(probe_iters*1.1)})")""")

md("""## 10. Выводы

- **Что улучшило качество:** расширенные признаки (+0.07 к baseline): Jaccard/Adamic-Adar по окрестностям, оконная активность получателя (90/180 дней), «возраст» пользователей и пары, экспоненциальное затухание. Подбор гиперпараметров дал ещё ~+0.004.
- **SVD-эмбеддинги:** эффект небольшой и зависит от конфигурации (см. секции 5 и 9) — глобальная структура графа в основном уже покрыта окрестностными мерами; решение о включении в финал принято по среднему трёх seed на tuned-конфигурации.
- **GNN vs бустинг:** GraphSAGE (~0.70) оказался на уровне логистической регрессии и заметно ниже LightGBM (~0.77). Причина: решающий сигнал задачи — парная история взаимодействий и её давность — бустингу доступен напрямую через инженерные признаки, а двухслойный GraphSAGE с hadamard-декодером опирается только на сглаженные представления вершин и не восстанавливает парную давность. Победа GNN по условию не требовалась; сравнение проведено на одинаковой leakage-safe схеме.
- **Воспроизводимость:** все признаки фильтруют `day < cutoff_day`; seed зафиксированы; блокнот выполняется сверху вниз из выданных файлов (~15–20 минут с GNN на GPU, ~1 час на CPU). Зависимости: pandas, numpy, scipy, scikit-learn, lightgbm, torch, torch_geometric.
- **Ограничения:** validation — один срез (2286); кандидаты организаторов 1:3 — score не калиброванная вероятность; внешние данные не использовались по правилам.""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).resolve().parent / "solution.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"written {out} ({len(CELLS)} cells)")
