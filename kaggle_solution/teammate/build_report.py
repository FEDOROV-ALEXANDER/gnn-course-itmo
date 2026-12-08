"""Собирает hw2.ipynb — отчёт для сдачи. Выполнение: jupyter nbconvert --execute."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# ДЗ2. Кто с кем будет общаться? · GNN ИТМО 2026

**Команда на Kaggle:** Семишаговские

| Участник | Группа | Kaggle | Вклад |
|---|---|---|---|
| Мартынов Всеволод Владимирович | S4202 | Vsevolod Martynov | анализ данных, признаки, синтетические срезы, GNN, отчёт |

**Финальная отправка:** `submissions/v2_syn_gat_trval.csv` — validation 0.823, public 0.81687. Ансамбль градиентных
бустингов на признаках из `history.csv` до `cutoff_day` и двух моделях-признаках: бустинге и GAT, обученных на
синтетических срезах, построенных из истории (раздел 6). Оценка любой пары не зависит от того, подана она одна
или вместе с другими кандидатами — это проверено кодом (раздел 3).

Ранее команда отправляла модели с признаками из состава набора кандидатов (public 0.89321). По правилу курса
такие признаки запрещены (раздел 8), поэтому эти отправки в финал не выбраны.

**Воспроизведение.** Блокнот выполняется сверху вниз из файлов соревнования, распакованных в `data/`.
Код — рядом с блокнотом: признаки `lib.py`, синтетические срезы `synth.py`, GNN `gnn.py`, модели-признаки
`synscore.py` и `gnnscore.py`, финальная модель `final_v2.py`.
Зависимости: python 3.12, pandas, numpy, scipy, scikit-learn, torch, torch_geometric (версии печатаются ниже). Все seed фиксированы.
Для стохастических моделей — 5 запусков с разными seed, в таблицах среднее ± стандартное отклонение.
""")

code(r"""
import sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy, sklearn
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import torch, torch_geometric
torch.set_num_threads(4)
import lib, synth, gnn, synscore, exp_synth
from final_clean import features, PARAMS
from gnnscore import f_gatscore, SYN_CUTS

print("python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scipy", scipy.__version__, "| sklearn", sklearn.__version__, "| torch", torch.__version__, "| pyg", torch_geometric.__version__)
SEEDS = [0, 1, 2, 3, 4]
ytr, yva = lib.TRAIN.target.values, lib.VAL.target.values

def fmt(a):
    return f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"
""")

md(r"""
## 1. Задача и данные

Запрос — направленная пара `src → dst` и момент прогноза `cutoff_day`. `target = 1`, если `src` хотя бы раз
ответил или прокомментировал `dst` в окне `[cutoff_day, cutoff_day + 30)`. Метрика — ROC-AUC.
Отрицательные пары подобраны организатором 1:3, частично из прошлых взаимодействий, частично по активности.
""")

code(r"""
for name, f in [("history", lib.H), ("train", lib.TRAIN), ("validation", lib.VAL), ("test", lib.TEST)]:
    print(f"{name:11} {f.shape}")
print("\nсрезы train:", sorted(lib.TRAIN.cutoff_day.unique()), "| validation:", lib.VAL.cutoff_day.unique(),
      "| test:", lib.TEST.cutoff_day.unique())
print("история: дни", lib.H.day.min(), "–", lib.H.day.max())
assert lib.H.day.max() < lib.TEST.cutoff_day.min()

q = pd.concat([lib.TRAIN, lib.VAL], ignore_index=True)
hist = np.concatenate([np.asarray(lib.mats(c)["B"][g.src.values, g.dst.values]).ravel() > 0
                       for c, g in q.groupby("cutoff_day")])
yq = np.concatenate([g.target.values for c, g in q.groupby("cutoff_day")])
print(f"\nположительных пар с историей взаимодействий: {hist[yq == 1].mean():.1%}")
print(f"отрицательных пар с историей взаимодействий: {hist[yq == 0].mean():.1%}")
""")

md(r"""
Две трети положительных пар — **первый контакт**: признаки истории пары для них нулевые.
Это главная трудность задачи и причина слабости стартовых признаков.
""")

md(r"""
## 2. Временная валидация и защита от утечек

- train — три среза (2196, 2226, 2256), validation — следующий срез 2286, test — 2316. Validation стоит прямо
  перед test и имитирует финальный прогноз; все решения о признаках и параметрах принимались **только по validation**.
- Признаки любого запроса считаются из событий `day < cutoff_day` **своего** среза (`lib.past(c)`); матрицы и
  эмбеддинги строятся заново для каждого среза.
- Из файла запросов берётся только сама пара (`src`, `dst`, `cutoff_day`). Граф и все частоты строятся по истории,
  а **не по списку кандидатов**: состав кандидатов зависит от будущих взаимодействий.
- Модели-признаки (`syn_score`, `gat_score`) обучены на синтетических срезах, окна которых `[c, c+30)` закончились
  **до 2196** — раньше любого среза train/validation/test, поэтому будущего ни для одного запроса они не видят.
- Финальная модель обучается на train + validation; конфигурация зафиксирована до этого по validation.

**Проверка кодом.** Для каждого среза физически удаляем из истории всё, что не раньше `cutoff`, пересчитываем
все признаки и сравниваем с обычным расчётом. Если хоть один признак использует будущее, значения разойдутся.
""")

code(r"""
def leak_check(q):
    full = features(q)
    parts = []
    for c, g in q.groupby("cutoff_day"):
        saved = lib.H
        lib.H = saved[saved.day < c]                     # будущего в данных физически нет
        lib.mats.cache_clear(); lib.svd.cache_clear(); lib.co_svd.cache_clear(); lib.node_models.cache_clear()
        try:
            parts.append(features(g))
        finally:
            lib.H = saved
            lib.mats.cache_clear(); lib.svd.cache_clear(); lib.co_svd.cache_clear(); lib.node_models.cache_clear()
    trunc = pd.concat(parts).loc[q.index]
    diff = (full - trunc).abs().max()
    return diff

for name, q in [("train", lib.TRAIN), ("validation", lib.VAL)]:
    d = leak_check(q)
    print(f"{name}: признаков {len(d)}, макс. расхождение {d.max():.2e}")
    assert d.max() < 1e-6, d[d > 1e-6]
print("Утечек по времени нет: признаки совпадают с расчётом по обрезанной истории.")
last_window_end = max(SYN_CUTS) + 30
print(f"синтетические срезы: cutoff {min(SYN_CUTS)}–{max(SYN_CUTS)}, последнее окно заканчивается на дне {last_window_end}")
assert last_window_end <= lib.TRAIN.cutoff_day.min()
""")

md(r"""
## 3. Проверка: оценка пары не зависит от состава батча

Правило курса: если подать пару отдельно или вместе с другими кандидатами, её признаки и оценка должны совпадать.
Проверяем на 200 случайных парах test: признаки каждой пары считаются **по одной** и **в составе всего test**.
Допуск — $10^{-6}$: оценка GAT считается в float32, и матричное умножение для одной пары и для батча
складывает числа в разном порядке (расхождения ~$10^{-8}$). Настоящая зависимость от состава батча даёт
расхождения порядка единиц и десятков — см. раздел 8.
""")

code(r"""
from invariance import check
blocks_inv = {"base": lib.f_base, "time": lib.f_time, "heur": lambda q: lib.f_heur(q, kind="B"),
              "svd": lambda q: pd.concat([lib.f_svd(q, kind=k, k=32) for k in ("logA", "B", "decay365")], axis=1),
              "co": lambda q: pd.concat([lib.f_co(q, k=32, days=0), lib.f_co(q, k=32, days=730)], axis=1),
              "nodefc": lib.f_nodefc,
              "syn_score": lambda q: pd.DataFrame({"syn_score": synscore.syn_model(2196).predict_proba(exp_synth.feats(q))[:, 1]}, index=q.index),
              "gat_score": f_gatscore}
for name, fn in blocks_inv.items():
    d, bad, n = check(fn, lib.TEST)
    print(f"{name:7} признаков {n:>3}, зависящих от батча {bad}, макс. расхождение {d:.1e}")
    assert bad == 0
print("Все блоки признаков инвариантны к составу батча.")
""")

md(r"""
## 4. Baseline организатора

Стартовые 16 признаков (`features.py`) и логистическая регрессия на `log1p`, как в `starter.ipynb`.
""")

code(r"""
Xb_tr, Xb_va = lib.f_base(lib.TRAIN), lib.f_base(lib.VAL)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=11))
lr.fit(np.log1p(Xb_tr), ytr)
auc_lr = roc_auc_score(yva, lr.predict_proba(np.log1p(Xb_va))[:, 1])
print(f"Baseline, логистическая регрессия: validation ROC-AUC = {auc_lr:.4f} (public на лидерборде 0.69319)")
""")

md(r"""
## 5. Признаки

| Блок | Функция | Что описывает |
|---|---|---|
| base (16) | `f_base` | стартовые признаки организатора |
| time (47) | `f_time` | свежесть и ритм пары и обратной пары, активность узлов в окнах 3–180 дней |
| heur (8) | `f_heur` | пути длины 2 четырёх типов, Adamic–Adar, Resource Allocation, Jaccard |
| svd (3×7) | `f_svd` | эмбеддинги SVD матрицы взаимодействий (log, бинарная, с затуханием): сходства профилей |
| co (2×4) | `f_co` | SVD совместной активности: похожи ли пользователи как отвечающие / как получатели |
| nodefc (5) | `f_nodefc` | прогноз активности узлов на 30 дней: модель, обученная на прошлых окнах истории |

Почему SVD: MathOverflow делится на математические области, а новые пары образуются внутри области.
Счётчики этого не видят (у двух топологов может не быть общих соседей), а эмбеддинги — видят.
""")

code(r"""
t = time.time()
blocks = {}
for name, fn in [("base", lib.f_base), ("time", lib.f_time), ("heur", lambda q: lib.f_heur(q, kind="B")),
                 ("svd", lambda q: pd.concat([lib.f_svd(q, kind=k, k=32) for k in ("logA", "B", "decay365")], axis=1)),
                 ("co", lambda q: pd.concat([lib.f_co(q, k=32, days=0), lib.f_co(q, k=32, days=730)], axis=1)),
                 ("nodefc", lib.f_nodefc)]:
    blocks[name] = (fn(lib.TRAIN), fn(lib.VAL))
# модели-признаки на синтетике
sm = synscore.syn_model(2196)
blocks["syn"] = tuple(pd.DataFrame({"syn_score": sm.predict_proba(exp_synth.feats(q))[:, 1]}, index=q.index) for q in (lib.TRAIN, lib.VAL))
blocks["gat"] = (f_gatscore(lib.TRAIN), f_gatscore(lib.VAL))
print({k: v[0].shape[1] for k, v in blocks.items()}, f"| {time.time()-t:.0f} c")

# сила отдельных признаков на validation
allva = pd.concat([v[1] for v in blocks.values()], axis=1)
single = pd.Series({c: max(roc_auc_score(yva, allva[c]), 1 - roc_auc_score(yva, allva[c])) for c in allva.columns})
print("\nсамые сильные признаки по отдельности (ROC-AUC на validation):")
print(single.sort_values(ascending=False).head(12).round(3).to_string())
""")

md(r"""
## 6. Синтетические срезы из истории и GAT

**Мотивация.** Размеченных пар всего 20 тыс. (три среза), и качество растёт с их числом (1 срез → 0.791, 2 → 0.803,
3 → 0.808). GNN на этих данных быстро переобучается. Но ответ «общались ли пары в окне `[c, c+30)`» есть в истории
для любого прошлого `c`. Организатор описал процедуру сбора кандидатов, и мы восстановили её по данным:

- **положительные — все пары окна**, у которых `src` отправлял, а `dst` получал события за 180 дней до `c`
  (размер нашего среза совпадает с организаторским до штуки);
- **отрицательные — втрое больше**: 21 % из прошлых пар без события в окне, остальные — `src` и `dst`,
  выбранные пропорционально активности за 180 дней.

Так получено 20 синтетических срезов (`c` = 1596…2166, 136 тыс. пар) — **только из `history.csv`**, без списка
тестовых кандидатов. Сверка со срезом организатора:
""")

code(r"""
c = 2196
org = lib.TRAIN[lib.TRAIN.cutoff_day == c].reset_index(drop=True); syn = synth.make_slice(c)
past_all = set(zip(lib.H[lib.H.day < c].src, lib.H[lib.H.day < c].dst))
def hist_share(g, t): return np.mean([(a, b) in past_all for a, b in zip(g[g.target == t].src, g[g.target == t].dst)])
Fo, Fs = exp_synth.feats(org), exp_synth.feats(syn)
rows = {"пар в срезе": (len(org), len(syn)), "доля положительных": (org.target.mean(), syn.target.mean()),
        "положительных с историей": (hist_share(org, 1), hist_share(syn, 1)),
        "отрицательных с историей": (hist_share(org, 0), hist_share(syn, 0))}
for col in ["b_pair_count", "b_two_hop", "hB_ra", "logA32_incos"]:
    rows[f"AUC признака {col}"] = (roc_auc_score(org.target, Fo[col]), roc_auc_score(syn.target, Fs[col]))
print(pd.DataFrame(rows, index=["организатор", "синтетика"]).T.round(3).to_string())
""")

md(r"""
**Как использовать синтетику.** Распределения всё же немного различаются, поэтому обучаться на синтетике напрямую
хуже, чем на данных организатора. Работает другое: модель, обученная на синтетике, **оценивает пару, и оценка
становится признаком** основной модели — та сама решает, насколько ей доверять. Две такие модели:

- `syn_score` — градиентный бустинг на тех же признаках из истории, обученный на 20 синтетических срезах;
- `gat_score` — **GAT** на графе истории среза (подсказка курса). Вершины — пользователи, признаки вершин —
  активность в окнах и SVD-эмбеддинги; рёбра — пары «кто кому писал» с числом и давностью взаимодействий.
  Энкодер — два слоя GATv2 отдельно по входящим и исходящим рёбрам с residual и LayerNorm; декодер — MLP по
  эмбеддингам `src` и `dst`. Обучен на синтетических срезах, эпоха выбрана по AUC на train организатора;
  усреднены 3 модели с разными seed.
""")

code(r"""
yt, yv = lib.TRAIN.target.values, lib.VAL.target.values
cut = lib.TRAIN.cutoff_day.values
# синтетика как обучающие данные
SX = pd.concat([synscore.syn_slice(cc)[0] for cc in SYN_CUTS], ignore_index=True)
Sy = np.concatenate([synscore.syn_slice(cc)[1] for cc in SYN_CUTS])
Xo_tr, Xo_va = exp_synth.feats(lib.TRAIN), exp_synth.feats(lib.VAL)
fit = lambda X, y: HGB(max_iter=800, learning_rate=0.05, l2_regularization=1.0, random_state=0).fit(X, y)
print(f"бустинг на данных организатора (20 тыс. пар):   val {roc_auc_score(yv, fit(Xo_tr, yt).predict_proba(Xo_va)[:, 1]):.4f}")
print(f"бустинг только на синтетике ({len(Sy)} пар):    val {roc_auc_score(yv, synscore.syn_model(2196).predict_proba(Xo_va)[:, 1]):.4f}")

# GNN на данных организатора переобучается; на синтетике — нет
t = time.time()
sl = [(cc, g) for cc, g in lib.TRAIN.groupby("cutoff_day")]
_, h_org = gnn.train_gnn(sl, kind="gat", epochs=60, val=lib.VAL, seed=0)
print(f"GAT, обучение на данных организатора: val по эпохам {[(e, round(a, 3)) for e, a in h_org]}")
gat_va = f_gatscore(lib.VAL).gat_score.values
print(f"GAT, обучение на синтетике (3 seed):  val {roc_auc_score(yv, gat_va):.4f} | {time.time()-t:.0f} c")
""")

md(r"""
## 7. Таблица экспериментов

Модель — `HistGradientBoostingClassifier` (параметры ниже), обучение на train, оценка на validation, 5 seed.
Блоки признаков добавляются последовательно.
""")

code(r"""
print("параметры бустинга:", PARAMS)
def run(names, seeds=SEEDS):
    Xa = pd.concat([blocks[n][0] for n in names], axis=1)
    Xb = pd.concat([blocks[n][1] for n in names], axis=1)
    preds = [HGB(random_state=s, **PARAMS).fit(Xa, ytr).predict_proba(Xb)[:, 1] for s in seeds]
    return [roc_auc_score(yva, p) for p in preds], preds, Xa.shape[1]

experiments = [
    ("бустинг на стартовых признаках", ["base"]),
    ("+ свежесть и ритм", ["base", "time"]),
    ("+ эвристики связей", ["base", "time", "heur"]),
    ("+ SVD-эмбеддинги", ["base", "time", "heur", "svd"]),
    ("+ co-SVD совместной активности", ["base", "time", "heur", "svd", "co"]),
    ("+ прогноз активности узлов", ["base", "time", "heur", "svd", "co", "nodefc"]),
    ("+ syn_score (бустинг на синтетике)", ["base", "time", "heur", "svd", "co", "nodefc", "syn"]),
    ("+ gat_score (GAT на синтетике) — финальная", ["base", "time", "heur", "svd", "co", "nodefc", "syn", "gat"]),
]
table = [dict(модель="логистическая регрессия (baseline)", признаков=16, seed="—", **{"validation ROC-AUC": f"{auc_lr:.4f}"})]
t = time.time()
for label, names in experiments:
    a, _, n = run(names)
    table.append(dict(модель=label, признаков=n, seed=str([round(x, 4) for x in a]), **{"validation ROC-AUC": fmt(a)}))
    print(f"{fmt(a)}  {label}  ({time.time()-t:.0f} c)", flush=True)
""")

md(r"""
## 8. Исключённые признаки: состав набора кандидатов

В ходе работы мы нашли, что очень сильный сигнал даёт **сам список кандидатов среза**: сколько раз пользователь
встречается в запросах, граф из пар-кандидатов, оценки соседних кандидатов той же группы (стекинг).
С такими признаками validation росла до 0.89–0.90, а public — до 0.893.

Это **утечка**: организатор собирал кандидатов, отталкиваясь от будущих взаимодействий (положительные пары — это
пары, которые провзаимодействовали в окне), поэтому частота пользователя в списке кандидатов косвенно
сообщает ответ. Такие признаки нарушают правило курса — оценка пары зависит от того, какие ещё пары поданы
вместе с ней, — и **исключены** из финального решения. Проверка этих блоков тем же тестом:
""")

code(r"""
for name, fn in {"query": lib.f_query, "qgraph": lib.f_qgraph, "qcomp": lib.f_qcomp}.items():
    d, bad, n = check(fn, lib.TEST)
    print(f"{name:7} признаков {n:>2}, зависящих от батча {bad:>2}, макс. расхождение {d:.3g}  -> исключён")
""")

md(r"""
### Проверенные и отброшенные идеи (validation, 1–3 seed)

| Идея | Результат | Вывод |
|---|---|---|
| SVD большей размерности (k = 128) | 0.788 против 0.802 при k = 32 | шум, переобучение |
| SVD с затуханием по давности (τ = 90) | хуже логарифма счётчиков | интересы стабильны во времени |
| сырые координаты эмбеддингов | −0.001 | сходства информативнее координат |
| нормировка счётчиков на активность форума | −0.001 | бустинг инвариантен к масштабу |
| эвристики связей по окну 90 / 365 дней | ±0.001 | в пределах шума |
| модель повторов пары на прошлых окнах | −0.001 | дублирует признаки свежести |
| синтетика как обучающие данные (вместо признака) | 0.800 против 0.809 | распределения различаются |
| веса активности отрицательных за 90 дней вместо 180 | синтетика 0.695 против 0.789 | совпадение отдельных признаков ≠ совпадение распределения |
| отдельная синтетическая модель для каждого среза | 0.814 против 0.817 | единая шкала оценки лучше |
""")

code(r"""
T = pd.DataFrame(table)
print(T.to_string(index=False))
means = [float(x.split(" ")[0]) for x in T["validation ROC-AUC"]]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(range(len(T)), means, color=["gray"] + ["tab:blue"] * (len(T) - 2) + ["tab:green"])
ax.set_yticks(range(len(T))); ax.set_yticklabels(T["модель"]); ax.invert_yaxis()
ax.set_xlim(0.65, 0.85); ax.axvline(auc_lr, c="gray", ls="--")
ax.set(title="ROC-AUC на validation по шагам (среднее по 5 seed)", xlabel="ROC-AUC на validation, безразмерный")
for i, m in enumerate(means): ax.text(m + 0.002, i, f"{m:.4f}", va="center")
ax.grid(axis="x", alpha=0.3); plt.tight_layout(); plt.show()
""")

md(r"""
## 9. Финальная отправка

Модель переобучается на train + validation (четыре среза) и предсказывает test. Ячейка воспроизводит файл,
сверяет его с отправленным и повторяет проверку инвариантности уже на **итоговых предсказаниях**.
""")

code(r"""
import subprocess
saved = pd.read_csv("submissions/v2_syn_gat_trval.csv")
r = subprocess.run([sys.executable, "final_v2.py"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]
print(r.stdout)
new = pd.read_csv("submissions/v2_syn_gat_trval.csv")
print(f"строк {len(new)}, макс. расхождение с отправленным файлом {np.abs(new.target - saved.target).max():.2e}")
""")

md(r"""
## 10. Выводы

1. **Стартовые признаки слабы не из-за модели**, а из-за состава кандидатов: отрицательные подобраны похожими на
   положительные по активности и истории, а две трети положительных — первый контакт без истории.
   Бустинг вместо логистической регрессии даёт лишь 0.698 → 0.738.
2. **Свежесть, ритм, эвристики связей и SVD-эмбеддинги** поднимают качество до 0.81: важна активность последних
   недель и тематическая близость пользователей, которую видят эмбеддинги, но не счётчики.
3. **Главный честный прирост дали синтетические срезы из истории.** Восстановив процедуру сбора кандидатов,
   мы получили в 6.6 раза больше размеченных пар без использования списка тестовых кандидатов. Обучаться на них
   напрямую хуже (распределения различаются), но **оценка модели, обученной на синтетике, как признак** даёт +0.009.
4. **GAT по графу истории** на данных организатора переобучается (лучше 0.70), а на синтетических срезах — нет
   (0.75 в одиночку). Его оценка как признак добавляет ещё +0.003: GNN видит структуру окрестности, которой нет
   в ручных признаках. Как самостоятельная модель GNN уступает бустингу на признаках.
5. **Итоговая модель — 0.823 на validation (public 0.817)**; признаки строятся только по истории до `cutoff_day`,
   модели-признаки обучены на окнах, закончившихся до первого среза; проверено, что будущее не используется и
   оценка пары не зависит от состава батча.
6. **Признаки из списка кандидатов давали +0.08, но исключены.** Состав кандидатов собран с оглядкой на будущие
   взаимодействия, поэтому частоты по нему — утечка ответа, а не свойство графа: сильный прирост на validation
   сам по себе не доказывает, что модель выучила полезную закономерность.
7. **Public — шумная оценка:** на 2 204 строках стандартная ошибка ROC-AUC ≈ 0.009, поэтому v2 на public
   прибавила лишь +0.002 при +0.009 на validation. Модели выбирались по validation; итог определит private.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "hw2.ipynb")
print("hw2.ipynb собран:", len(cells), "ячеек")
