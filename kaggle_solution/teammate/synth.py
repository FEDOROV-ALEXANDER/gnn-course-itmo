"""Синтетические обучающие срезы из истории — по описанной организатором процедуре сбора кандидатов.

Для момента c (окно [c, c+30) целиком в истории):
  * положительные — все пары, общавшиеся в окне, у которых src отправлял, а dst получал события за 180 дней до c;
  * отрицательные — втрое больше: ~21 % из прошлых взаимодействий, остальные — src и dst, выбранные
    пропорционально прошлой активности, без события в окне.
Используется только history.csv. Список тестовых кандидатов в построении не участвует.
"""
import numpy as np
import pandas as pd

import lib


def make_slice(c, seed=0, hist_frac=0.21, neg_ratio=3, alpha=1.0, weight_days=180):
    rng = np.random.default_rng(seed + c)
    H = lib.H
    p180 = H[(H.day < c) & (H.day >= c - 180)]
    out_cnt = p180.groupby("src").size()
    in_cnt = p180.groupby("dst").size()
    W = H[(H.day >= c) & (H.day < c + 30)][["src", "dst"]].drop_duplicates()
    W = W[W.src.isin(out_cnt.index) & W.dst.isin(in_cnt.index) & (W.src != W.dst)]
    win = set(zip(W.src, W.dst))
    n_pos = len(W)
    n_neg = neg_ratio * n_pos
    n_hist = int(round(hist_frac * n_neg))

    # отрицательные из прошлых взаимодействий: пара была раньше, но не в окне; концы — активные
    past = H[H.day < c][["src", "dst"]].drop_duplicates()
    past = past[past.src.isin(out_cnt.index) & past.dst.isin(in_cnt.index)]
    past = past[[(a, b) not in win for a, b in zip(past.src, past.dst)]]
    hist_neg = past.sample(n=min(n_hist, len(past)), random_state=int(rng.integers(1e9)))

    # отрицательные по активности: src ∝ исходящей активности, dst ∝ входящей
    # прошлые пары исключаем: у организатора они составляют ровно свою долю (~21 %), а активные пользователи
    # иначе часто попадали бы в пары с историей случайно
    taken = win | set(zip(hist_neg.src, hist_neg.dst)) | set(zip(past.src, past.dst))
    # веса активности считаются по окну weight_days (кандидаты при этом — все активные за 180 дней)
    pw = H[(H.day < c) & (H.day >= c - weight_days)]
    ow = pw.groupby("src").size().reindex(out_cnt.index, fill_value=0).to_numpy(float)
    iw = pw.groupby("dst").size().reindex(in_cnt.index, fill_value=0).to_numpy(float)
    su, sw = out_cnt.index.to_numpy(), (ow + 0.1) ** alpha
    du, dw = in_cnt.index.to_numpy(), (iw + 0.1) ** alpha
    act = []
    need = n_neg - len(hist_neg)
    while len(act) < need:
        a = rng.choice(su, size=need * 2, p=sw / sw.sum())
        b = rng.choice(du, size=need * 2, p=dw / dw.sum())
        for x, y in zip(a, b):
            if x != y and (x, y) not in taken:
                taken.add((x, y)); act.append((x, y))
                if len(act) == need:
                    break
    neg = pd.concat([hist_neg, pd.DataFrame(act, columns=["src", "dst"])], ignore_index=True)
    out = pd.concat([W.assign(target=1), neg.assign(target=0)], ignore_index=True)
    out["cutoff_day"] = c
    out = out.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    out["id"] = [f"syn{c}_{i}" for i in range(len(out))]
    return out[["id", "src", "dst", "target", "cutoff_day"]]
