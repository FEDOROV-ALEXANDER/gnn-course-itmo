"""Признак gat_score: GAT, обученный на синтетических срезах из истории (окна до 2196), оценивает пару
по графу истории её среза. Граф — только history.csv до cutoff_day; кандидаты батча не участвуют."""
import warnings; warnings.filterwarnings("ignore")
import os, pickle
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import lib, synth, gnn

SYN_CUTS = [2196 - 30 * k for k in range(1, 21)]

def train_gat_on_synth(seed, epochs=21):
    torch.manual_seed(seed); np.random.seed(seed)
    syn = [(c, synth.make_slice(c)) for c in SYN_CUTS]
    model = gnn.LinkModel(gnn.graph(SYN_CUTS[0])[0].shape[1], 64, "gat")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for ep in range(epochs):
        model.train()
        for c, q in syn:
            x, ei, ea = gnn.graph(c); h = model.enc(x, ei, ea)
            loss = F.binary_cross_entropy_with_logits(model.score(h, torch.tensor(q.src.values), torch.tensor(q.dst.values)),
                                                      torch.tensor(q.target.values, dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
    return model

def gat_models(seeds=(0, 1, 2)):
    path = "cache/gat_models.pt"
    if os.path.exists(path):
        states = torch.load(path)
    else:
        states = [train_gat_on_synth(s).state_dict() for s in seeds]; torch.save(states, path)
    models = []
    for st in states:
        m = gnn.LinkModel(gnn.graph(SYN_CUTS[0])[0].shape[1], 64, "gat"); m.load_state_dict(st); models.append(m)
    return models

def f_gatscore(q):
    ms = gat_models()
    return pd.DataFrame({"gat_score": np.mean([gnn.score_pairs(m, q) for m in ms], 0)}, index=q.index)
