"""Навчання Schema GNN v9 для вебзастосунку без перезапису результатів дисертації.

Повторює main() зі scripts/train_gat_hetero_v9.py: ті самі дані (data/processed/tabular), граф (10 типів вузлів),
модель SchemaGNN_V9 і гіперпараметри. Відрізняється лише тим, що не пише results/*.json і TRAINING_LOG.md,
а зберігає ваги в models/gat/gat_schema_v9_webapp.pth і метрики в webapp/v9_train.json.

    python webapp/train_v9.py [seed] [епох]

Розклад OneCycleLR і раннє зупинення ті самі, що в дисертації (200 епох, patience 50); другий аргумент зупиняє
навчання раніше, на вказаній епосі, з найкращою на той момент контрольною точкою.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_gat_hetero_v9 as v9  # noqa: E402

CKPT = ROOT / "models" / "gat" / "gat_schema_v9_webapp.pth"


def load_data():
    d = ROOT / "data" / "processed" / "tabular"
    tr, va, te = (pd.read_csv(d / n) for n in ("train.csv", "validation.csv", "test.csv"))
    rich = pd.read_csv(d / "person_rich_features.csv")
    tr, va, te = (x.merge(rich, on="candidate_id", how="left").fillna(0) for x in (tr, va, te))
    return tr, va, te


def feat_dims(graph):
    return {nt: (v9.NUM_SKILLS if nt == "skill" else graph[nt].x.shape[1]) for nt in graph.node_types}


def make_model(graph, metadata):
    fd = feat_dims(graph)
    return v9.SchemaGNN_V9(metadata, fd, hidden=128, heads=4, dropout=0.50, num_layers=3, feat_mask_p=0.25,
                           raw_person_dim=fd["person"], raw_vacancy_dim=fd["vacancy"])


def main(seed: int = 42, stop: int = 200, patience: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    tr_df, va_df, te_df = load_data()
    graph, splits, metadata = v9.build_hetero_graph_v9(tr_df, va_df, te_df)
    (tr_pi, tr_vi, tr_y), (vl_pi, vl_vi, vl_y), (te_pi, te_vi, te_y) = splits["train"], splits["val"], splits["test"]
    model = make_model(graph, metadata)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("параметрів", n_params)
    pos = float(tr_y.sum()); neg = float(len(tr_y)) - pos
    crit = v9.BCEWithLogitsLossSmooth(pos_weight=torch.tensor([neg / pos]), eps=0.05)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=200, pct_start=0.1, anneal_strategy="cos")
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    best, wait, hist = 0.0, 0, []
    t0 = time.time()
    print("| Епоха | Train loss | Val loss | Train AUC | Val AUC | Найкраща Val AUC | Час епохи, с |", flush=True)
    print("|---|---|---|---|---|---|---|", flush=True)
    for ep in range(1, stop + 1):
        te0 = time.time()
        a = v9.run_epoch(model, graph, device, tr_pi, tr_vi, tr_y, crit, opt, 1024, train=True, edge_drop=0.10)
        b = v9.run_epoch(model, graph, device, vl_pi, vl_vi, vl_y, crit, opt, 1024, train=False)
        sched.step()
        hist.append({"epoch": ep, "train_loss": round(a["loss"], 5), "val_loss": round(b["loss"], 5),
                     "train_auc": round(a["auc_roc"], 5), "val_auc": round(b["auc_roc"], 5), "sec": round(time.time() - te0, 1)})
        if b["auc_roc"] > best:
            best, wait = b["auc_roc"], 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_auc": best, "seed": seed}, CKPT)
        else:
            wait += 1
        print(f"| {ep} | {a['loss']:.4f} | {b['loss']:.4f} | {a['auc_roc']:.4f} | {b['auc_roc']:.4f} | {best:.4f} | {time.time() - te0:.1f} |", flush=True)
        if patience and wait >= patience:
            print("раннє зупинення", ep)
            break
    ck = torch.load(CKPT, map_location=device)
    model.load_state_dict(ck["model_state_dict"])
    test = v9.run_epoch(model, graph, device, te_pi, te_vi, te_y, crit, opt, 1024, train=False)
    print("тест", {k: round(v, 4) for k, v in test.items()})
    out = {"seed": seed, "stopped_at": len(hist), "max_epochs": 200, "best_epoch": ck["epoch"], "best_val_auc": round(best, 6), "n_params": n_params,
           "test": {k: round(v, 6) for k, v in test.items()}, "epochs": hist, "seconds": round(time.time() - t0)}
    (ROOT / "webapp" / "v9_train.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 42, int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
