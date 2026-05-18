#!/usr/bin/env python3
"""
ВИПРАВЛЕНИЙ скрипт навчання GAT-моделі.

Виправлені помилки порівняно з train_gat.py:
1. Використовує реальні табличні ознаки замість torch.randn()
2. Будує повний граф один раз, а не для кожного зразка
3. Правильна побудова батчів (маски)
4. Gradient clipping
5. BCEWithLogitsLoss (без sigmoid у моделі)
6. Правильна нормалізація ознак

Автор: Sergiy Scherbakov
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, precision_score, recall_score)


# ─────────────────────────────────────────────────────────────
# 1. ДАНІ — будуємо граф з реальних ознак
# ─────────────────────────────────────────────────────────────

CANDIDATE_COLS = [
    'candidate_age', 'candidate_education_level', 'candidate_gpa',
    'candidate_university_rank', 'candidate_years_experience',
    'candidate_ees_score', 'candidate_internships_count',
    'candidate_projects_count', 'candidate_blockchain_verified',
    'candidate_endorsements_count', 'candidate_tokens_earned',
    'candidate_github_stars', 'candidate_github_commits',
    'candidate_skill_python', 'candidate_skill_java',
    'candidate_skill_javascript', 'candidate_skill_sql',
    'candidate_skill_ml', 'candidate_skill_docker',
    'candidate_skill_git', 'candidate_skill_react',
    'candidate_english_level',
]

VACANCY_COLS = [
    'vacancy_position_level', 'vacancy_salary_min', 'vacancy_salary_max',
    'vacancy_required_experience', 'vacancy_company_size',
    'vacancy_company_type', 'vacancy_remote_allowed',
    'vacancy_required_python', 'vacancy_required_java',
    'vacancy_required_javascript', 'vacancy_required_sql',
    'vacancy_required_ml', 'vacancy_required_docker',
    'vacancy_required_skills_count',
]


def build_graph_data(df: pd.DataFrame,
                     cand_scaler: StandardScaler,
                     vac_scaler: StandardScaler,
                     fit: bool = False,
                     feature_dim: int = 64):
    """
    Будує PyG Data object з табличних ознак.

    Вузли:
      0 … N_cand-1          — кандидати
      N_cand … N_cand+N_vac-1  — вакансії

    Ребра: bidirectional між кожною парою кандидат-вакансія.
    Ознаки вузлів: реальні (стандартизовані) + linear projection до feature_dim.
    """
    # --- Відбір ознак з DataFrame ---
    cand_feat_cols = [c for c in CANDIDATE_COLS if c in df.columns]
    vac_feat_cols  = [c for c in VACANCY_COLS  if c in df.columns]

    cand_raw = df[cand_feat_cols].fillna(0).values.astype(np.float32)
    vac_raw  = df[vac_feat_cols].fillna(0).values.astype(np.float32)

    if fit:
        cand_scaled = cand_scaler.fit_transform(cand_raw)
        vac_scaled  = vac_scaler.fit_transform(vac_raw)
    else:
        cand_scaled = cand_scaler.transform(cand_raw)
        vac_scaled  = vac_scaler.transform(vac_raw)

    n_samples = len(df)

    # Унікальні кандидати та вакансії
    unique_cand = df['candidate_id'].unique()
    unique_vac  = df['vacancy_id'].unique()
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: len(cand_to_idx) + i for i, vid in enumerate(unique_vac)}

    N_cand = len(unique_cand)
    N_vac  = len(unique_vac)
    N_nodes = N_cand + N_vac

    # Матриця ознак вузлів (заповнюємо реальними ознаками)
    # Обидва типи вузлів мають різну кількість ознак → pad до max
    max_feat = max(len(cand_feat_cols), len(vac_feat_cols))
    node_feat_mat = np.zeros((N_nodes, max_feat), dtype=np.float32)

    # Кандидати: агрегуємо середнє по всіх рядках кандидата
    cand_sum   = np.zeros((N_cand, len(cand_feat_cols)), dtype=np.float32)
    cand_count = np.zeros(N_cand, dtype=np.int32)
    vac_sum    = np.zeros((N_vac,  len(vac_feat_cols)),  dtype=np.float32)
    vac_count  = np.zeros(N_vac, dtype=np.int32)

    for row_i, row in df.iterrows():
        ci = cand_to_idx.get(row['candidate_id'])
        vi = vac_to_idx.get(row['vacancy_id'])
        if ci is not None:
            cand_sum[ci]   += cand_scaled[list(df.index).index(row_i) if hasattr(df.index[0], '__index__') else row_i]
            cand_count[ci] += 1
        if vi is not None:
            real_vi = vi - N_cand
            vac_sum[real_vi]   += vac_scaled[list(df.index).index(row_i) if hasattr(df.index[0], '__index__') else row_i]
            vac_count[real_vi] += 1

    # Повторний, простіший підхід — за позицією в reset_index DataFrame
    df_reset = df.reset_index(drop=True)
    cand_sum[:]   = 0
    cand_count[:] = 0
    vac_sum[:]    = 0
    vac_count[:]  = 0

    for i in range(len(df_reset)):
        row  = df_reset.iloc[i]
        ci   = cand_to_idx.get(row['candidate_id'])
        vi_k = vac_to_idx.get(row['vacancy_id'])
        if ci is not None:
            cand_sum[ci]   += cand_scaled[i]
            cand_count[ci] += 1
        if vi_k is not None:
            real_vi = vi_k - N_cand
            vac_sum[real_vi]   += vac_scaled[i]
            vac_count[real_vi] += 1

    # Середнє
    cand_count = np.maximum(cand_count, 1)
    vac_count  = np.maximum(vac_count,  1)
    cand_avg = cand_sum / cand_count[:, None]
    vac_avg  = vac_sum  / vac_count[:, None]

    node_feat_mat[:N_cand,  :len(cand_feat_cols)] = cand_avg
    node_feat_mat[N_cand:N_cand + N_vac, :len(vac_feat_cols)] = vac_avg

    # Ребра
    edges_src, edges_dst = [], []
    person_indices, vacancy_indices, labels = [], [], []

    for i in range(len(df_reset)):
        row = df_reset.iloc[i]
        ci  = cand_to_idx.get(row['candidate_id'])
        vi  = vac_to_idx.get(row['vacancy_id'])
        if ci is None or vi is None:
            continue
        edges_src += [ci, vi]
        edges_dst += [vi, ci]
        person_indices.append(ci)
        vacancy_indices.append(vi)
        labels.append(int(row['match_label']))

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    x          = torch.tensor(node_feat_mat, dtype=torch.float)

    return (x, edge_index,
            torch.tensor(person_indices, dtype=torch.long),
            torch.tensor(vacancy_indices, dtype=torch.long),
            torch.tensor(labels, dtype=torch.float),
            cand_to_idx, vac_to_idx)


# ─────────────────────────────────────────────────────────────
# 2. МОДЕЛЬ
# ─────────────────────────────────────────────────────────────

class ImprovedGAT(nn.Module):
    """
    GAT для матчингу кандидат-вакансія з реальними ознаками.
    Без sigmoid на виходах (використовується BCEWithLogitsLoss).
    """

    def __init__(self, in_channels: int, hidden: int = 128,
                 heads: int = 4, dropout: float = 0.3):
        super().__init__()

        # Проекція вхідних ознак до hidden розміру
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # GAT layers
        self.gat1 = GATConv(hidden, hidden // heads, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden, hidden // heads, heads=heads, dropout=dropout)

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

        # Класифікаційні голови (без sigmoid — BCEWithLogitsLoss)
        combined = hidden * 2
        self.skills_head      = nn.Sequential(nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, 1))
        self.experience_head  = nn.Sequential(nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, 1))
        self.education_head   = nn.Sequential(nn.Linear(combined, 32), nn.ReLU(), nn.Linear(32, 1))
        self.overall_head     = nn.Sequential(nn.Linear(combined, 64), nn.ReLU(),
                                              nn.Dropout(dropout), nn.Linear(64, 1))

        self.head_weights = nn.Parameter(torch.ones(4))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, person_idx, vacancy_idx):
        # Проекція
        x = self.input_proj(x)

        # GAT 1
        x_res = x
        x = self.gat1(x, edge_index)
        x = self.norm1(x + x_res)
        x = self.dropout(torch.relu(x))

        # GAT 2
        x_res = x
        x = self.gat2(x, edge_index)
        x = self.norm2(x + x_res)
        x = self.dropout(torch.relu(x))

        # Embeddings
        p_emb = x[person_idx]   # [B, hidden]
        v_emb = x[vacancy_idx]  # [B, hidden]
        combined = torch.cat([p_emb, v_emb], dim=-1)  # [B, hidden*2]

        # Multi-head predictions (logits)
        s = self.skills_head(combined)
        e = self.experience_head(combined)
        d = self.education_head(combined)
        o = self.overall_head(combined)

        all_scores = torch.cat([s, e, d, o], dim=-1)        # [B, 4]
        w = torch.softmax(self.head_weights, dim=0)
        logits = (all_scores * w).sum(dim=-1, keepdim=True) # [B, 1]

        return logits


# ─────────────────────────────────────────────────────────────
# 3. ТРЕНУВАННЯ
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "auc_roc":   roc_auc_score(y_true, y_proba),
    }


def train_one_epoch(model, x, edge_index, person_idx, vacancy_idx, labels,
                    optimizer, criterion, device, batch_size=256):
    model.train()
    n = len(labels)
    perm = torch.randperm(n)
    total_loss, all_p, all_l = 0.0, [], []

    x = x.to(device)
    edge_index = edge_index.to(device)

    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        pi  = person_idx[idx].to(device)
        vi  = vacancy_idx[idx].to(device)
        y   = labels[idx].to(device).unsqueeze(1)

        optimizer.zero_grad()
        logits = model(x, edge_index, pi, vi)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(idx)
        probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
        all_p.extend(probs)
        all_l.extend(labels[idx].numpy().flatten())

    avg_loss = total_loss / n
    metrics  = compute_metrics(np.array(all_l), np.array(all_p))
    metrics["loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate_epoch(model, x, edge_index, person_idx, vacancy_idx, labels,
                   criterion, device, batch_size=512):
    model.eval()
    n = len(labels)
    total_loss, all_p, all_l = 0.0, [], []

    x = x.to(device)
    edge_index = edge_index.to(device)

    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        pi  = person_idx[idx].to(device)
        vi  = vacancy_idx[idx].to(device)
        y   = labels[idx].to(device).unsqueeze(1)

        logits = model(x, edge_index, pi, vi)
        loss   = criterion(logits, y)

        total_loss += loss.item() * len(idx)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        all_p.extend(probs)
        all_l.extend(labels[idx].numpy().flatten())

    avg_loss = total_loss / n
    metrics  = compute_metrics(np.array(all_l), np.array(all_p))
    metrics["loss"] = avg_loss
    return metrics


# ─────────────────────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────────────────────

def main():
    SEED        = 42
    MAX_EPOCHS  = 60
    PATIENCE    = 10
    LR          = 3e-4
    BATCH_SIZE  = 256
    HIDDEN      = 128
    HEADS       = 4
    DROPOUT     = 0.3

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    print("Будую граф навчальних даних...")
    cand_scaler = StandardScaler()
    vac_scaler  = StandardScaler()

    (x_tr, ei_tr, pi_tr, vi_tr, y_tr,
     cand_map_tr, vac_map_tr) = build_graph_data(
        train_df, cand_scaler, vac_scaler, fit=True)

    print("Будую граф валідаційних даних...")
    (x_val, ei_val, pi_val, vi_val, y_val,
     _, _) = build_graph_data(val_df, cand_scaler, vac_scaler, fit=False)

    print("Будую граф тестових даних...")
    (x_te, ei_te, pi_te, vi_te, y_te,
     _, _) = build_graph_data(test_df, cand_scaler, vac_scaler, fit=False)

    in_channels = x_tr.shape[1]
    print(f"in_channels = {in_channels}, train nodes = {x_tr.shape[0]}")
    print(f"Train samples: {len(y_tr)}, pos: {y_tr.sum().int()}")

    # Зважена функція втрат
    pos_count = float(y_tr.sum())
    neg_count = float(len(y_tr)) - pos_count
    pos_weight = torch.tensor([neg_count / pos_count]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model     = ImprovedGAT(in_channels, HIDDEN, HEADS, DROPOUT).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    best_val_auc = 0.0
    patience_cnt = 0
    history      = {k: [] for k in
                    ["train_loss","val_loss","train_f1","val_f1","train_auc","val_auc"]}

    print(f"\n{'='*60}")
    print("  НАВЧАННЯ ВИПРАВЛЕНОГО GAT")
    print(f"{'='*60}")

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = train_one_epoch(model, x_tr, ei_tr, pi_tr, vi_tr, y_tr,
                             optimizer, criterion, device, BATCH_SIZE)
        vl = evaluate_epoch(model, x_val, ei_val, pi_val, vi_val, y_val,
                            criterion, device)
        scheduler.step()

        for k in ["loss", "f1"]:
            history[f"train_{k}"].append(tr[k])
            history[f"val_{k}"].append(vl[k])
        history["train_auc"].append(tr["auc_roc"])
        history["val_auc"].append(vl["auc_roc"])

        improved = vl["auc_roc"] > best_val_auc
        if improved:
            best_val_auc = vl["auc_roc"]
            patience_cnt = 0
            ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_improved_best.pth"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_auc": best_val_auc}, ckpt_path)
            tag = " *"
        else:
            patience_cnt += 1
            tag = ""

        print(f"Epoch {epoch:3d}/{MAX_EPOCHS}  "
              f"loss={tr['loss']:.4f}/{vl['loss']:.4f}  "
              f"F1={tr['f1']:.4f}/{vl['f1']:.4f}  "
              f"AUC={tr['auc_roc']:.4f}/{vl['auc_roc']:.4f}{tag}")

        if patience_cnt >= PATIENCE:
            print(f"Early stopping на epoch {epoch}")
            break

    # Фінальне тестування
    print(f"\n{'='*60}")
    print("  РЕЗУЛЬТАТИ НА ТЕСТОВОМУ НАБОРІ")
    print(f"{'='*60}")

    # Завантажуємо кращу модель
    ckpt = torch.load(PROJECT_ROOT / "models" / "gat" / "gat_improved_best.pth",
                      map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_m = evaluate_epoch(model, x_te, ei_te, pi_te, vi_te, y_te,
                            criterion, device)

    print(f"  Accuracy:  {test_m['accuracy']:.4f}")
    print(f"  F1:        {test_m['f1']:.4f}")
    print(f"  Precision: {test_m['precision']:.4f}")
    print(f"  Recall:    {test_m['recall']:.4f}")
    print(f"  AUC-ROC:   {test_m['auc_roc']:.4f}")

    # Збереження
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    with open(out_dir / "improved_gat_test_results.json", "w") as f:
        json.dump(test_m, f, indent=2)

    with open(out_dir / "improved_gat_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Результати збережено в results/")

    # Порівняння
    print(f"\n{'='*60}")
    print("  ПОРІВНЯННЯ: СТАРИЙ vs НОВИЙ GAT")
    print(f"{'='*60}")
    print(f"  {'Метрика':12s} {'Старий GAT':>12} {'Новий GAT':>12}")
    print(f"  {'-'*40}")
    old = {"accuracy": 0.5247, "f1": 0.6879, "auc_roc": 0.5147,
           "precision": 0.5247, "recall": 0.9987}
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s} {old[k]:>12.4f} {test_m[k]:>12.4f}")

    return test_m


if __name__ == "__main__":
    main()
