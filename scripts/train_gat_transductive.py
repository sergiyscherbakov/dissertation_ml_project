#!/usr/bin/env python3
"""
Transductive GAT — один граф на всі дані.

Ключові відмінності від попередніх версій:
1. Один граф: всі 1984 кандидати + 1499 вакансій = 3483 вузли
2. train/val/test — лише маски на ребрах, не окремі графи
3. Вузли val/test бачать сусідів з train → кращі embeddings
4. Більша модель: hidden=256, heads=8, 3 GAT шари → ~560K параметрів
5. Повна розмірність ознак: 24 candidate + 14 vacancy
"""

import json, sys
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
# Ознаки
# ─────────────────────────────────────────────────────────────

CAND_COLS = [
    'candidate_age', 'candidate_education_level', 'candidate_gpa',
    'candidate_university_rank', 'candidate_years_experience',
    'candidate_ees_score', 'candidate_internships_count',
    'candidate_projects_count', 'candidate_endorsements_count',
    'candidate_blockchain_verified', 'candidate_tokens_earned',
    'candidate_github_stars', 'candidate_github_commits',
    'candidate_publications_count', 'candidate_skills_count',
    'candidate_skill_Python', 'candidate_skill_Java',
    'candidate_skill_JavaScript', 'candidate_skill_SQL',
    'candidate_skill_ML', 'candidate_skill_Docker',
    'candidate_skill_Git', 'candidate_skill_React',
    'candidate_english_level',
]  # 24 ознаки

VAC_COLS = [
    'vacancy_position_level', 'vacancy_salary_min', 'vacancy_salary_max',
    'vacancy_required_experience', 'vacancy_company_size',
    'vacancy_company_type', 'vacancy_remote_allowed',
    'vacancy_skills_count',
    'vacancy_skill_Python', 'vacancy_skill_Java',
    'vacancy_skill_JavaScript', 'vacancy_skill_SQL',
    'vacancy_skill_ML', 'vacancy_skill_Docker',
]  # 14 ознак


# ─────────────────────────────────────────────────────────────
# Побудова ЄДИНОГО графа
# ─────────────────────────────────────────────────────────────

def build_full_graph(train_df, val_df, test_df):
    """
    Будує один граф на всі дані.

    Вузли:
      0 … N_cand-1                   — кандидати
      N_cand … N_cand+N_vac-1       — вакансії

    Ребра: всі пари (кандидат, вакансія) з усіх сплітів, bidirectional.

    Повертає:
      x           — [N_nodes, feat_dim] ознаки вузлів
      edge_index  — [2, 2*N_edges] всі ребра
      splits      — dict з {person_idx, vacancy_idx, labels} для train/val/test
    """
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # --- Унікальні id ---
    unique_cand = sorted(all_df['candidate_id'].unique())
    unique_vac  = sorted(all_df['vacancy_id'].unique())
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: len(unique_cand) + i for i, vid in enumerate(unique_vac)}

    N_cand  = len(unique_cand)
    N_vac   = len(unique_vac)
    N_nodes = N_cand + N_vac
    print(f"Вузли: {N_cand} кандидатів + {N_vac} вакансій = {N_nodes} total")

    # --- Ознаки кандидатів (агрегуємо середнє по всіх рядках кандидата) ---
    cand_feat_cols = [c for c in CAND_COLS if c in all_df.columns]
    vac_feat_cols  = [c for c in VAC_COLS  if c in all_df.columns]

    feat_dim = max(len(cand_feat_cols), len(vac_feat_cols))  # pad до max
    print(f"Ознаки: {len(cand_feat_cols)} кандидат, {len(vac_feat_cols)} вакансія → feat_dim={feat_dim}")

    # Стандартизація
    cand_scaler = StandardScaler()
    vac_scaler  = StandardScaler()

    cand_raw = all_df[cand_feat_cols].fillna(0).values.astype(np.float32)
    vac_raw  = all_df[vac_feat_cols].fillna(0).values.astype(np.float32)

    # Fit лише на train, transform на all
    n_train = len(train_df)
    cand_scaler.fit(cand_raw[:n_train])
    vac_scaler.fit(vac_raw[:n_train])

    cand_scaled = cand_scaler.transform(cand_raw)
    vac_scaled  = vac_scaler.transform(vac_raw)

    # Агрегація: середнє по рядках одного кандидата/вакансії
    cand_sum   = np.zeros((N_cand, len(cand_feat_cols)), dtype=np.float32)
    cand_count = np.zeros(N_cand, dtype=np.int32)
    vac_sum    = np.zeros((N_vac,  len(vac_feat_cols)),  dtype=np.float32)
    vac_count  = np.zeros(N_vac,  dtype=np.int32)

    for i in range(len(all_df)):
        row = all_df.iloc[i]
        ci  = cand_to_idx[row['candidate_id']]
        vi  = vac_to_idx[row['vacancy_id']] - N_cand
        cand_sum[ci]   += cand_scaled[i]
        cand_count[ci] += 1
        vac_sum[vi]    += vac_scaled[i]
        vac_count[vi]  += 1

    cand_avg = cand_sum / np.maximum(cand_count, 1)[:, None]
    vac_avg  = vac_sum  / np.maximum(vac_count,  1)[:, None]

    # Матриця ознак вузлів (pad нулями до feat_dim)
    node_feat = np.zeros((N_nodes, feat_dim), dtype=np.float32)
    node_feat[:N_cand,  :len(cand_feat_cols)] = cand_avg
    node_feat[N_cand:,  :len(vac_feat_cols)]  = vac_avg

    # --- Ребра та мітки для кожного сплінту ---
    def df_to_tensors(df):
        pi, vi, ys = [], [], []
        for _, row in df.iterrows():
            c = cand_to_idx[row['candidate_id']]
            v = vac_to_idx[row['vacancy_id']]
            pi.append(c);  vi.append(v);  ys.append(int(row['match_label']))
        return (torch.tensor(pi, dtype=torch.long),
                torch.tensor(vi, dtype=torch.long),
                torch.tensor(ys, dtype=torch.float))

    tr_pi, tr_vi, tr_y = df_to_tensors(train_df)
    vl_pi, vl_vi, vl_y = df_to_tensors(val_df)
    te_pi, te_vi, te_y = df_to_tensors(test_df)

    # Всі ребра в граф (bidirectional)
    all_src = torch.cat([tr_pi, tr_vi, vl_pi, vl_vi, te_pi, te_vi])
    all_dst = torch.cat([tr_vi, tr_pi, vl_vi, vl_pi, te_vi, te_pi])
    edge_index = torch.stack([all_src, all_dst], dim=0)

    x = torch.tensor(node_feat, dtype=torch.float)

    splits = {
        'train': (tr_pi, tr_vi, tr_y),
        'val':   (vl_pi, vl_vi, vl_y),
        'test':  (te_pi, te_vi, te_y),
    }
    return x, edge_index, splits


# ─────────────────────────────────────────────────────────────
# Модель
# ─────────────────────────────────────────────────────────────

class TransductiveGAT(nn.Module):
    """
    3-шаровий GAT з residual connections.
    hidden=256, heads=8 → ~560K параметрів.
    """

    def __init__(self, in_channels: int,
                 hidden: int = 256,
                 heads: int = 8,
                 dropout: float = 0.3):
        super().__init__()

        self.dropout = dropout

        # Вхідна проекція
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 3 GAT шари (hidden → hidden через heads)
        out_per_head = hidden // heads
        self.gat1 = GATConv(hidden, out_per_head, heads=heads, dropout=dropout, add_self_loops=True)
        self.gat2 = GATConv(hidden, out_per_head, heads=heads, dropout=dropout, add_self_loops=True)
        self.gat3 = GATConv(hidden, out_per_head, heads=heads, dropout=dropout, add_self_loops=True)

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)

        # Класифікаційна голова
        combined = hidden * 2
        self.classifier = nn.Sequential(
            nn.Linear(combined, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, x, edge_index):
        x = self.input_proj(x)

        # GAT 1
        h = self.gat1(x, edge_index)
        x = self.norm1(h + x)
        x = nn.functional.gelu(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)

        # GAT 2
        h = self.gat2(x, edge_index)
        x = self.norm2(h + x)
        x = nn.functional.gelu(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)

        # GAT 3
        h = self.gat3(x, edge_index)
        x = self.norm3(h + x)
        x = nn.functional.gelu(x)

        return x

    def forward(self, x, edge_index, person_idx, vacancy_idx):
        z = self.encode(x, edge_index)
        p_emb = z[person_idx]
        v_emb = z[vacancy_idx]
        combined = torch.cat([p_emb, v_emb], dim=-1)
        return self.classifier(combined)


# ─────────────────────────────────────────────────────────────
# Тренування
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_true, y_proba)),
    }


def run_epoch(model, x, edge_index, person_idx, vacancy_idx, labels,
              criterion, optimizer, device, batch_size, train=True):
    model.train(train)
    n    = len(labels)
    perm = torch.randperm(n) if train else torch.arange(n)

    x_dev = x.to(device)
    ei    = edge_index.to(device)

    total_loss, all_p, all_l = 0.0, [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pi  = person_idx[idx].to(device)
            vi  = vacancy_idx[idx].to(device)
            y   = labels[idx].to(device).unsqueeze(1)

            if train:
                optimizer.zero_grad()

            logits = model(x_dev, ei, pi, vi)
            loss   = criterion(logits, y)

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * len(idx)
            probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
            all_p.extend(probs)
            all_l.extend(labels[idx].numpy().flatten())

    m = compute_metrics(np.array(all_l), np.array(all_p))
    m["loss"] = total_loss / n
    return m


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    SEED       = 42
    MAX_EPOCHS = 100
    PATIENCE   = 15
    LR         = 2e-4
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 512
    HIDDEN     = 256
    HEADS      = 8
    DROPOUT    = 0.3

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    print("\nБудую єдиний граф на всі дані...")
    x, edge_index, splits = build_full_graph(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    in_channels = x.shape[1]
    print(f"x.shape = {x.shape},  edge_index.shape = {edge_index.shape}")
    print(f"Train: {len(tr_y)} пар,  pos={int(tr_y.sum())}")

    # Зважені втрати
    pos  = float(tr_y.sum())
    neg  = float(len(tr_y)) - pos
    pos_weight = torch.tensor([neg / pos]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = TransductiveGAT(in_channels, HIDDEN, HEADS, DROPOUT).to(device)

    # Підрахунок параметрів
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nПараметрів моделі: {n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss","val_loss","train_f1","val_f1","train_auc","val_auc"]}

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_transductive_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print("  TRANSDUCTIVE GAT — єдиний граф")
    print(f"{'='*65}")

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, x, edge_index, tr_pi, tr_vi, tr_y,
                       criterion, optimizer, device, BATCH_SIZE, train=True)
        vl = run_epoch(model, x, edge_index, vl_pi, vl_vi, vl_y,
                       criterion, optimizer, device, BATCH_SIZE, train=False)
        scheduler.step()

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(vl["loss"])
        history["train_f1"].append(tr["f1"])
        history["val_f1"].append(vl["f1"])
        history["train_auc"].append(tr["auc_roc"])
        history["val_auc"].append(vl["auc_roc"])

        improved = vl["auc_roc"] > best_val_auc
        if improved:
            best_val_auc = vl["auc_roc"]
            patience_cnt = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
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

    # Тест
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = run_epoch(model, x, edge_index, te_pi, te_vi, te_y,
                       criterion, optimizer, device, BATCH_SIZE, train=False)

    print(f"\n{'='*65}")
    print("  РЕЗУЛЬТАТИ НА ТЕСТІ")
    print(f"{'='*65}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s}: {test_m[k]:.4f}")

    # Порівняння
    prev = {"accuracy": 0.7487, "f1": 0.7234, "precision": 0.8559,
            "recall": 0.6264, "auc_roc": 0.8193}
    print(f"\n{'='*65}")
    print(f"  {'Метрика':12s} {'Ізольований GAT':>18} {'Transductive GAT':>18}")
    print(f"  {'-'*50}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        delta = test_m[k] - prev[k]
        sign  = "+" if delta >= 0 else ""
        print(f"  {k:12s} {prev[k]:>18.4f} {test_m[k]:>18.4f}  ({sign}{delta:.4f})")

    # Збереження
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    test_m["n_params"] = n_params
    test_m["model"] = "TransductiveGAT"
    test_m["hidden"] = HIDDEN
    test_m["heads"]  = HEADS

    with open(out_dir / "transductive_gat_test_results.json", "w") as f:
        json.dump(test_m, f, indent=2)
    with open(out_dir / "transductive_gat_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Результати збережено в results/")
    return test_m


if __name__ == "__main__":
    main()
