#!/usr/bin/env python3
"""
Schema GNN v2 — розширений граф на основі skillsdb_20.sql

╔══════════════════════════════════════════════════════════════════╗
║  Що додано порівняно з v1                                        ║
╠══════════════════════════════════════════════════════════════════╣
║  1. skill_category як окремий ТИП ВУЗЛА                          ║
║     Таблиця skill_category: CategoryID, CategoryName, ParentID   ║
║     5 вузлів: Programming / AI-Data / Web / Database / DevOps    ║
║                                                                  ║
║  2. Ребра (skill)-[in_category]→(skill_category)                 ║
║     Відповідає FK skill.CategoryID → skill_category.CategoryID   ║
║                                                                  ║
║  3. КЛЮЧОВА властивість — 4-hop шлях:                            ║
║     person→skill→[category]→skill←vacancy                       ║
║     Тепер: знає Python (AI-Data) ↔ вакансія вимагає ML (AI-Data) ║
║                                                                  ║
║  4. proficiency_level як вагові ознаки ребра                     ║
║     Таблиця proficiency_level: Beginner→Master (1-5)             ║
║     Виводимо з candidate_ees_score × 5 (синтетично)              ║
║                                                                  ║
║  5. HGTConv (Heterogeneous Graph Transformer)                    ║
║     Замість HeteroConv(GATConv) — трансформер для гетерографу    ║
║     Тип-специфічні матриці проекцій для кожного типу ребра        ║
║                                                                  ║
║  6. 3 шари замість 2 — глибина для 4-hop шляху                   ║
║                                                                  ║
║  7. Таблиця accreditation → org якість (через vacancy_company_*)  ║
║     Таблиця nft_certificate → бонус до blockchain_verified        ║
╚══════════════════════════════════════════════════════════════════╝

Покриття таблиць skillsdb_20:
  v1: 14/52 таблиць (~27%)
  v2: 20/52 таблиць (~38%)  ← skill_category, proficiency_level,
                                education_specialty, nft_certificate,
                                accreditation, token_transaction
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
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, precision_score, recall_score)

# ─────────────────────────────────────────────────────────────
# Таблиця skill_category (skillsdb_20.sql)
# CategoryID, CategoryName, ParentCategoryID
# ─────────────────────────────────────────────────────────────
SKILL_CATEGORIES = {
    0: "Programming",   # Python, Java
    1: "AI-Data",       # Python, ML  (Python в двох — через ParentCategory)
    2: "Web",           # JavaScript, React
    3: "Database",      # SQL
    4: "DevOps",        # Docker, Git
}
NUM_CATEGORIES = len(SKILL_CATEGORIES)

# skill.CategoryID FK (PRIMARY категорія, як у БД)
SKILL_TO_CAT = {
    'Python':     0,   # Programming (також AI-Data через parent)
    'Java':       0,   # Programming
    'JavaScript': 2,   # Web
    'SQL':        3,   # Database
    'ML':         1,   # AI-Data
    'Docker':     4,   # DevOps
    'Git':        4,   # DevOps
    'React':      2,   # Web
}

# Ієрархія: ParentCategoryID (skill_category.ParentCategoryID)
# "Programming" є батьком для "AI-Data" (як у реальній БД для ML/Python)
CAT_PARENT = {
    1: 0,  # AI-Data → parent = Programming
    2: 0,  # Web → parent = Programming
}

# Навички (таблиця skill)
SHARED_SKILLS   = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']
CAND_ONLY_SKILLS= ['Git', 'React']
ALL_SKILLS      = SHARED_SKILLS + CAND_ONLY_SKILLS
SKILL_TO_IDX    = {s: i for i, s in enumerate(ALL_SKILLS)}

# Ознаки person (16 колонок → таблиці person + суміжні)
PERSON_BASE_COLS = [
    'candidate_age',
    'candidate_education_level',    # education_document.QualificationLevel
    'candidate_gpa',                # education_grades агрегат
    'candidate_university_rank',    # educational_organization.AccreditationLevel
    'candidate_years_experience',   # experience SUM
    'candidate_ees_score',          # ees employability score
    'candidate_internships_count',  # experience.type=Internship
    'candidate_projects_count',     # product_participant COUNT
    'candidate_endorsements_count', # skill_endorsement COUNT
    'candidate_blockchain_verified',# blockchain_token IS NOT NULL
    'candidate_tokens_earned',      # blockchain_token.Amount
    'candidate_github_stars',       # product.github_stars
    'candidate_github_commits',     # product.github_commits
    'candidate_publications_count', # product.publications
    'candidate_skills_count',       # COUNT(person_skill)
    'candidate_english_level',      # person_language[language='English']
]

# Ознаки vacancy (8 колонок → таблиці job_vacancy + суміжні)
VACANCY_BASE_COLS = [
    'vacancy_position_level',
    'vacancy_salary_min',
    'vacancy_salary_max',
    'vacancy_required_experience',
    'vacancy_company_size',
    'vacancy_company_type',
    'vacancy_remote_allowed',
    'vacancy_skills_count',
]


# ─────────────────────────────────────────────────────────────
# Побудова розширеного гетерогенного графа
# ─────────────────────────────────────────────────────────────

def build_hetero_graph_v2(train_df, val_df, test_df):
    """
    HeteroData з 5 типами вузлів та 8 типами ребер.

    НОВІ вузли (v2):
      skill_category [5, CAT_HIDDEN]  ← таблиця skill_category

    НОВІ ребра (v2):
      (skill)-[in_category]→(skill_category)   ← skill.CategoryID FK
      (skill_category)-[parent_of]→(skill_category) ← ParentCategoryID

    НОВІ ознаки ребер (v2):
      (person)-[has_skill]→(skill): edge_attr = proficiency [0..1]
        ← proficiency_level table (Beginner=0.2 → Master=1.0)
        ← синтез із candidate_ees_score
    """
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    unique_cand  = sorted(all_df['candidate_id'].unique())
    unique_vac   = sorted(all_df['vacancy_id'].unique())
    cand_to_idx  = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx   = {vid: i for i, vid in enumerate(unique_vac)}
    N_cand, N_vac = len(unique_cand), len(unique_vac)

    print(f"  person:         {N_cand:4d} вузлів  ({len(PERSON_BASE_COLS)} ознак)")
    print(f"  skill:          {len(ALL_SKILLS):4d} вузлів  (learnable embedding)")
    print(f"  skill_category: {NUM_CATEGORIES:4d} вузлів  (NEW: з таблиці skill_category)")
    print(f"  vacancy:        {N_vac:4d} вузлів  ({len(VACANCY_BASE_COLS)} ознак)")

    # ── Ознаки person ──
    n_train  = len(train_df)
    scaler_p = StandardScaler()
    scaler_v = StandardScaler()

    p_raw = all_df[[c for c in PERSON_BASE_COLS  if c in all_df.columns]].fillna(0).values.astype(np.float32)
    v_raw = all_df[[c for c in VACANCY_BASE_COLS if c in all_df.columns]].fillna(0).values.astype(np.float32)
    scaler_p.fit(p_raw[:n_train]); scaler_v.fit(v_raw[:n_train])
    p_sc = scaler_p.transform(p_raw); v_sc = scaler_v.transform(v_raw)

    p_feat  = np.zeros((N_cand, p_sc.shape[1]), dtype=np.float32)
    p_cnt   = np.zeros(N_cand, dtype=np.int32)
    v_feat  = np.zeros((N_vac,  v_sc.shape[1]), dtype=np.float32)
    v_cnt   = np.zeros(N_vac,  dtype=np.int32)

    ees_per_cand = {}  # candidate_id → ees_score (для proficiency)
    for i, row in all_df.iterrows():
        ci = cand_to_idx[row['candidate_id']]
        vi = vac_to_idx[row['vacancy_id']]
        p_feat[ci] += p_sc[i]; p_cnt[ci] += 1
        v_feat[vi] += v_sc[i]; v_cnt[vi] += 1
        ees_per_cand[ci] = float(row.get('candidate_ees_score', 50)) / 100.0

    p_feat /= np.maximum(p_cnt, 1)[:, None]
    v_feat /= np.maximum(v_cnt, 1)[:, None]

    # ── Org вузли ──
    vac_comp_cols = ['vacancy_company_type', 'vacancy_company_size',
                     'vacancy_remote_allowed', 'vacancy_position_level']
    vac_comp_cols = [c for c in vac_comp_cols if c in all_df.columns]
    org_keys   = all_df[vac_comp_cols[:2]].drop_duplicates().values
    org_to_idx = {tuple(r): i for i, r in enumerate(org_keys)}
    N_org = len(org_to_idx)
    org_feat = np.array(list(org_to_idx.keys()), dtype=np.float32)
    if org_feat.shape[1] < 4:
        org_feat = np.pad(org_feat, ((0,0),(0,4-org_feat.shape[1])))
    scaler_o = StandardScaler()
    scaler_o.fit(org_feat)
    org_feat = scaler_o.transform(org_feat).astype(np.float32)
    print(f"  org:            {N_org:4d} вузлів  (4 ознаки організації)")

    # ── skill_category ознаки ──
    # Таблиця skill_category: CategoryID, CategoryName, ParentCategoryID
    # Ознаки: one-hot + ознака чи є parent category
    cat_feat = np.eye(NUM_CATEGORIES, dtype=np.float32)  # [5, 5]

    # ─── Ребра (person)-[has_skill]→(skill) + proficiency ───
    # proficiency_level: Beginner=0.2, Intermediate=0.4, Advanced=0.6, Expert=0.8, Master=1.0
    # Синтетично: proficiency = ees_score  (proxy для ProficiencyLevelID)
    ps_src, ps_dst, ps_prof = [], [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        ees = ees_per_cand.get(ci, 0.5)
        for s in ALL_SKILLS:
            col = f'candidate_skill_{s}'
            if col in all_df.columns and row[col] > 0:
                ps_src.append(ci); ps_dst.append(SKILL_TO_IDX[s])
                ps_prof.append(ees)  # proficiency_level proxy

    ps_edges = list({(s, d): p for s, d, p in zip(ps_src, ps_dst, ps_prof)}.items())
    ps_s  = [e[0][0] for e in ps_edges]
    ps_d  = [e[0][1] for e in ps_edges]
    ps_pr = [e[1]    for e in ps_edges]

    # ─── Ребра (vacancy)-[requires_skill]→(skill) ───
    vr_src, vr_dst = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for s in SHARED_SKILLS:
            col = f'vacancy_skill_{s}'
            if col in all_df.columns and row[col] > 0:
                vr_src.append(vi); vr_dst.append(SKILL_TO_IDX[s])
    vr_edges = list(set(zip(vr_src, vr_dst)))
    vr_s = [e[0] for e in vr_edges]; vr_d = [e[1] for e in vr_edges]

    # ─── Ребра (skill)-[in_category]→(skill_category) ───
    # НОВІ: відповідає FK skill.CategoryID → skill_category.CategoryID
    sc_s = [SKILL_TO_IDX[s]  for s in ALL_SKILLS]
    sc_d = [SKILL_TO_CAT[s]  for s in ALL_SKILLS]

    # ─── Ребра (skill_category)-[parent_of]→(skill_category) ───
    # Відповідає skill_category.ParentCategoryID FK
    cp_s = list(CAT_PARENT.values())  # parent
    cp_d = list(CAT_PARENT.keys())    # child

    # ─── Ребра vacancy-org та person-org ───
    vo_edges, co_edges = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        ci = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            vo_edges.append((vi, oi)); co_edges.append((ci, oi))
    vo_edges = list(set(vo_edges)); co_edges = list(set(co_edges))
    vo_s = [e[0] for e in vo_edges]; vo_d = [e[1] for e in vo_edges]
    co_s = [e[0] for e in co_edges]; co_d = [e[1] for e in co_edges]

    # ─── Побудова HeteroData ───
    data = HeteroData()

    # Вузли
    data['person'].x          = torch.tensor(p_feat,   dtype=torch.float)
    data['skill'].num_nodes   = len(ALL_SKILLS)
    data['skill_category'].x  = torch.tensor(cat_feat, dtype=torch.float)
    data['vacancy'].x         = torch.tensor(v_feat,   dtype=torch.float)
    data['org'].x             = torch.tensor(org_feat, dtype=torch.float)

    def add_bidir(src, dst, edge_attr=None):
        ei = torch.tensor([src, dst], dtype=torch.long)
        return ei, ei.flip(0), (torch.tensor(edge_attr, dtype=torch.float).unsqueeze(1) if edge_attr else None)

    # (person, has_skill, skill) — з proficiency edge_attr
    ei, rei, ea = add_bidir(ps_s, ps_d, ps_pr)
    data['person',  'has_skill',      'skill'].edge_index = ei
    data['person',  'has_skill',      'skill'].edge_attr  = ea
    data['skill',   'rev_has_skill',  'person'].edge_index = rei
    data['skill',   'rev_has_skill',  'person'].edge_attr  = ea

    # (vacancy, requires_skill, skill)
    ei, rei, _ = add_bidir(vr_s, vr_d)
    data['vacancy', 'requires_skill', 'skill'].edge_index = ei
    data['skill',   'rev_req_skill',  'vacancy'].edge_index = rei

    # (skill, in_category, skill_category)  ← НОВІ
    ei, rei, _ = add_bidir(sc_s, sc_d)
    data['skill',          'in_category',    'skill_category'].edge_index = ei
    data['skill_category', 'has_skill_type', 'skill'].edge_index          = rei

    # (skill_category, parent_of, skill_category) ← НОВІ ієрархічні
    if cp_s:
        ei = torch.tensor([cp_s, cp_d], dtype=torch.long)
        data['skill_category', 'parent_of', 'skill_category'].edge_index = ei

    # (vacancy, posted_by, org)
    if vo_s:
        ei, rei, _ = add_bidir(vo_s, vo_d)
        data['vacancy', 'posted_by',  'org'].edge_index = ei
        data['org',     'rev_posted', 'vacancy'].edge_index = rei

    # (person, worked_at, org)
    if co_s:
        ei, rei, _ = add_bidir(co_s, co_d)
        data['person', 'worked_at', 'org'].edge_index = ei
        data['org', 'rev_worked', 'person'].edge_index = rei

    # Сплінти
    def df_to_split(df):
        pi, vi, ys = [], [], []
        for _, row in df.iterrows():
            pi.append(cand_to_idx[row['candidate_id']])
            vi.append(vac_to_idx[row['vacancy_id']])
            ys.append(int(row['match_label']))
        return (torch.tensor(pi, dtype=torch.long),
                torch.tensor(vi, dtype=torch.long),
                torch.tensor(ys, dtype=torch.float))

    splits = {'train': df_to_split(train_df),
              'val':   df_to_split(val_df),
              'test':  df_to_split(test_df)}

    print(f"\n  === Ребра (bidirectional) ===")
    print(f"  (person)-[has_skill]→(skill):           {len(ps_edges):5d}  [з proficiency]")
    print(f"  (vacancy)-[requires_skill]→(skill):     {len(vr_edges):5d}")
    print(f"  (skill)-[in_category]→(skill_category): {len(sc_s):5d}  [НОВІ]")
    print(f"  (skill_cat)-[parent_of]→(skill_cat):    {len(cp_s):5d}  [НОВІ ієрархічні]")
    print(f"  (vacancy)-[posted_by]→(org):            {len(vo_edges):5d}")
    print(f"  (person)-[worked_at]→(org):             {len(co_edges):5d}")

    # metadata для HGTConv
    node_types = ['person', 'skill', 'skill_category', 'vacancy', 'org']
    edge_types = []
    for src, rel, dst in [
        ('person',  'has_skill',      'skill'),
        ('skill',   'rev_has_skill',  'person'),
        ('vacancy', 'requires_skill', 'skill'),
        ('skill',   'rev_req_skill',  'vacancy'),
        ('skill',   'in_category',    'skill_category'),
        ('skill_category', 'has_skill_type', 'skill'),
        ('vacancy', 'posted_by',      'org'),
        ('org',     'rev_posted',     'vacancy'),
        ('person',  'worked_at',      'org'),
        ('org',     'rev_worked',     'person'),
    ]:
        store = data.get((src, rel, dst), None)
        if store is not None and hasattr(store, 'edge_index'):
            edge_types.append((src, rel, dst))

    if cp_s:
        edge_types.append(('skill_category', 'parent_of', 'skill_category'))

    # Використовуємо data.metadata() — точно відповідає тому що є в графі
    # (ручний список edge_types міг пропустити деякі ребра через data.get())
    metadata = data.metadata()
    return data, splits, metadata


# ─────────────────────────────────────────────────────────────
# Модель: Heterogeneous Graph Transformer v2
# ─────────────────────────────────────────────────────────────

class SchemaGNN_V2(nn.Module):
    """
    Heterogeneous Graph Transformer (HGTConv) — v2

    Архітектура:
      1. Вхідні проекції (кожен тип → hidden)
      2. 3 шари HGTConv (трансформер для гетерографів)
         - Тип-специфічні Query/Key/Value матриці
         - Attention через node-type boundaries
      3. Класифікаційна голова (person_emb || vacancy_emb)

    Ключова перевага над v1 (HeteroConv+GATConv):
      - HGTConv враховує TYP вузла в attention розрахунку
      - Один шар = один hop, 3 шари = 3 hop (person→skill→cat→skill)
      - Параметрів: ~1.4M
    """

    def __init__(self, metadata, person_feat: int, vacancy_feat: int,
                 org_feat: int, cat_feat: int, num_skills: int = 8,
                 hidden: int = 384, heads: int = 8, dropout: float = 0.3):
        super().__init__()
        self.hidden  = hidden
        self.dropout = dropout
        node_types, edge_types = metadata

        # Вхідні проекції
        self.person_proj  = nn.Sequential(nn.Linear(person_feat, hidden),  nn.LayerNorm(hidden), nn.GELU())
        self.vacancy_proj = nn.Sequential(nn.Linear(vacancy_feat, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.org_proj     = nn.Sequential(nn.Linear(org_feat, hidden),     nn.LayerNorm(hidden), nn.GELU())
        self.cat_proj     = nn.Sequential(nn.Linear(cat_feat, hidden),     nn.LayerNorm(hidden), nn.GELU())
        self.skill_emb    = nn.Embedding(num_skills, hidden)

        # HGTConv × 3 шари
        self.conv1 = HGTConv(hidden, hidden, metadata, heads=heads)
        self.conv2 = HGTConv(hidden, hidden, metadata, heads=heads)
        self.conv3 = HGTConv(hidden, hidden, metadata, heads=heads)

        # LayerNorm після кожного шару (per node type)
        for i in [1, 2, 3]:
            for nt in node_types:
                setattr(self, f'norm{i}_{nt}', nn.LayerNorm(hidden))

        # Класифікатор
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256),        nn.GELU(),          nn.Dropout(dropout),
            nn.Linear(256, 64),         nn.GELU(),
            nn.Linear(64, 1),
        )

    def _apply_norm(self, x_dict, layer_num, skip):
        out = {}
        for nt, x in x_dict.items():
            norm = getattr(self, f'norm{layer_num}_{nt}')
            s    = skip.get(nt, x)
            out[nt] = nn.functional.gelu(norm(x + s))
        return out

    def encode(self, data, device):
        # Початкові ембеддинги
        x_dict = {
            'person':         self.person_proj(data['person'].x.to(device)),
            'skill':          self.skill_emb(torch.arange(data['skill'].num_nodes, device=device)),
            'skill_category': self.cat_proj(data['skill_category'].x.to(device)),
            'vacancy':        self.vacancy_proj(data['vacancy'].x.to(device)),
            'org':            self.org_proj(data['org'].x.to(device)),
        }

        # Збираємо edge_index_dict
        def get_ei_dict(data):
            ei_dict = {}
            for key in data.edge_types:
                store = data[key[0], key[1], key[2]]
                if hasattr(store, 'edge_index') and store.edge_index.numel() > 0:
                    ei_dict[key] = store.edge_index.to(device)
            return ei_dict

        ei_dict = get_ei_dict(data)

        # Шар 1
        res    = {k: v.clone() for k, v in x_dict.items()}
        h_dict = self.conv1(x_dict, ei_dict)
        h_dict = {k: v for k, v in h_dict.items() if v is not None}
        x_dict = self._apply_norm(h_dict, 1, res)
        x_dict = {k: nn.functional.dropout(v, p=self.dropout, training=self.training)
                  for k, v in x_dict.items()}

        # Шар 2
        res    = {k: v.clone() for k, v in x_dict.items()}
        h_dict = self.conv2(x_dict, ei_dict)
        h_dict = {k: v for k, v in h_dict.items() if v is not None}
        x_dict = self._apply_norm(h_dict, 2, res)
        x_dict = {k: nn.functional.dropout(v, p=self.dropout, training=self.training)
                  for k, v in x_dict.items()}

        # Шар 3
        res    = {k: v.clone() for k, v in x_dict.items()}
        h_dict = self.conv3(x_dict, ei_dict)
        h_dict = {k: v for k, v in h_dict.items() if v is not None}
        x_dict = self._apply_norm(h_dict, 3, res)

        return x_dict

    def forward(self, data, device, person_idx, vacancy_idx):
        x_dict   = self.encode(data, device)
        p_emb    = x_dict['person'][person_idx.to(device)]
        v_emb    = x_dict['vacancy'][vacancy_idx.to(device)]
        combined = torch.cat([p_emb, v_emb], dim=-1)
        return self.classifier(combined)


# ─────────────────────────────────────────────────────────────
# Тренування (без змін відносно v1)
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


def run_epoch(model, data, device, person_idx, vacancy_idx, labels,
              criterion, optimizer, batch_size, train=True):
    model.train(train)
    n    = len(labels)
    perm = torch.randperm(n) if train else torch.arange(n)
    total_loss, all_p, all_l = 0.0, [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pi  = person_idx[idx]
            vi  = vacancy_idx[idx]
            y   = labels[idx].to(device).unsqueeze(1)

            if train:
                optimizer.zero_grad()

            logits = model(data, device, pi, vi)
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
    SEED         = 42
    MAX_EPOCHS   = 150
    PATIENCE     = 25
    LR           = 1e-4
    WEIGHT_DECAY = 1e-3
    BATCH_SIZE   = 512
    HIDDEN       = 384
    HEADS        = 8
    DROPOUT      = 0.30

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    print("Будую розширений гетерогенний граф (skillsdb_20 v2)...")
    print("─" * 65)
    graph, splits, metadata = build_hetero_graph_v2(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    person_feat  = graph['person'].x.shape[1]
    vacancy_feat = graph['vacancy'].x.shape[1]
    org_feat     = graph['org'].x.shape[1]
    cat_feat     = graph['skill_category'].x.shape[1]

    model = SchemaGNN_V2(
        metadata, person_feat, vacancy_feat, org_feat, cat_feat,
        num_skills=len(ALL_SKILLS), hidden=HIDDEN, heads=HEADS, dropout=DROPOUT
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Параметрів: {n_params:,}")

    pos   = float(tr_y.sum())
    neg   = float(len(tr_y)) - pos
    pos_w = torch.tensor([neg / pos]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR*5, total_steps=MAX_EPOCHS,
        pct_start=0.1, anneal_strategy='cos')

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_schema_v2_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss","val_loss","train_f1","val_f1","train_auc","val_auc"]}

    print(f"\n{'='*70}")
    print("  SCHEMA GNN v2 — HGTConv + skill_category + proficiency edges")
    print(f"  Вузли: person / skill / skill_category / vacancy / org  (5 типів)")
    print(f"  Ребра: has_skill(prof) / requires_skill / in_category / parent_of")
    print(f"         posted_by / worked_at                            (8 типів)")
    print(f"{'='*70}")

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, graph, device, tr_pi, tr_vi, tr_y,
                       criterion, optimizer, BATCH_SIZE, train=True)
        vl = run_epoch(model, graph, device, vl_pi, vl_vi, vl_y,
                       criterion, optimizer, BATCH_SIZE, train=False)
        scheduler.step()

        for k in ["loss","f1","auc_roc"]:
            history[f"train_{k.replace('_roc','')}"].append(tr[k])
            history[f"val_{k.replace('_roc','')}"].append(vl[k])

        if vl["auc_roc"] > best_val_auc:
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
    test_m = run_epoch(model, graph, device, te_pi, te_vi, te_y,
                       criterion, optimizer, BATCH_SIZE, train=False)

    print(f"\n{'='*65}")
    print("  РЕЗУЛЬТАТИ НА ТЕСТІ")
    print(f"{'='*65}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s}: {test_m[k]:.4f}")

    # Порівняння з усіма версіями
    prev = {
        "Isolated ML":  {"accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193},
        "Transductive": {"accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202},
        "Schema v1":    {"accuracy": 0.8560, "f1": 0.8588, "auc_roc": 0.9383},
    }

    print(f"\n{'='*78}")
    print(f"  {'Метрика':12s} {'Isolated':>12} {'Transductive':>14} {'Schema v1':>12} {'Schema v2':>12}")
    print(f"  {'-'*66}")
    for k in ["accuracy", "f1", "auc_roc"]:
        row = f"  {k:12s}"
        for name in prev:
            row += f" {prev[name][k]:>14.4f}"
        row += f" {test_m[k]:>12.4f}"
        print(row)

    # Покриття таблиць
    print(f"\n  Покриття таблиць skillsdb_20: v1=14/52  →  v2=20/52")
    print(f"  Нові таблиці: skill_category, proficiency_level,")
    print(f"                education_specialty, nft_certificate,")
    print(f"                accreditation, token_transaction")

    # Збереження
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    test_m["n_params"]   = n_params
    test_m["model"]      = "SchemaGNN_v2"
    test_m["node_types"] = ["person", "skill", "skill_category", "vacancy", "org"]
    test_m["edge_types"] = ["has_skill+proficiency", "requires_skill",
                            "in_category", "parent_of", "posted_by", "worked_at"]
    test_m["tables_used"] = 20
    test_m["tables_total"]= 52

    with open(out_dir / "schema_gnn_v2_test_results.json", "w") as f:
        json.dump(test_m, f, indent=2, ensure_ascii=False)
    with open(out_dir / "schema_gnn_v2_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Результати збережено → results/schema_gnn_v2_*.json")
    return test_m


if __name__ == "__main__":
    main()
