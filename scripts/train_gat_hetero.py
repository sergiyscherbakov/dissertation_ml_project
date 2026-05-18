#!/usr/bin/env python3
"""
Гетерогенний GAT — граф, що відповідає схемі skillsdb_20.sql

Структура бази → структура графа:
  Таблиця  person          → тип вузла 'person'
  Таблиця  job_vacancy     → тип вузла 'vacancy'
  Таблиця  skill           → тип вузла 'skill'  (спільні вузли!)
  Таблиця  organization    → тип вузла 'org'

  Таблиця  person_skill    → ребро  (person) -[has_skill]→   (skill)
  Вимоги   vacancy_skill   → ребро  (vacancy)-[requires]→    (skill)
  Таблиця  experience      → ребро  (person) -[worked_at]→   (org)
  Поле     job_vacancy.OrganizationID → ребро (vacancy)-[posted_by]→ (org)

Ключова відмінність від попередніх версій:
  - Навички — це окремі ВУЗЛИ, не просто бінарні ознаки в рядку
  - Кандидат А і кандидат Б обидва знають Python → вони обидва
    підключені до одного вузла Python → GNN бачить їх подібність
  - Вакансія "хоче Python" теж підключена до Python → шлях
    person→skill←vacancy дозволяє GNN вирахувати відповідність
  - 2 hop: person → (спільні навички) ← vacancy

Відповідає таблицям skillsdb_20.sql:
  skill, skill_category, person_skill, proficiency_level,
  job_vacancy, job_position, organization, experience,
  person_language, blockchain_token, education_grades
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
from torch_geometric.nn import HeteroConv, GATConv, Linear
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, precision_score, recall_score)

# ─────────────────────────────────────────────────────────────
# Визначення навичок (таблиця skill у skillsdb_20)
# ─────────────────────────────────────────────────────────────

# Навички з таблиці skill (ті, що є в обох: person_skill і vacancy_skill)
SHARED_SKILLS = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']
# Навички лише кандидатів (є в person_skill, відсутні в job_vacancy requirements у CSV)
CAND_ONLY_SKILLS = ['Git', 'React']
ALL_SKILLS = SHARED_SKILLS + CAND_ONLY_SKILLS  # 8 навичок

SKILL_TO_IDX = {s: i for i, s in enumerate(ALL_SKILLS)}

# Ознаки person (поля з таблиць person + education_grades + blockchain_token + experience)
PERSON_BASE_COLS = [
    'candidate_age',                # person.DateOfBirth → вік
    'candidate_education_level',    # education_document.QualificationLevel
    'candidate_gpa',                # education_grades → агрегат
    'candidate_university_rank',    # educational_organization → рейтинг
    'candidate_years_experience',   # experience → SUM(EndDate-StartDate)
    'candidate_ees_score',          # ees_score (розширений показник employability)
    'candidate_internships_count',  # experience де тип=Internship
    'candidate_projects_count',     # product_participant → кількість проектів
    'candidate_endorsements_count', # skill_endorsement → кількість підтверджень
    'candidate_blockchain_verified',# blockchain_token IS NOT NULL
    'candidate_tokens_earned',      # blockchain_token.Amount
    'candidate_github_stars',       # product → github stars
    'candidate_github_commits',     # product → commits
    'candidate_publications_count', # product → publications
    'candidate_skills_count',       # COUNT(person_skill)
    'candidate_english_level',      # person_language WHERE language='English'
]  # 16 ознак

# Ознаки vacancy (поля з таблиць job_vacancy + job_position + organization)
VACANCY_BASE_COLS = [
    'vacancy_position_level',       # job_position.Level
    'vacancy_salary_min',           # salary_rate.MinSalary
    'vacancy_salary_max',           # salary_rate.MaxSalary
    'vacancy_required_experience',  # job_vacancy.RequiredExperience
    'vacancy_company_size',         # organization.Size
    'vacancy_company_type',         # organization.node_type
    'vacancy_remote_allowed',       # job_vacancy.RemoteAllowed
    'vacancy_skills_count',         # COUNT(vacancy_skill_requirements)
]  # 8 ознак


# ─────────────────────────────────────────────────────────────
# Побудова гетерогенного графа
# ─────────────────────────────────────────────────────────────

def build_hetero_graph(train_df, val_df, test_df):
    """
    Будує HeteroData з вузлами 4 типів та ребрами 4 типів.

    Вузли:
      person  [N_cand, 16]   ←  таблиці person, education_grades, experience ...
      vacancy [N_vac,   8]   ←  таблиці job_vacancy, job_position, organization
      skill   [8,       8]   ←  таблиця skill (learnable embeddings)
      org     [N_org,   4]   ←  таблиця organization (company features)

    Ребра (bidirectional для message passing):
      (person,  has_skill,       skill)   ← person_skill
      (skill,   rev_has_skill,   person)
      (vacancy, requires_skill,  skill)   ← vacancy skill requirements
      (skill,   rev_req_skill,   vacancy)
      (person,  worked_at,       org)     ← experience (симульовано через company_type)
      (vacancy, posted_by,       org)     ← job_vacancy.OrganizationID
    """
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # ── Унікальні id ──
    unique_cand = sorted(all_df['candidate_id'].unique())
    unique_vac  = sorted(all_df['vacancy_id'].unique())
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: i for i, vid in enumerate(unique_vac)}
    N_cand, N_vac = len(unique_cand), len(unique_vac)

    print(f"  person:  {N_cand:4d} вузлів  ({len(PERSON_BASE_COLS)} ознак)")
    print(f"  vacancy: {N_vac:4d} вузлів  ({len(VACANCY_BASE_COLS)} ознак)")
    print(f"  skill:   {len(ALL_SKILLS):4d} вузлів  (навчальний embedding)")
    print(f"  Навички: {ALL_SKILLS}")

    # ── Ознаки person (агрегація по кандидату) ──
    scaler_p = StandardScaler()
    scaler_v = StandardScaler()
    n_train  = len(train_df)

    p_raw = all_df[[c for c in PERSON_BASE_COLS  if c in all_df.columns]].fillna(0).values.astype(np.float32)
    v_raw = all_df[[c for c in VACANCY_BASE_COLS if c in all_df.columns]].fillna(0).values.astype(np.float32)

    scaler_p.fit(p_raw[:n_train])
    scaler_v.fit(v_raw[:n_train])
    p_scaled = scaler_p.transform(p_raw)
    v_scaled = scaler_v.transform(v_raw)

    # Середнє по кандидату/вакансії
    p_feat  = np.zeros((N_cand, p_scaled.shape[1]), dtype=np.float32)
    p_count = np.zeros(N_cand, dtype=np.int32)
    v_feat  = np.zeros((N_vac,  v_scaled.shape[1]), dtype=np.float32)
    v_count = np.zeros(N_vac,  dtype=np.int32)

    for i, row in all_df.iterrows():
        ci = cand_to_idx[row['candidate_id']]
        vi = vac_to_idx[row['vacancy_id']]
        p_feat[ci]  += p_scaled[i]
        p_count[ci] += 1
        v_feat[vi]  += v_scaled[i]
        v_count[vi] += 1

    p_feat /= np.maximum(p_count, 1)[:, None]
    v_feat /= np.maximum(v_count, 1)[:, None]

    # ── Ознаки organization (симульовано з vacancy_company_* ознак) ──
    # company_type (0-4), company_size, + агрегати
    # Відповідає organization.node_type, organization.region тощо
    vac_comp_cols = ['vacancy_company_type', 'vacancy_company_size',
                     'vacancy_remote_allowed', 'vacancy_position_level']
    vac_comp_cols = [c for c in vac_comp_cols if c in all_df.columns]

    # Унікальні організації (агрегуємо по vacancy_company_type + vacancy_company_size)
    org_keys = all_df[vac_comp_cols[:2]].drop_duplicates().values
    org_to_idx = {tuple(r): i for i, r in enumerate(org_keys)}
    N_org = len(org_to_idx)

    org_feat = np.array(list(org_to_idx.keys()), dtype=np.float32)
    if org_feat.shape[1] < 4:
        org_feat = np.pad(org_feat, ((0,0),(0,4-org_feat.shape[1])))

    # Масштабування org
    scaler_o = StandardScaler()
    scaler_o.fit(org_feat)
    org_feat = scaler_o.transform(org_feat).astype(np.float32)

    print(f"  org:     {N_org:4d} вузлів  (4 ознаки компанії)")

    # ── Ребра (person)-[has_skill]→(skill) ──
    # Таблиця person_skill: PersonID, SkillID, ProficiencyLevelID
    p_has_skill_src, p_has_skill_dst = [], []
    for i, row in all_df.iterrows():
        ci = cand_to_idx[row['candidate_id']]
        for s in ALL_SKILLS:
            col = f'candidate_skill_{s}'
            if col in all_df.columns and row[col] > 0:
                p_has_skill_src.append(ci)
                p_has_skill_dst.append(SKILL_TO_IDX[s])

    # Дедупляція (кандидат може зустрітися в багатьох рядках)
    p_skill_edges = list(set(zip(p_has_skill_src, p_has_skill_dst)))
    p_skill_src   = [e[0] for e in p_skill_edges]
    p_skill_dst   = [e[1] for e in p_skill_edges]

    # ── Ребра (vacancy)-[requires_skill]→(skill) ──
    # Таблиця vacancy_skill_requirement (в skillsdb_20 відповідає вимогам вакансії)
    v_req_skill_src, v_req_skill_dst = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for s in SHARED_SKILLS:
            col = f'vacancy_skill_{s}'
            if col in all_df.columns and row[col] > 0:
                v_req_skill_src.append(vi)
                v_req_skill_dst.append(SKILL_TO_IDX[s])

    v_skill_edges = list(set(zip(v_req_skill_src, v_req_skill_dst)))
    v_skill_src   = [e[0] for e in v_skill_edges]
    v_skill_dst   = [e[1] for e in v_skill_edges]

    # ── Ребра (vacancy)-[posted_by]→(org) ──
    vac_org_src, vac_org_dst = [], []
    for i, row in all_df.iterrows():
        vi  = vac_to_idx[row['vacancy_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            vac_org_src.append(vi)
            vac_org_dst.append(oi)

    vac_org_edges = list(set(zip(vac_org_src, vac_org_dst)))
    vo_src = [e[0] for e in vac_org_edges]
    vo_dst = [e[1] for e in vac_org_edges]

    # ── Ребра (person)-[worked_at]→(org) ──
    # Таблиця experience (симульовано: кандидат → компанія за типом)
    # В реальній БД: experience.OrganizationID → organization
    cand_org_src, cand_org_dst = [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            cand_org_src.append(ci)
            cand_org_dst.append(oi)

    co_edges = list(set(zip(cand_org_src, cand_org_dst)))
    co_src = [e[0] for e in co_edges]
    co_dst = [e[1] for e in co_edges]

    # ── Побудова HeteroData ──
    data = HeteroData()

    # Вузли
    data['person'].x  = torch.tensor(p_feat,   dtype=torch.float)
    data['vacancy'].x = torch.tensor(v_feat,   dtype=torch.float)
    data['skill'].num_nodes = len(ALL_SKILLS)   # learnable embeddings в моделі
    data['org'].x     = torch.tensor(org_feat, dtype=torch.float)

    # Ребра (person, has_skill, skill) — двонаправлені
    if p_skill_src:
        ei = torch.tensor([p_skill_src, p_skill_dst], dtype=torch.long)
        data['person', 'has_skill', 'skill'].edge_index = ei
        data['skill', 'rev_has_skill', 'person'].edge_index = ei.flip(0)

    # Ребра (vacancy, requires_skill, skill) — двонаправлені
    if v_skill_src:
        ei = torch.tensor([v_skill_src, v_skill_dst], dtype=torch.long)
        data['vacancy', 'requires_skill', 'skill'].edge_index = ei
        data['skill', 'rev_req_skill', 'vacancy'].edge_index = ei.flip(0)

    # Ребра (vacancy, posted_by, org)
    if vo_src:
        ei = torch.tensor([vo_src, vo_dst], dtype=torch.long)
        data['vacancy', 'posted_by', 'org'].edge_index = ei
        data['org', 'rev_posted', 'vacancy'].edge_index = ei.flip(0)

    # Ребра (person, worked_at, org)
    if co_src:
        ei = torch.tensor([co_src, co_dst], dtype=torch.long)
        data['person', 'worked_at', 'org'].edge_index = ei
        data['org', 'rev_worked', 'person'].edge_index = ei.flip(0)

    # Сплінти (person_idx, vacancy_idx, label)
    def df_to_split(df):
        pi, vi, ys = [], [], []
        for _, row in df.iterrows():
            pi.append(cand_to_idx[row['candidate_id']])
            vi.append(vac_to_idx[row['vacancy_id']])
            ys.append(int(row['match_label']))
        return (torch.tensor(pi, dtype=torch.long),
                torch.tensor(vi, dtype=torch.long),
                torch.tensor(ys, dtype=torch.float))

    splits = {
        'train': df_to_split(train_df),
        'val':   df_to_split(val_df),
        'test':  df_to_split(test_df),
    }

    # Статистика ребер
    print(f"\n  Ребра (person)-[has_skill]→(skill):     {len(p_skill_edges):6d}")
    print(f"  Ребра (vacancy)-[requires_skill]→(skill): {len(v_skill_edges):6d}")
    print(f"  Ребра (vacancy)-[posted_by]→(org):       {len(vac_org_edges):6d}")
    print(f"  Ребра (person)-[worked_at]→(org):        {len(co_edges):6d}")
    print(f"  Загальна кількість ребер:                 {2*(len(p_skill_edges)+len(v_skill_edges)+len(vac_org_edges)+len(co_edges)):6d} (bidirec.)")

    return data, splits


# ─────────────────────────────────────────────────────────────
# Модель: Гетерогенний GAT
# ─────────────────────────────────────────────────────────────

class SchemaGNN(nn.Module):
    """
    Гетерогенна GNN що відображає схему skillsdb_20.sql.

    Архітектура:
      1. Вхідні проекції для кожного типу вузла
      2. 2 шари HeteroConv (GATConv на кожен тип ребра)
      3. Класифікаційна голова на парі (person, vacancy)

    Параметрів: ~800K
    """

    def __init__(self, person_feat: int, vacancy_feat: int, org_feat: int,
                 num_skills: int = 8, hidden: int = 256,
                 heads: int = 8, dropout: float = 0.3):
        super().__init__()
        self.hidden  = hidden
        self.dropout = dropout

        # ── Вхідні проекції (кожен тип вузла → hidden) ──
        self.person_proj  = nn.Sequential(
            nn.Linear(person_feat, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.vacancy_proj = nn.Sequential(
            nn.Linear(vacancy_feat, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.org_proj     = nn.Sequential(
            nn.Linear(org_feat, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        # Skill: learnable embedding (таблиця skill без числових ознак у CSV)
        self.skill_emb    = nn.Embedding(num_skills, hidden)

        # ── HeteroConv шари ──
        out_per_head = hidden // heads

        def make_conv():
            return HeteroConv({
                # person_skill
                ('person',  'has_skill',      'skill'):   GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                ('skill',   'rev_has_skill',  'person'):  GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                # vacancy requirements
                ('vacancy', 'requires_skill', 'skill'):   GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                ('skill',   'rev_req_skill',  'vacancy'): GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                # organization edges
                ('vacancy', 'posted_by',      'org'):     GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                ('org',     'rev_posted',     'vacancy'): GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                ('person',  'worked_at',      'org'):     GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
                ('org',     'rev_worked',     'person'):  GATConv(hidden, out_per_head, heads=heads, add_self_loops=False, dropout=dropout),
            }, aggr='sum')

        self.conv1 = make_conv()
        self.conv2 = make_conv()

        self.norm1_p = nn.LayerNorm(hidden); self.norm1_v = nn.LayerNorm(hidden)
        self.norm1_s = nn.LayerNorm(hidden); self.norm1_o = nn.LayerNorm(hidden)
        self.norm2_p = nn.LayerNorm(hidden); self.norm2_v = nn.LayerNorm(hidden)
        self.norm2_s = nn.LayerNorm(hidden); self.norm2_o = nn.LayerNorm(hidden)

        # ── Класифікатор: [person_emb | vacancy_emb] → match score ──
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128),        nn.GELU(),          nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, data, device):
        # Початкові embeddings
        x_dict = {
            'person':  self.person_proj(data['person'].x.to(device)),
            'vacancy': self.vacancy_proj(data['vacancy'].x.to(device)),
            'skill':   self.skill_emb(torch.arange(data['skill'].num_nodes, device=device)),
            'org':     self.org_proj(data['org'].x.to(device)),
        }

        # Зберігаємо копію для residual
        res = {k: v.clone() for k, v in x_dict.items()}

        # Будуємо edge_index_dict лише з існуючих ребер
        edge_index_dict = {}
        for key in [('person','has_skill','skill'), ('skill','rev_has_skill','person'),
                    ('vacancy','requires_skill','skill'), ('skill','rev_req_skill','vacancy'),
                    ('vacancy','posted_by','org'), ('org','rev_posted','vacancy'),
                    ('person','worked_at','org'), ('org','rev_worked','person')]:
            store = data[key[0], key[1], key[2]]
            if hasattr(store, 'edge_index'):
                edge_index_dict[key] = store.edge_index.to(device)

        # Conv шар 1
        h = self.conv1(x_dict, edge_index_dict)
        x_dict['person']  = nn.functional.gelu(self.norm1_p(h.get('person',  res['person'])  + res['person']))
        x_dict['vacancy'] = nn.functional.gelu(self.norm1_v(h.get('vacancy', res['vacancy']) + res['vacancy']))
        x_dict['skill']   = nn.functional.gelu(self.norm1_s(h.get('skill',   res['skill'])   + res['skill']))
        x_dict['org']     = nn.functional.gelu(self.norm1_o(h.get('org',     res['org'])     + res['org']))
        x_dict = {k: nn.functional.dropout(v, p=self.dropout, training=self.training) for k,v in x_dict.items()}

        res2 = {k: v.clone() for k, v in x_dict.items()}

        # Conv шар 2
        h = self.conv2(x_dict, edge_index_dict)
        x_dict['person']  = nn.functional.gelu(self.norm2_p(h.get('person',  res2['person'])  + res2['person']))
        x_dict['vacancy'] = nn.functional.gelu(self.norm2_v(h.get('vacancy', res2['vacancy']) + res2['vacancy']))
        x_dict['skill']   = nn.functional.gelu(self.norm2_s(h.get('skill',   res2['skill'])   + res2['skill']))
        x_dict['org']     = nn.functional.gelu(self.norm2_o(h.get('org',     res2['org'])     + res2['org']))

        return x_dict

    def forward(self, data, device, person_idx, vacancy_idx):
        x_dict  = self.encode(data, device)
        p_emb   = x_dict['person'][person_idx.to(device)]
        v_emb   = x_dict['vacancy'][vacancy_idx.to(device)]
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
    SEED        = 42
    MAX_EPOCHS  = 120
    PATIENCE    = 20
    LR          = 2e-4
    WEIGHT_DECAY= 1e-4
    BATCH_SIZE  = 512
    HIDDEN      = 256
    HEADS       = 8
    DROPOUT     = 0.3

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    print("Будую гетерогенний граф (структура skillsdb_20.sql)...")
    print("─" * 60)
    graph, splits = build_hetero_graph(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    # Визначаємо розмірності
    person_feat  = graph['person'].x.shape[1]
    vacancy_feat = graph['vacancy'].x.shape[1]
    org_feat     = graph['org'].x.shape[1]
    num_skills   = len(ALL_SKILLS)

    model = SchemaGNN(person_feat, vacancy_feat, org_feat, num_skills,
                      HIDDEN, HEADS, DROPOUT).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nПараметрів моделі: {n_params:,}")

    # Зважені втрати
    pos  = float(tr_y.sum())
    neg  = float(len(tr_y)) - pos
    pos_weight = torch.tensor([neg / pos]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_schema_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss","val_loss","train_f1","val_f1","train_auc","val_auc"]}

    print(f"\n{'='*65}")
    print("  SCHEMA GNN — граф за структурою skillsdb_20.sql")
    print(f"  Вузли: person / skill / vacancy / org")
    print(f"  Ребра: has_skill / requires_skill / posted_by / worked_at")
    print(f"{'='*65}")

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, graph, device, tr_pi, tr_vi, tr_y,
                       criterion, optimizer, BATCH_SIZE, train=True)
        vl = run_epoch(model, graph, device, vl_pi, vl_vi, vl_y,
                       criterion, optimizer, BATCH_SIZE, train=False)
        scheduler.step()

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(vl["loss"])
        history["train_f1"].append(tr["f1"])
        history["val_f1"].append(vl["f1"])
        history["train_auc"].append(tr["auc_roc"])
        history["val_auc"].append(vl["auc_roc"])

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

    # Порівняння з попередніми
    prev_iso    = {"accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193}
    prev_trans  = {"accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202}

    print(f"\n{'='*70}")
    print(f"  {'Метрика':12s} {'Ізольований':>14} {'Transductive':>14} {'Schema GNN':>14}")
    print(f"  {'-'*56}")
    for k in ["accuracy", "f1", "auc_roc"]:
        print(f"  {k:12s} {prev_iso[k]:>14.4f} {prev_trans[k]:>14.4f} {test_m[k]:>14.4f}")

    # Збереження
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    test_m["n_params"] = n_params
    test_m["model"]    = "SchemaGNN"
    test_m["schema"]   = "skillsdb_20"
    test_m["node_types"]  = ["person", "skill", "vacancy", "org"]
    test_m["edge_types"]  = ["has_skill", "requires_skill", "posted_by", "worked_at"]

    with open(out_dir / "schema_gnn_test_results.json", "w") as f:
        json.dump(test_m, f, indent=2, ensure_ascii=False)
    with open(out_dir / "schema_gnn_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n  Результати збережено в results/schema_gnn_*.json")
    return test_m


if __name__ == "__main__":
    main()
