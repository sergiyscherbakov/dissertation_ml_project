#!/usr/bin/env python3
"""
Schema GNN v4 — видалення шумних вузлів country/language

╔══════════════════════════════════════════════════════════════════════╗
║  ЗМІНИ ПОРІВНЯНО З v3                                                ║
╠══════════════════════════════════════════════════════════════════════╣
║  1. Вузлів: 10 → 8 типів                                             ║
║     - ВИДАЛЕНО: language (10 вузлів) — ablation: +0.0065 AUC        ║
║     - ВИДАЛЕНО: country  (10 вузлів) — ablation: +0.0074 AUC        ║
║     → language закодовано як one-hot у person.x (+10 dims)           ║
║     → country  закодовано як one-hot у person.x (+10 dims)           ║
║     → country  закодовано як one-hot у vacancy.x (+10 dims)          ║
║                                                                       ║
║  2. Зважений has_skill (Пріоритет 2)                                 ║
║     → endorsement_count нормалізовано → edge_attr на person→skill    ║
║     → раніше використовувався лише EES score як proxy               ║
║                                                                       ║
║  3. Гіперпараметри скориговані:                                       ║
║     hidden: 384 (без змін)                                            ║
║     dropout: 0.40 (з 0.45 — менше шуму після видалення noisy вузлів) ║
║     layers: 3 (без змін)                                              ║
║                                                                       ║
║  4. Очікуване AUC: ≥ 0.906 (v3 baseline: 0.8981)                    ║
║     Параметрів: ~16.5M (v3: 23.3M; -30% за рахунок меншого графа)   ║
╚══════════════════════════════════════════════════════════════════════╝

Вузлів (8 типів):
  person, skill, skill_category, vacancy, org,
  specialty, job_position, product

Ребер (~28 типів з реверсами):
  person→has_skill→skill          (endorsement edge_attr)
  vacancy→requires_skill→skill
  skill→in_category→skill_category
  skill_category→parent_of→skill_category
  vacancy→posted_by→org
  person→worked_at→org
  person→studied→specialty
  org→accredits→specialty
  specialty→covers→skill_category
  vacancy→has_position→job_position
  person→targets_position→job_position
  person→contributes_to→product
  org→produces→product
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
from torch_geometric.nn import HGTConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, precision_score, recall_score)

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ skill (skillsdb_20.sql) — всі 37 навичок
# ══════════════════════════════════════════════════════════════
ALL_SQL_SKILLS = [
    'Python',            #  0
    'JavaScript',        #  1
    'Java',              #  2
    'C++',               #  3
    'Go',                #  4
    'Solidity',          #  5
    'React',             #  6
    'Node.js',           #  7
    'Django',            #  8
    'Spring Boot',       #  9
    'MySQL',             # 10
    'PostgreSQL',        # 11
    'MongoDB',           # 12
    'Redis',             # 13
    'Machine Learning',  # 14
    'Deep Learning',     # 15
    'TensorFlow',        # 16
    'PyTorch',           # 17
    'NLP',               # 18
    'Computer Vision',   # 19
    'Ethereum',          # 20
    'Smart Contracts',   # 21
    'DeFi',              # 22
    'Web3.js',           # 23
    'Project Management',# 24
    'Agile/Scrum',       # 25
    'Business Analysis', # 26
    'Digital Marketing', # 27
    'SEO',               # 28
    'Financial Modeling',# 29
    'Leadership',        # 30
    'Communication',     # 31
    'Critical Thinking', # 32
    'Teamwork',          # 33
    'UI/UX Design',      # 34
    'Figma',             # 35
    'Adobe Photoshop',   # 36
]
NUM_SKILLS = len(ALL_SQL_SKILLS)  # 37
SKILL_TO_IDX = {s: i for i, s in enumerate(ALL_SQL_SKILLS)}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ skill_category — всі 15 категорій
# ══════════════════════════════════════════════════════════════
SKILL_CATEGORIES = [
    'IT', 'Programming', 'Database', 'AI', 'Blockchain',
    'Business', 'Management', 'Marketing', 'Finance',
    'SoftSkills', 'Communication', 'Leadership',
    'Design', 'Engineering', 'NaturalSciences',
]
NUM_CATEGORIES = len(SKILL_CATEGORIES)  # 15

SKILL_TO_CAT_IDX = [
    1, 1, 1, 1, 1,  #  0-4  Python/JS/Java/C++/Go → Programming
    4,              #  5    Solidity → Blockchain
    1, 1, 1, 1,     #  6-9  React/Node/Django/Spring → Programming
    2, 2, 2, 2,     # 10-13 MySQL/Postgres/Mongo/Redis → Database
    3, 3, 3, 3, 3, 3,  # 14-19 ML/DL/TF/PT/NLP/CV → AI
    4, 4, 4, 4,     # 20-23 Ethereum/SC/DeFi/Web3 → Blockchain
    6, 6,           # 24-25 ProjMgmt/Agile → Management
    5,              # 26    BusinessAnalysis → Business
    7, 7,           # 27-28 DigMktg/SEO → Marketing
    8,              # 29    FinancialModeling → Finance
    11,             # 30    Leadership → Leadership
    10,             # 31    Communication → Communication
    9, 9,           # 32-33 CritThink/Teamwork → SoftSkills
    12, 12, 12,     # 34-36 UX/Figma/Photoshop → Design
]

CAT_PARENT_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4),
    (5, 6), (5, 7), (5, 8),
    (9, 10), (9, 11),
]

# ══════════════════════════════════════════════════════════════
# language — закодовано як one-hot у person.x (не вузол)
# ══════════════════════════════════════════════════════════════
LANGUAGES = ['Ukrainian', 'English', 'German', 'Polish', 'French',
             'Spanish', 'Chinese', 'Russian', 'Italian', 'Japanese']
NUM_LANGUAGES = len(LANGUAGES)  # 10

# ══════════════════════════════════════════════════════════════
# country — закодовано як one-hot у person.x та vacancy.x
# ══════════════════════════════════════════════════════════════
COUNTRIES = ['UA', 'PL', 'DE', 'US', 'GB', 'FR', 'NL', 'CZ', 'RO', 'SK']
NUM_COUNTRIES = len(COUNTRIES)  # 10
COUNTRY_TO_IDX = {c: i for i, c in enumerate(COUNTRIES)}
EU_COUNTRIES = {1, 2, 5, 6, 7, 8, 9}  # PL, DE, FR, NL, CZ, RO, SK

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ education_specialty — 7 спеціальностей
# ══════════════════════════════════════════════════════════════
SPECIALTIES = [
    ('121', 'Software Engineering'),
    ('122', 'Computer Science'),
    ('123', 'Computer Engineering'),
    ('124', 'Systems Analysis'),
    ('126', 'Information Systems'),
    ('113', 'Applied Mathematics'),
    ('151', 'Automation'),
]
NUM_SPECIALTIES = len(SPECIALTIES)  # 7

SPECIALTY_COVERS = {
    0: [1, 3], 1: [1, 2, 3], 2: [1, 0],
    3: [2, 5], 4: [2, 0],    5: [3, 0], 6: [0, 13],
}
EDU_LEVEL_TO_SPECIALTY = {0: None, 1: 6, 2: 0, 3: 3, 4: 5}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ job_position — 6 рівнів
# ══════════════════════════════════════════════════════════════
JOB_POSITIONS = ['Junior', 'Middle', 'Senior', 'Lead', 'Manager', 'Director']
NUM_POSITIONS = len(JOB_POSITIONS)  # 6

SALARY_RANGES = [
    (25000, 40000), (50000, 80000),  (90000, 150000),
    (120000, 200000), (80000, 130000), (150000, 250000),
]

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ product — 3 типи
# ══════════════════════════════════════════════════════════════
PRODUCT_TYPES = ['Software', 'Educational', 'Service']
NUM_PRODUCT_TYPES = len(PRODUCT_TYPES)

# ══════════════════════════════════════════════════════════════
# CSV → SQL skill маппінг
# ══════════════════════════════════════════════════════════════
CSV_CAND_SKILLS = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker', 'Git', 'React']
CSV_VAC_SKILLS  = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']

CSV_SKILL_TO_SQL_IDX = {
    'Python': 0, 'Java': 2, 'JavaScript': 1, 'SQL': 10,
    'ML': 14, 'Docker': 4, 'Git': 25, 'React': 6,
}

ORG_TYPE_TO_COUNTRY_IDX = {
    0: [0],          # EDUCATION → UA
    1: [0, 1, 2, 3], # BUSINESS → UA, PL, DE, US
    2: [0],          # REGULATOR → UA
}

# ══════════════════════════════════════════════════════════════
# Person feature columns (32 базові + 20 нових one-hot dims)
# ══════════════════════════════════════════════════════════════
PERSON_BASE_COLS = [
    # Базові 16
    'candidate_age', 'candidate_education_level', 'candidate_gpa',
    'candidate_university_rank', 'candidate_years_experience',
    'candidate_ees_score', 'candidate_internships_count',
    'candidate_projects_count', 'candidate_endorsements_count',
    'candidate_blockchain_verified', 'candidate_tokens_earned',
    'candidate_github_stars', 'candidate_github_commits',
    'candidate_publications_count', 'candidate_skills_count',
    'candidate_english_level',
    # Збагачені 16
    'bc_credential_count', 'bc_skill_verified_count',
    'bc_diploma_hash', 'bc_internship_hash',
    'intern_business_count', 'intern_avg_duration',
    'intern_has_sector_mentor', 'intern_project_completed',
    'grade_avg_specialty', 'grade_practical_avg',
    'grade_top_quartile_ratio', 'grade_course_count',
    'dual_edu_participated', 'dual_edu_project_count',
    'specialty_accredited', 'ro_approved_credentials',
]

VACANCY_BASE_COLS = [
    'vacancy_position_level', 'vacancy_salary_min', 'vacancy_salary_max',
    'vacancy_required_experience', 'vacancy_company_size',
    'vacancy_company_type', 'vacancy_remote_allowed', 'vacancy_skills_count',
]


# ══════════════════════════════════════════════════════════════
# Побудова гетерогенного графа v4 (8 типів вузлів)
# country і language — one-hot у person.x / vacancy.x
# ══════════════════════════════════════════════════════════════

def build_hetero_graph_v4(train_df, val_df, test_df):
    """
    HeteroData з 8 типами вузлів (без country/language).
    language → one-hot +10 dims у person.x
    country  → one-hot +10 dims у person.x та vacancy.x
    endorsement_count → нормалізований edge_attr на (person→has_skill)
    """
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    unique_cand = sorted(all_df['candidate_id'].unique())
    unique_vac  = sorted(all_df['vacancy_id'].unique())
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: i for i, vid in enumerate(unique_vac)}
    N_cand, N_vac = len(unique_cand), len(unique_vac)
    n_train = len(train_df)

    scaler_p = StandardScaler()
    scaler_v = StandardScaler()

    p_cols = [c for c in PERSON_BASE_COLS if c in all_df.columns]
    v_cols = [c for c in VACANCY_BASE_COLS if c in all_df.columns]

    p_raw = all_df[p_cols].fillna(0).values.astype(np.float32)
    v_raw = all_df[v_cols].fillna(0).values.astype(np.float32)
    scaler_p.fit(p_raw[:n_train])
    scaler_v.fit(v_raw[:n_train])
    p_sc = scaler_p.transform(p_raw)
    v_sc = scaler_v.transform(v_raw)

    # Акумулятори для person та vacancy
    p_dim_base = p_sc.shape[1]
    v_dim_base = v_sc.shape[1]
    # person: base + 10 (language one-hot) + 10 (country one-hot) + 2 (is_eu, is_ua)
    P_EXTRA = NUM_LANGUAGES + NUM_COUNTRIES + 2
    # vacancy: base + 10 (country one-hot) + 2 (is_eu, is_ua)
    V_EXTRA = NUM_COUNTRIES + 2

    p_feat = np.zeros((N_cand, p_dim_base + P_EXTRA), dtype=np.float32)
    v_feat = np.zeros((N_vac,  v_dim_base + V_EXTRA), dtype=np.float32)
    p_cnt  = np.zeros(N_cand, dtype=np.int32)
    v_cnt  = np.zeros(N_vac,  dtype=np.int32)

    # Per-candidate агрегати для ребер
    ees_per_cand      = {}
    end_per_cand      = {}  # endorsements_count для зваженого has_skill
    edu_per_cand      = {}
    proj_per_cand     = {}
    tok_per_cand      = {}
    vac_level_per_vac = {}

    for i, row in all_df.iterrows():
        ci = cand_to_idx[row['candidate_id']]
        vi = vac_to_idx[row['vacancy_id']]

        # Базові scaled ознаки
        p_feat[ci, :p_dim_base] += p_sc[i]
        v_feat[vi, :v_dim_base] += v_sc[i]
        p_cnt[ci] += 1
        v_cnt[vi] += 1

        # ── Language one-hot у person.x (замість вузла language) ────
        # Всі кандидати → Ukrainian (idx=0)
        p_feat[ci, p_dim_base + 0] = 1.0  # Ukrainian
        # Якщо english_level > 0 → English (idx=1)
        eng_lvl = float(row.get('candidate_english_level', 0))
        if eng_lvl > 0:
            p_feat[ci, p_dim_base + 1] = min(eng_lvl / 5.0, 1.0)  # нормалізований рівень

        # ── Country one-hot у person.x (замість вузла country) ──────
        # Всі CSV кандидати з UA (idx=0)
        country_start_p = p_dim_base + NUM_LANGUAGES
        p_feat[ci, country_start_p + 0] = 1.0  # UA
        p_feat[ci, country_start_p + NUM_COUNTRIES]     = 0.0  # is_eu (UA не EU)
        p_feat[ci, country_start_p + NUM_COUNTRIES + 1] = 1.0  # is_ua

        # ── Country one-hot у vacancy.x (замість вузла country) ─────
        org_type = int(row.get('vacancy_company_type', 0))
        country_start_v = v_dim_base
        if org_type == 1:  # BUSINESS → може бути міжнародна
            for cidx in ORG_TYPE_TO_COUNTRY_IDX[1]:
                v_feat[vi, country_start_v + cidx] = 1.0
            v_feat[vi, country_start_v + NUM_COUNTRIES] = 1.0  # is_eu (PL, DE є EU)
        else:
            v_feat[vi, country_start_v + 0] = 1.0  # UA only
            v_feat[vi, country_start_v + NUM_COUNTRIES + 1] = 1.0  # is_ua

        # Агрегати
        ees_per_cand[ci]  = float(row.get('candidate_ees_score', 50)) / 100.0
        end_per_cand[ci]  = float(row.get('candidate_endorsements_count', 0))
        edu_per_cand[ci]  = int(row.get('candidate_education_level', 0))
        proj_per_cand[ci] = float(row.get('candidate_projects_count', 0))
        tok_per_cand[ci]  = float(row.get('candidate_blockchain_verified', 0))
        vl = int(row.get('vacancy_position_level', 0))
        vac_level_per_vac[vi] = min(vl, NUM_POSITIONS - 1)

    p_feat[:, :p_dim_base] /= np.maximum(p_cnt, 1)[:, None]
    v_feat[:, :v_dim_base] /= np.maximum(v_cnt, 1)[:, None]

    # Нормалізуємо endorsement_count для edge_attr
    max_end = max(end_per_cand.values()) if end_per_cand else 1.0
    max_end = max(max_end, 1.0)

    # ── Org вузли ────────────────────────────────────────────────────
    vac_comp_cols = ['vacancy_company_type', 'vacancy_company_size',
                     'vacancy_remote_allowed', 'vacancy_position_level']
    vac_comp_cols = [c for c in vac_comp_cols if c in all_df.columns]
    org_keys   = all_df[vac_comp_cols[:2]].drop_duplicates().values
    org_to_idx = {tuple(r): i for i, r in enumerate(org_keys)}
    N_org = len(org_to_idx)

    org_feat = np.zeros((N_org, 6), dtype=np.float32)
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        org_size = float(k[1]) if len(k) > 1 else 0.0
        org_feat[oi, 0] = org_type / 2.0
        org_feat[oi, 1] = org_size
        org_feat[oi, 2] = 1.0 if org_type == 0 else 0.0
        org_feat[oi, 3] = 1.0 if org_type == 1 else 0.0
        org_feat[oi, 4] = 1.0 if org_type == 2 else 0.0
        org_feat[oi, 5] = 1.0 if org_type == 1 else 0.0
    scaler_o = StandardScaler()
    scaler_o.fit(org_feat)
    org_feat = scaler_o.transform(org_feat).astype(np.float32)

    # ── skill_category ────────────────────────────────────────────────
    cat_feat = np.zeros((NUM_CATEGORIES, NUM_CATEGORIES + 1), dtype=np.float32)
    root_cats = {0, 5, 9, 12, 13, 14}
    for i in range(NUM_CATEGORIES):
        cat_feat[i, i] = 1.0
        cat_feat[i, NUM_CATEGORIES] = 1.0 if i in root_cats else 0.0

    # ── specialty ─────────────────────────────────────────────────────
    bachelor_specs = {0, 1, 2}; master_specs = {3, 4}; phd_specs = {5}
    spec_feat = np.zeros((NUM_SPECIALTIES, NUM_SPECIALTIES + 4), dtype=np.float32)
    for i in range(NUM_SPECIALTIES):
        spec_feat[i, i] = 1.0
        spec_feat[i, NUM_SPECIALTIES]     = 1.0 if i in bachelor_specs else 0.0
        spec_feat[i, NUM_SPECIALTIES + 1] = 1.0 if i in master_specs   else 0.0
        spec_feat[i, NUM_SPECIALTIES + 2] = 1.0 if i in phd_specs      else 0.0
        spec_feat[i, NUM_SPECIALTIES + 3] = 0.8 if i <= 4 else 0.6

    # ── job_position ──────────────────────────────────────────────────
    max_sal = 250000.0
    pos_feat = np.zeros((NUM_POSITIONS, NUM_POSITIONS + 2), dtype=np.float32)
    for i in range(NUM_POSITIONS):
        pos_feat[i, i] = 1.0
        pos_feat[i, NUM_POSITIONS]     = SALARY_RANGES[i][0] / max_sal
        pos_feat[i, NUM_POSITIONS + 1] = SALARY_RANGES[i][1] / max_sal

    # ── product ───────────────────────────────────────────────────────
    prod_feat = np.array([
        [1, 0, 0, 0.5, 0.6],
        [0, 1, 0, 1.0, 0.8],
        [0, 0, 1, 0.3, 0.4],
    ], dtype=np.float32)

    p_total_dim = p_dim_base + P_EXTRA
    v_total_dim = v_dim_base + V_EXTRA
    print(f"  person:         {N_cand:4d} вузлів  ({p_total_dim} ознак = {p_dim_base} scaled + {NUM_LANGUAGES} lang_onehot + {NUM_COUNTRIES+2} country_onehot)")
    print(f"  skill:          {NUM_SKILLS:4d} вузлів  (37 навичок, learnable emb)")
    print(f"  skill_category: {NUM_CATEGORIES:4d} вузлів  (15 категорій + ієрархія)")
    print(f"  vacancy:        {N_vac:4d} вузлів  ({v_total_dim} ознак = {v_dim_base} scaled + {NUM_COUNTRIES+2} country_onehot)")
    print(f"  org:            {N_org:4d} вузлів  (6 ознак)")
    print(f"  specialty:      {NUM_SPECIALTIES:4d} вузлів  (7 спеціальностей)")
    print(f"  job_position:   {NUM_POSITIONS:4d} вузлів  (6 рівнів + salary)")
    print(f"  product:        {NUM_PRODUCT_TYPES:4d} вузлів  (3 типи)")
    print(f"  [v4] language/country — one-hot у person.x та vacancy.x (не вузли!)")

    # ════════════════════════════════════════════════════════════
    # РЕБРА
    # ════════════════════════════════════════════════════════════

    def dedup(src, dst, attr=None):
        if attr is not None:
            seen = {}
            for s, d, a in zip(src, dst, attr):
                if (s, d) not in seen:
                    seen[(s, d)] = a
            pairs = list(seen.items())
            return ([p[0][0] for p in pairs],
                    [p[0][1] for p in pairs],
                    [p[1] for p in pairs])
        pairs = list(set(zip(src, dst)))
        return [p[0] for p in pairs], [p[1] for p in pairs], None

    # ── 1. (person)-[has_skill]→(skill)
    # edge_attr: нормалізований endorsement_count (Пріоритет 2 v4)
    ps_s, ps_d, ps_attr = [], [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        # Зважений атрибут: endorsements (нормалізовано) + EES score як резервний
        end_norm = end_per_cand.get(ci, 0.0) / max_end
        ees      = ees_per_cand.get(ci, 0.5)
        # Комбінований атрибут: 60% endorsements + 40% EES (обидва несуть корисний сигнал)
        edge_w   = 0.6 * end_norm + 0.4 * ees
        for csv_skill in CSV_CAND_SKILLS:
            col = f'candidate_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                ps_s.append(ci); ps_d.append(sql_idx); ps_attr.append(edge_w)
    ps_s, ps_d, ps_attr = dedup(ps_s, ps_d, ps_attr)

    # ── 2. (vacancy)-[requires_skill]→(skill)
    vr_s, vr_d = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for csv_skill in CSV_VAC_SKILLS:
            col = f'vacancy_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                vr_s.append(vi); vr_d.append(sql_idx)
    vr_s, vr_d, _ = dedup(vr_s, vr_d)

    # ── 3. (skill)-[in_category]→(skill_category)
    sc_s = list(range(NUM_SKILLS))
    sc_d = SKILL_TO_CAT_IDX[:]

    # ── 4. (skill_category)-[parent_of]→(skill_category)
    cp_s = [e[0] for e in CAT_PARENT_EDGES]
    cp_d = [e[1] for e in CAT_PARENT_EDGES]

    # ── 5. (vacancy)-[posted_by]→(org)
    vo_s, vo_d = [], []
    for i, row in all_df.iterrows():
        vi  = vac_to_idx[row['vacancy_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            vo_s.append(vi); vo_d.append(oi)
    vo_s, vo_d, _ = dedup(vo_s, vo_d)

    # ── 6. (person)-[worked_at]→(org)
    co_s, co_d = [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            co_s.append(ci); co_d.append(oi)
    co_s, co_d, _ = dedup(co_s, co_d)

    # ── 7. (person)-[studied]→(specialty)
    psp_s, psp_d = [], []
    for ci, edu_lvl in edu_per_cand.items():
        sp_idx = EDU_LEVEL_TO_SPECIALTY.get(edu_lvl)
        if sp_idx is not None:
            psp_s.append(ci); psp_d.append(sp_idx)
    for ci, has_tok in tok_per_cand.items():
        if has_tok > 0:
            psp_s.append(ci); psp_d.append(0)
    psp_s, psp_d, _ = dedup(psp_s, psp_d)

    # ── 8. (org)-[accredits]→(specialty)
    osp_s, osp_d = [], []
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        if org_type == 0:
            for sp in [0, 1, 2]:
                osp_s.append(oi); osp_d.append(sp)
        elif org_type == 2:
            for sp in range(NUM_SPECIALTIES):
                osp_s.append(oi); osp_d.append(sp)
    osp_s, osp_d, _ = dedup(osp_s, osp_d)

    # ── 9. (specialty)-[covers]→(skill_category)
    spc_s, spc_d = [], []
    for sp_idx, cat_list in SPECIALTY_COVERS.items():
        for cat_idx in cat_list:
            spc_s.append(sp_idx); spc_d.append(cat_idx)

    # ── 10. (vacancy)-[has_position]→(job_position)
    vjp_s, vjp_d = [], []
    for vi, pos_lvl in vac_level_per_vac.items():
        vjp_s.append(vi); vjp_d.append(pos_lvl)
    vjp_s, vjp_d, _ = dedup(vjp_s, vjp_d)

    # ── 11. (person)-[targets_position]→(job_position)
    pjp_s, pjp_d = [], []
    for ci, yrs_exp in [(cand_to_idx[row['candidate_id']],
                         float(row.get('candidate_years_experience', 0)))
                        for _, row in all_df.drop_duplicates('candidate_id').iterrows()]:
        if yrs_exp <= 2:   pos = 0
        elif yrs_exp <= 5: pos = 1
        elif yrs_exp <= 9: pos = 2
        else:              pos = 3
        pjp_s.append(ci); pjp_d.append(pos)
    pjp_s, pjp_d, _ = dedup(pjp_s, pjp_d)

    # ── 12. (person)-[contributes_to]→(product)
    pp_s, pp_d = [], []
    for ci in range(N_cand):
        if proj_per_cand.get(ci, 0) > 0:
            pp_s.append(ci); pp_d.append(0)
        if tok_per_cand.get(ci, 0) > 0:
            pp_s.append(ci); pp_d.append(1)
    pp_s, pp_d, _ = dedup(pp_s, pp_d)

    # ── 13. (org)-[produces]→(product)
    oprod_s, oprod_d = [], []
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        if org_type == 1:
            oprod_s.append(oi); oprod_d.append(0)
        elif org_type == 0:
            oprod_s.append(oi); oprod_d.append(1)
    oprod_s, oprod_d, _ = dedup(oprod_s, oprod_d)

    print(f"\n  === Ребра (bidirectional) ===")
    print(f"  (person)-[has_skill]→(skill):              {len(ps_s):5d}  [endorsement_count + EES attr]")
    print(f"  (vacancy)-[requires_skill]→(skill):        {len(vr_s):5d}  [job_vacancy]")
    print(f"  (skill)-[in_category]→(skill_category):   {len(sc_s):5d}  [всі 37 навичок]")
    print(f"  (skill_cat)-[parent_of]→(skill_cat):      {len(cp_s):5d}  [ієрархія]")
    print(f"  (vacancy)-[posted_by]→(org):              {len(vo_s):5d}")
    print(f"  (person)-[worked_at]→(org):               {len(co_s):5d}")
    print(f"  (person)-[studied]→(specialty):           {len(psp_s):5d}")
    print(f"  (org)-[accredits]→(specialty):            {len(osp_s):5d}")
    print(f"  (specialty)-[covers]→(skill_category):   {len(spc_s):5d}")
    print(f"  (vacancy)-[has_position]→(job_position):  {len(vjp_s):5d}")
    print(f"  (person)-[targets]→(job_position):        {len(pjp_s):5d}")
    print(f"  (person)-[contributes]→(product):         {len(pp_s):5d}")
    print(f"  (org)-[produces]→(product):               {len(oprod_s):5d}")

    # ─── Побудова HeteroData ─────────────────────────────────────────
    data = HeteroData()
    data['person'].x         = torch.tensor(p_feat, dtype=torch.float)
    data['skill'].num_nodes  = NUM_SKILLS
    data['skill_category'].x = torch.tensor(cat_feat, dtype=torch.float)
    data['vacancy'].x        = torch.tensor(v_feat, dtype=torch.float)
    data['org'].x            = torch.tensor(org_feat, dtype=torch.float)
    data['specialty'].x      = torch.tensor(spec_feat, dtype=torch.float)
    data['job_position'].x   = torch.tensor(pos_feat, dtype=torch.float)
    data['product'].x        = torch.tensor(prod_feat, dtype=torch.float)

    def add_bidir(src, dst, rel_fwd, rel_rev, nt_src, nt_dst, edge_attr=None):
        ei  = torch.tensor([src, dst], dtype=torch.long)
        rei = ei.flip(0)
        data[nt_src, rel_fwd, nt_dst].edge_index = ei
        data[nt_dst, rel_rev, nt_src].edge_index = rei
        if edge_attr is not None:
            ea = torch.tensor(edge_attr, dtype=torch.float).unsqueeze(1)
            data[nt_src, rel_fwd, nt_dst].edge_attr = ea
            data[nt_dst, rel_rev, nt_src].edge_attr = ea

    def add_undir(src, dst, rel, nt_src, nt_dst):
        data[nt_src, rel, nt_dst].edge_index = torch.tensor(
            [src, dst], dtype=torch.long)

    add_bidir(ps_s, ps_d, 'has_skill', 'rev_has_skill',
              'person', 'skill', edge_attr=ps_attr)
    add_bidir(vr_s, vr_d, 'requires_skill', 'rev_req_skill', 'vacancy', 'skill')
    add_bidir(sc_s, sc_d, 'in_category', 'has_skill_type', 'skill', 'skill_category')
    if cp_s:
        add_undir(cp_s, cp_d, 'parent_of', 'skill_category', 'skill_category')
    if vo_s:
        add_bidir(vo_s, vo_d, 'posted_by', 'rev_posted', 'vacancy', 'org')
    if co_s:
        add_bidir(co_s, co_d, 'worked_at', 'rev_worked', 'person', 'org')
    if psp_s:
        add_bidir(psp_s, psp_d, 'studied', 'enrolled', 'person', 'specialty')
    if osp_s:
        add_bidir(osp_s, osp_d, 'accredits', 'accredited_by', 'org', 'specialty')
    if spc_s:
        add_bidir(spc_s, spc_d, 'covers', 'covered_by', 'specialty', 'skill_category')
    if vjp_s:
        add_bidir(vjp_s, vjp_d, 'has_position', 'position_in', 'vacancy', 'job_position')
    if pjp_s:
        add_bidir(pjp_s, pjp_d, 'targets_position', 'targeted_by', 'person', 'job_position')
    if pp_s:
        add_bidir(pp_s, pp_d, 'contributes_to', 'has_contributor', 'person', 'product')
    if oprod_s:
        add_bidir(oprod_s, oprod_d, 'produces', 'produced_by', 'org', 'product')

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

    return data, splits, data.metadata()


# ══════════════════════════════════════════════════════════════
# Модель: Schema GNN v4 (HGTConv × 3 шари, hidden=384)
# ══════════════════════════════════════════════════════════════

class SchemaGNN_V4(nn.Module):
    """
    Heterogeneous Graph Transformer v4

    Зміни vs v3:
      - 8 типів вузлів (без country/language)
      - dropout=0.40 (менше шуму після видалення noisy вузлів)
      - класифікатор трохи ефективніший (менший граф → менше потрібно регуляризації)
    """

    def __init__(self, metadata, feat_dims: dict,
                 hidden: int = 384, heads: int = 6,
                 dropout: float = 0.40, num_layers: int = 3):
        super().__init__()
        self.hidden   = hidden
        self.dropout  = dropout
        self.n_layers = num_layers
        node_types, _ = metadata

        self.projections = nn.ModuleDict()
        for nt, dim in feat_dims.items():
            if nt == 'skill':
                self.projections[nt] = nn.Embedding(dim, hidden)
            else:
                self.projections[nt] = nn.Sequential(
                    nn.Linear(dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                )

        self.convs = nn.ModuleList([
            HGTConv(hidden, hidden, metadata, heads=heads)
            for _ in range(num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in node_types})
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256),        nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 64),         nn.GELU(),          nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def encode(self, data, device):
        x_dict = {}
        for nt, proj in self.projections.items():
            if isinstance(proj, nn.Embedding):
                x_dict[nt] = proj(torch.arange(data[nt].num_nodes, device=device))
            else:
                x = getattr(data[nt], 'x', None)
                if x is not None:
                    x_dict[nt] = proj(x.to(device))

        ei_dict = {}
        for key in data.edge_types:
            store = data[key[0], key[1], key[2]]
            if hasattr(store, 'edge_index') and store.edge_index.numel() > 0:
                ei_dict[key] = store.edge_index.to(device)

        for layer_idx, (conv, norm_dict) in enumerate(zip(self.convs, self.norms)):
            residual   = {k: v.clone() for k, v in x_dict.items()}
            h_dict     = conv(x_dict, ei_dict)
            x_dict_new = {}
            for nt in x_dict:
                h = h_dict.get(nt)
                if h is not None:
                    r = residual[nt]
                    x_dict_new[nt] = nn.functional.gelu(norm_dict[nt](h + r))
                    if layer_idx < self.n_layers - 1:
                        x_dict_new[nt] = nn.functional.dropout(
                            x_dict_new[nt], p=self.dropout, training=self.training)
                else:
                    x_dict_new[nt] = x_dict[nt]
            x_dict = x_dict_new

        return x_dict

    def forward(self, data, device, person_idx, vacancy_idx):
        x_dict   = self.encode(data, device)
        p_emb    = x_dict['person'][person_idx.to(device)]
        v_emb    = x_dict['vacancy'][vacancy_idx.to(device)]
        combined = torch.cat([p_emb, v_emb], dim=-1)
        return self.classifier(combined)


# ══════════════════════════════════════════════════════════════
# Тренування
# ══════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_true, y_proba)),
    }


def drop_edges(data, p: float):
    import copy
    d = copy.copy(data)
    for key in d.edge_types:
        store = d[key[0], key[1], key[2]]
        if hasattr(store, 'edge_index') and store.edge_index.numel() > 0:
            ei = store.edge_index
            n_keep = max(1, int(ei.size(1) * (1 - p)))
            perm   = torch.randperm(ei.size(1))[:n_keep]
            store.edge_index = ei[:, perm]
    return d


def run_epoch(model, data, device, person_idx, vacancy_idx, labels,
              criterion, optimizer, batch_size, train=True, edge_drop=0.0):
    model.train(train)
    n    = len(labels)
    perm = torch.randperm(n) if train else torch.arange(n)
    total_loss, all_p, all_l = 0.0, [], []

    aug_data = drop_edges(data, edge_drop) if (train and edge_drop > 0) else data

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pi  = person_idx[idx]
            vi  = vacancy_idx[idx]
            y   = labels[idx].to(device).unsqueeze(1)

            if train:
                optimizer.zero_grad()

            logits = model(aug_data, device, pi, vi)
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


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    SEED         = 42
    MAX_EPOCHS   = 200
    PATIENCE     = 30
    LR           = 1e-4
    WEIGHT_DECAY = 2e-3
    BATCH_SIZE   = 512
    HIDDEN       = 384
    HEADS        = 6
    DROPOUT      = 0.40   # ↓ з 0.45 — менше noisy вузлів
    NUM_LAYERS   = 3
    EDGE_DROP    = 0.10

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")
    print(f"  Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    rich_path = data_dir / "person_rich_features.csv"
    if rich_path.exists():
        rich_df = pd.read_csv(rich_path)
        n_rich  = len([c for c in rich_df.columns if c != 'candidate_id'])
        train_df = train_df.merge(rich_df, on='candidate_id', how='left')
        val_df   = val_df.merge(rich_df,   on='candidate_id', how='left')
        test_df  = test_df.merge(rich_df,  on='candidate_id', how='left')
        for df in (train_df, val_df, test_df):
            df.fillna(0, inplace=True)
        print(f"  [Rich features] +{n_rich} ознак person")
    else:
        print("  [!] person_rich_features.csv не знайдено")

    print("\nБудую гетерогенний граф v4 (8 типів вузлів, без country/language)...")
    print("─" * 70)
    graph, splits, metadata = build_hetero_graph_v4(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    feat_dims = {
        'person':         graph['person'].x.shape[1],
        'skill':          NUM_SKILLS,
        'skill_category': graph['skill_category'].x.shape[1],
        'vacancy':        graph['vacancy'].x.shape[1],
        'org':            graph['org'].x.shape[1],
        'specialty':      graph['specialty'].x.shape[1],
        'job_position':   graph['job_position'].x.shape[1],
        'product':        graph['product'].x.shape[1],
    }

    model = SchemaGNN_V4(
        metadata, feat_dims,
        hidden=HIDDEN, heads=HEADS, dropout=DROPOUT, num_layers=NUM_LAYERS
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Параметрів: {n_params:,}")

    pos   = float(tr_y.sum())
    neg   = float(len(tr_y)) - pos
    pos_w = torch.tensor([neg / pos]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR * 5, total_steps=MAX_EPOCHS,
        pct_start=0.1, anneal_strategy='cos')

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_schema_v4_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss", "val_loss", "train_f1",
                                "val_f1", "train_auc", "val_auc"]}

    print(f"\n{'='*78}")
    print(f"  SCHEMA GNN v4 — видалено country/language (шумні вузли)")
    print(f"  Вузлів: 8 типів (було 10)")
    print(f"  hidden={HIDDEN}, heads={HEADS}, layers={NUM_LAYERS}, dropout={DROPOUT}, edge_drop={EDGE_DROP}")
    print(f"  [v4] has_skill edge_attr = 0.6×endorsements_norm + 0.4×EES")
    print(f"{'='*78}")

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, graph, device, tr_pi, tr_vi, tr_y,
                       criterion, optimizer, BATCH_SIZE, train=True, edge_drop=EDGE_DROP)
        vl = run_epoch(model, graph, device, vl_pi, vl_vi, vl_y,
                       criterion, optimizer, BATCH_SIZE, train=False, edge_drop=0.0)
        scheduler.step()

        for k in ["loss", "f1", "auc_roc"]:
            history[f"train_{k.replace('_roc', '')}"].append(tr[k])
            history[f"val_{k.replace('_roc', '')}"].append(vl[k])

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
    print("  РЕЗУЛЬТАТИ НА ТЕСТІ  (Schema GNN v4)")
    print(f"{'='*65}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s}: {test_m[k]:.4f}")

    prev = {
        "Isolated":     {"accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193},
        "Transductive": {"accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202},
        "Schema v1":    {"accuracy": 0.8560, "f1": 0.8588, "auc_roc": 0.9383},
        "Schema v2":    {"accuracy": 0.8313, "f1": 0.8428, "auc_roc": 0.9164},
        "Schema v3":    {"accuracy": 0.8312, "f1": 0.8386, "auc_roc": 0.8981},
    }

    print(f"\n{'='*95}")
    print(f"  {'Метрика':12s} {'Isolated':>10} {'Transduct':>10} "
          f"{'v1':>9} {'v2':>9} {'v3':>9} {'v4':>9}")
    print(f"  {'-'*80}")
    for k in ["accuracy", "f1", "auc_roc"]:
        row = f"  {k:12s}"
        for name in prev:
            row += f" {prev[name][k]:>10.4f}"
        delta = test_m[k] - prev["Schema v3"][k]
        row += f" {test_m[k]:>9.4f}  ({'+' if delta >= 0 else ''}{delta:.4f})"
        print(row)

    # Збереження результатів
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    best_ep_idx = max(range(len(history['val_auc'])),
                      key=lambda i: history['val_auc'][i])
    epochs_list = []
    for i in range(len(history['train_loss'])):
        epochs_list.append({
            "epoch": i + 1,
            "train": {
                "loss":    round(history['train_loss'][i], 6),
                "f1":      round(history['train_f1'][i],   6),
                "auc_roc": round(history['train_auc'][i],  6),
            },
            "val": {
                "loss":    round(history['val_loss'][i], 6),
                "f1":      round(history['val_f1'][i],   6),
                "auc_roc": round(history['val_auc'][i],  6),
            },
        })

    epoch_json = {
        "model":        "SchemaGNN_v4",
        "run_date":     __import__('datetime').date.today().isoformat(),
        "total_epochs": len(epochs_list),
        "best_epoch":   best_ep_idx + 1,
        "best_val_auc": round(history['val_auc'][best_ep_idx], 6),
        "person_feat_dims": {
            "base_scaled": int(graph['person'].x.shape[1]) - NUM_LANGUAGES - NUM_COUNTRIES - 2,
            "lang_onehot": NUM_LANGUAGES,
            "country_onehot": NUM_COUNTRIES + 2,
            "total": int(graph['person'].x.shape[1]),
        },
        "vacancy_feat_dims": {
            "base_scaled": int(graph['vacancy'].x.shape[1]) - NUM_COUNTRIES - 2,
            "country_onehot": NUM_COUNTRIES + 2,
            "total": int(graph['vacancy'].x.shape[1]),
        },
        "hyperparams": {
            "hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
            "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
            "edge_drop": EDGE_DROP, "batch_size": BATCH_SIZE,
            "lr": LR, "optimizer": "AdamW", "scheduler": "OneCycleLR",
            "patience": PATIENCE,
        },
        "graph": {
            "node_types": 8,
            "removed_from_v3": ["language", "country"],
            "encoded_as_features": {
                "language": "person.x one-hot +10 dims",
                "country":  "person.x one-hot +10+2 dims, vacancy.x one-hot +10+2 dims",
            },
        },
        "test_results": {k: round(v, 6) for k, v in test_m.items()
                         if isinstance(v, float)},
        "vs_v3": {k: round(test_m[k] - prev["Schema v3"][k], 6)
                  for k in ["accuracy", "f1", "auc_roc"]},
        "epochs": epochs_list,
    }

    epochs_path = out_dir / "schema_gnn_v4_epochs.json"
    with open(epochs_path, "w", encoding="utf-8") as f:
        json.dump(epoch_json, f, indent=2, ensure_ascii=False)

    test_m_out = {**test_m, "model": "SchemaGNN_v4", "n_params": n_params,
                  "node_types": list(feat_dims.keys()),
                  "hyperparams": epoch_json["hyperparams"]}
    with open(out_dir / "schema_gnn_v4_test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_m_out, f, indent=2, ensure_ascii=False)

    # ── Автооновлення TRAINING_LOG.md ──────────────────────────────
    log_path = PROJECT_ROOT / "TRAINING_LOG.md"
    if log_path.exists():
        log_text  = log_path.read_text(encoding="utf-8")
        run_date  = epoch_json["run_date"]
        best_valauc = epoch_json["best_val_auc"]
        best_ep   = epoch_json["best_epoch"]
        total_ep  = epoch_json["total_epochs"]
        delta_auc = epoch_json["vs_v3"]["auc_roc"]
        entry = (
            f"\n### [v4-run-{run_date}] Schema GNN v4"
            f" (epoch={total_ep}, best@{best_ep})\n"
            f"Зміни vs v3: видалено `country` та `language` як вузли → one-hot у features\n"
            f"| Метрика | Val (best, ep.{best_ep}) | Test | Δ vs v3 |\n"
            f"|---------|--------------------------|------|---------|\n"
            f"| AUC-ROC | {best_valauc:.4f} | {test_m['auc_roc']:.4f}"
            f" | {'+' if delta_auc>=0 else ''}{delta_auc:.4f} |\n"
            f"| F1      | {history['val_f1'][best_ep_idx]:.4f} "
            f"| {test_m['f1']:.4f}"
            f" | {'+' if epoch_json['vs_v3']['f1']>=0 else ''}{epoch_json['vs_v3']['f1']:.4f} |\n"
            f"| Accuracy| — | {test_m['accuracy']:.4f}"
            f" | {'+' if epoch_json['vs_v3']['accuracy']>=0 else ''}{epoch_json['vs_v3']['accuracy']:.4f} |\n"
            f"| Params  | — | {n_params:,} | — |\n"
        )
        marker = "### Baseline GAT v0"
        log_text = log_text.replace(marker, entry + "\n---\n\n" + marker, 1)
        log_path.write_text(log_text, encoding="utf-8")
        print(f"  TRAINING_LOG.md оновлено")

    print(f"  Epoch JSON  → {epochs_path}  ({len(epochs_list)} епох)")
    print(f"  Checkpoint  → {ckpt_path}")
    return test_m


if __name__ == "__main__":
    main()
