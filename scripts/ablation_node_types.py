#!/usr/bin/env python3
"""
Ablation Study: вплив типів вузлів на якість SchemaGNN v3

Конфігурації:
  full_v3                – baseline (усі 10 типів вузлів)
  no_language            – без вузлів language (10 вузлів)
  no_country             – без вузлів country  (10 вузлів)
  no_product             – без вузлів product  (3  вузли)
  no_lang_country        – без language + country
  no_lang_country_product– без language + country + product

Кожна конфігурація:
  • навчається з однаковими гіперпараметрами (hidden=384, heads=6, layers=3)
  • зберігає per-epoch JSON  → results/ablation_<name>_epochs.json
  • зберігає test results    → results/ablation_<name>_test_results.json
  • фінальне зведення        → results/ablation_summary.json

Запуск:
  python scripts/ablation_node_types.py
"""

import copy
import json
import sys
import datetime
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

# ══════════════════════════════════════════════════════════════════════════════
# Константи (відповідають train_gat_hetero_v3.py)
# ══════════════════════════════════════════════════════════════════════════════

ALL_SQL_SKILLS = [
    'Python', 'JavaScript', 'Java', 'C++', 'Go', 'Solidity', 'React',
    'Node.js', 'Django', 'Spring Boot', 'MySQL', 'PostgreSQL', 'MongoDB',
    'Redis', 'Machine Learning', 'Deep Learning', 'TensorFlow', 'PyTorch',
    'NLP', 'Computer Vision', 'Ethereum', 'Smart Contracts', 'DeFi',
    'Web3.js', 'Project Management', 'Agile/Scrum', 'Business Analysis',
    'Digital Marketing', 'SEO', 'Financial Modeling', 'Leadership',
    'Communication', 'Critical Thinking', 'Teamwork', 'UI/UX Design',
    'Figma', 'Adobe Photoshop',
]
NUM_SKILLS = len(ALL_SQL_SKILLS)
SKILL_TO_IDX = {s: i for i, s in enumerate(ALL_SQL_SKILLS)}

SKILL_CATEGORIES = [
    'IT', 'Programming', 'Database', 'AI', 'Blockchain',
    'Business', 'Management', 'Marketing', 'Finance',
    'SoftSkills', 'Communication', 'Leadership', 'Design',
    'Engineering', 'NaturalSciences',
]
NUM_CATEGORIES = len(SKILL_CATEGORIES)

SKILL_TO_CAT_IDX = [
    1, 1, 1, 1, 1, 4, 1, 1, 1, 1,   # 0-9
    2, 2, 2, 2, 3, 3, 3, 3, 3, 3,   # 10-19
    4, 4, 4, 4, 6, 6, 5, 7, 7, 8,   # 20-29
    11, 10, 9, 9, 12, 12, 12,        # 30-36
]
CAT_PARENT_EDGES = [(0,1),(0,2),(0,3),(0,4),(5,6),(5,7),(5,8),(9,10),(9,11)]

LANGUAGES = ['Ukrainian','English','German','Polish','French',
             'Spanish','Chinese','Russian','Italian','Japanese']
NUM_LANGUAGES = len(LANGUAGES)
LANG_TO_IDX = {l: i for i, l in enumerate(LANGUAGES)}

COUNTRIES = ['UA','PL','DE','US','GB','FR','NL','CZ','RO','SK']
NUM_COUNTRIES = len(COUNTRIES)
COUNTRY_TO_IDX = {c: i for i, c in enumerate(COUNTRIES)}

SPECIALTIES = [
    ('121','Software Engineering'), ('122','Computer Science'),
    ('123','Computer Engineering'), ('124','Systems Analysis'),
    ('126','Information Systems'),  ('113','Applied Mathematics'),
    ('151','Automation'),
]
NUM_SPECIALTIES = len(SPECIALTIES)

SPECIALTY_COVERS = {
    0: [1, 3], 1: [1, 2, 3], 2: [1, 0], 3: [2, 5],
    4: [2, 0], 5: [3, 0], 6: [0, 13],
}
EDU_LEVEL_TO_SPECIALTY = {0: None, 1: 6, 2: 0, 3: 3, 4: 5}

JOB_POSITIONS = ['Junior','Middle','Senior','Lead','Manager','Director']
NUM_POSITIONS = len(JOB_POSITIONS)

PRODUCT_TYPES = ['Software','Educational','Service']
NUM_PRODUCT_TYPES = len(PRODUCT_TYPES)

CSV_CAND_SKILLS = ['Python','Java','JavaScript','SQL','ML','Docker','Git','React']
CSV_VAC_SKILLS  = ['Python','Java','JavaScript','SQL','ML','Docker']
CSV_SKILL_TO_SQL_IDX = {
    'Python':0,'Java':2,'JavaScript':1,'SQL':10,
    'ML':14,'Docker':4,'Git':25,'React':6,
}
ORG_TYPE_TO_COUNTRY = {0:[0], 1:[0,1,2,3], 2:[0]}

PERSON_BASE_COLS = [
    'candidate_age', 'candidate_education_level', 'candidate_gpa',
    'candidate_university_rank', 'candidate_years_experience',
    'candidate_ees_score', 'candidate_internships_count',
    'candidate_projects_count', 'candidate_endorsements_count',
    'candidate_blockchain_verified', 'candidate_tokens_earned',
    'candidate_github_stars', 'candidate_github_commits',
    'candidate_publications_count', 'candidate_skills_count',
    'candidate_english_level',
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


# ══════════════════════════════════════════════════════════════════════════════
# Побудова графа (з підтримкою disabled_nodes)
# ══════════════════════════════════════════════════════════════════════════════

def build_graph(train_df, val_df, test_df, disabled_nodes: set):
    """
    disabled_nodes: множина типів вузлів, які ВИМИКАЮТЬСЯ.
    Допустимі значення: {'language', 'country', 'product'}
    """
    def enabled(nt):
        return nt not in disabled_nodes

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    unique_cand = sorted(all_df['candidate_id'].unique())
    unique_vac  = sorted(all_df['vacancy_id'].unique())
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: i for i, vid in enumerate(unique_vac)}
    N_cand, N_vac = len(unique_cand), len(unique_vac)

    n_train  = len(train_df)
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

    p_feat = np.zeros((N_cand, p_sc.shape[1]), dtype=np.float32)
    p_cnt  = np.zeros(N_cand, dtype=np.int32)
    v_feat = np.zeros((N_vac, v_sc.shape[1]), dtype=np.float32)
    v_cnt  = np.zeros(N_vac, dtype=np.int32)

    ees_per_cand    = {}
    edu_per_cand    = {}
    eng_per_cand    = {}
    proj_per_cand   = {}
    tok_per_cand    = {}
    vac_level_per_vac = {}

    for i, row in all_df.iterrows():
        ci = cand_to_idx[row['candidate_id']]
        vi = vac_to_idx[row['vacancy_id']]
        p_feat[ci] += p_sc[i]; p_cnt[ci] += 1
        v_feat[vi] += v_sc[i]; v_cnt[vi] += 1
        ees_per_cand[ci]  = float(row.get('candidate_ees_score', 50)) / 100.0
        edu_per_cand[ci]  = int(row.get('candidate_education_level', 0))
        eng_per_cand[ci]  = float(row.get('candidate_english_level', 0))
        proj_per_cand[ci] = float(row.get('candidate_projects_count', 0))
        tok_per_cand[ci]  = float(row.get('candidate_blockchain_verified', 0))
        vl = int(row.get('vacancy_position_level', 0))
        vac_level_per_vac[vi] = min(vl, NUM_POSITIONS - 1)

    p_feat /= np.maximum(p_cnt, 1)[:, None]
    v_feat /= np.maximum(v_cnt, 1)[:, None]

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

    cat_feat = np.zeros((NUM_CATEGORIES, NUM_CATEGORIES + 1), dtype=np.float32)
    root_cats = {0, 5, 9, 12, 13, 14}
    for i in range(NUM_CATEGORIES):
        cat_feat[i, i] = 1.0
        cat_feat[i, NUM_CATEGORIES] = 1.0 if i in root_cats else 0.0

    lang_feat = np.eye(NUM_LANGUAGES, dtype=np.float32)

    country_feat = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES + 2), dtype=np.float32)
    eu_countries = {1, 2, 5, 6, 7, 8, 9}
    for i, iso in enumerate(COUNTRIES):
        country_feat[i, i] = 1.0
        country_feat[i, NUM_COUNTRIES]     = 1.0 if i in eu_countries else 0.0
        country_feat[i, NUM_COUNTRIES + 1] = 1.0 if i == 0 else 0.0

    spec_feat = np.zeros((NUM_SPECIALTIES, NUM_SPECIALTIES + 4), dtype=np.float32)
    bachelor_specs = {0, 1, 2}
    master_specs   = {3, 4}
    phd_specs      = {5}
    for i in range(NUM_SPECIALTIES):
        spec_feat[i, i] = 1.0
        spec_feat[i, NUM_SPECIALTIES]     = 1.0 if i in bachelor_specs else 0.0
        spec_feat[i, NUM_SPECIALTIES + 1] = 1.0 if i in master_specs   else 0.0
        spec_feat[i, NUM_SPECIALTIES + 2] = 1.0 if i in phd_specs      else 0.0
        spec_feat[i, NUM_SPECIALTIES + 3] = 0.8 if i <= 4 else 0.6

    salary_ranges = [
        (25000, 40000), (50000, 80000), (90000, 150000),
        (120000, 200000), (80000, 130000), (150000, 250000),
    ]
    pos_feat = np.zeros((NUM_POSITIONS, NUM_POSITIONS + 2), dtype=np.float32)
    max_sal = 250000.0
    for i in range(NUM_POSITIONS):
        pos_feat[i, i] = 1.0
        pos_feat[i, NUM_POSITIONS]     = salary_ranges[i][0] / max_sal
        pos_feat[i, NUM_POSITIONS + 1] = salary_ranges[i][1] / max_sal

    prod_feat = np.array([
        [1, 0, 0, 0.5, 0.6],
        [0, 1, 0, 1.0, 0.8],
        [0, 0, 1, 0.3, 0.4],
    ], dtype=np.float32)

    # ── Ребра ─────────────────────────────────────────────────────────────────

    def dedup(src, dst, attr=None):
        if attr:
            seen = {}
            for s, d, a in zip(src, dst, attr):
                if (s, d) not in seen:
                    seen[(s, d)] = a
            pairs = list(seen.items())
            return [p[0][0] for p in pairs], [p[0][1] for p in pairs], [p[1] for p in pairs]
        pairs = list(set(zip(src, dst)))
        return [p[0] for p in pairs], [p[1] for p in pairs], None

    # person → skill
    ps_s, ps_d, ps_prof = [], [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        ees = ees_per_cand.get(ci, 0.5)
        for csv_skill in CSV_CAND_SKILLS:
            col = f'candidate_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                ps_s.append(ci); ps_d.append(sql_idx); ps_prof.append(ees)
    ps_s, ps_d, ps_prof = dedup(ps_s, ps_d, ps_prof)

    # vacancy → skill
    vr_s, vr_d = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for csv_skill in CSV_VAC_SKILLS:
            col = f'vacancy_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                vr_s.append(vi); vr_d.append(sql_idx)
    vr_s, vr_d, _ = dedup(vr_s, vr_d)

    # skill → category
    sc_s = list(range(NUM_SKILLS))
    sc_d = SKILL_TO_CAT_IDX[:]

    # category hierarchy
    cp_s = [e[0] for e in CAT_PARENT_EDGES]
    cp_d = [e[1] for e in CAT_PARENT_EDGES]

    # vacancy → org
    vo_s, vo_d = [], []
    for i, row in all_df.iterrows():
        vi  = vac_to_idx[row['vacancy_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            vo_s.append(vi); vo_d.append(oi)
    vo_s, vo_d, _ = dedup(vo_s, vo_d)

    # person → org
    co_s, co_d = [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            co_s.append(ci); co_d.append(oi)
    co_s, co_d, _ = dedup(co_s, co_d)

    # person → language
    pl_s, pl_d = [], []
    if enabled('language'):
        for ci in range(N_cand):
            pl_s.append(ci); pl_d.append(0)
            if eng_per_cand.get(ci, 0) > 0:
                pl_s.append(ci); pl_d.append(1)
        pl_s, pl_d, _ = dedup(pl_s, pl_d)

    # org → country
    ol_s, ol_d = [], []
    if enabled('country'):
        for k, oi in org_to_idx.items():
            org_type = int(k[0]) if len(k) > 0 else 0
            countries = ORG_TYPE_TO_COUNTRY.get(org_type, [0])
            for ci in countries:
                ol_s.append(oi); ol_d.append(ci)
        ol_s, ol_d, _ = dedup(ol_s, ol_d)

    # person → country
    pc_s, pc_d = [], []
    if enabled('country'):
        pc_s = list(range(N_cand))
        pc_d = [0] * N_cand

    # person → specialty
    psp_s, psp_d = [], []
    for ci, edu_lvl in edu_per_cand.items():
        sp_idx = EDU_LEVEL_TO_SPECIALTY.get(edu_lvl)
        if sp_idx is not None:
            psp_s.append(ci); psp_d.append(sp_idx)
    for ci, has_tok in tok_per_cand.items():
        if has_tok > 0:
            psp_s.append(ci); psp_d.append(0)
    psp_s, psp_d, _ = dedup(psp_s, psp_d)

    # org → specialty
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

    # specialty → skill_category
    spc_s, spc_d = [], []
    for sp_idx, cat_list in SPECIALTY_COVERS.items():
        for cat_idx in cat_list:
            spc_s.append(sp_idx); spc_d.append(cat_idx)

    # vacancy → job_position
    vjp_s, vjp_d = [], []
    for vi, pos_lvl in vac_level_per_vac.items():
        vjp_s.append(vi); vjp_d.append(pos_lvl)
    vjp_s, vjp_d, _ = dedup(vjp_s, vjp_d)

    # person → job_position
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

    # person → product
    pp_s, pp_d = [], []
    if enabled('product'):
        for ci in range(N_cand):
            if proj_per_cand.get(ci, 0) > 0:
                pp_s.append(ci); pp_d.append(0)
            if tok_per_cand.get(ci, 0) > 0:
                pp_s.append(ci); pp_d.append(1)
        pp_s, pp_d, _ = dedup(pp_s, pp_d)

    # org → product
    oprod_s, oprod_d = [], []
    if enabled('product'):
        for k, oi in org_to_idx.items():
            org_type = int(k[0]) if len(k) > 0 else 0
            if org_type == 1:
                oprod_s.append(oi); oprod_d.append(0)
            elif org_type == 0:
                oprod_s.append(oi); oprod_d.append(1)
        oprod_s, oprod_d, _ = dedup(oprod_s, oprod_d)

    # ── HeteroData ────────────────────────────────────────────────────────────
    data = HeteroData()

    data['person'].x         = torch.tensor(p_feat, dtype=torch.float)
    data['skill'].num_nodes  = NUM_SKILLS
    data['skill_category'].x = torch.tensor(cat_feat, dtype=torch.float)
    data['vacancy'].x        = torch.tensor(v_feat, dtype=torch.float)
    data['org'].x            = torch.tensor(org_feat, dtype=torch.float)
    if enabled('language'):
        data['language'].x   = torch.tensor(lang_feat, dtype=torch.float)
    if enabled('country'):
        data['country'].x    = torch.tensor(country_feat, dtype=torch.float)
    data['specialty'].x      = torch.tensor(spec_feat, dtype=torch.float)
    data['job_position'].x   = torch.tensor(pos_feat, dtype=torch.float)
    if enabled('product'):
        data['product'].x    = torch.tensor(prod_feat, dtype=torch.float)

    def add_bidir(src, dst, rel_fwd, rel_rev, nt_src, nt_dst, edge_attr=None):
        if not src:
            return
        ei  = torch.tensor([src, dst], dtype=torch.long)
        rei = ei.flip(0)
        data[nt_src, rel_fwd, nt_dst].edge_index = ei
        data[nt_dst, rel_rev, nt_src].edge_index = rei
        if edge_attr is not None:
            ea = torch.tensor(edge_attr, dtype=torch.float).unsqueeze(1)
            data[nt_src, rel_fwd, nt_dst].edge_attr = ea
            data[nt_dst, rel_rev, nt_src].edge_attr = ea

    def add_undir(src, dst, rel, nt_src, nt_dst):
        if src:
            data[nt_src, rel, nt_dst].edge_index = torch.tensor([src, dst], dtype=torch.long)

    add_bidir(ps_s, ps_d, 'has_skill', 'rev_has_skill', 'person', 'skill', edge_attr=ps_prof)
    add_bidir(vr_s, vr_d, 'requires_skill', 'rev_req_skill', 'vacancy', 'skill')
    add_bidir(sc_s, sc_d, 'in_category', 'has_skill_type', 'skill', 'skill_category')
    if cp_s:
        add_undir(cp_s, cp_d, 'parent_of', 'skill_category', 'skill_category')
    if vo_s:
        add_bidir(vo_s, vo_d, 'posted_by', 'rev_posted', 'vacancy', 'org')
    if co_s:
        add_bidir(co_s, co_d, 'worked_at', 'rev_worked', 'person', 'org')
    if pl_s and enabled('language'):
        add_bidir(pl_s, pl_d, 'speaks', 'spoken_by', 'person', 'language')
    if ol_s and enabled('country'):
        add_bidir(ol_s, ol_d, 'based_in', 'hosts_org', 'org', 'country')
    if pc_s and enabled('country'):
        add_bidir(pc_s, pc_d, 'from_country', 'has_citizen', 'person', 'country')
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
    if pp_s and enabled('product'):
        add_bidir(pp_s, pp_d, 'contributes_to', 'has_contributor', 'person', 'product')
    if oprod_s and enabled('product'):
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

    splits = {
        'train': df_to_split(train_df),
        'val':   df_to_split(val_df),
        'test':  df_to_split(test_df),
    }

    feat_dims = {'person': p_sc.shape[1], 'skill': NUM_SKILLS,
                 'skill_category': cat_feat.shape[1],
                 'vacancy': v_sc.shape[1], 'org': org_feat.shape[1]}
    if enabled('language'):
        feat_dims['language'] = lang_feat.shape[1]
    if enabled('country'):
        feat_dims['country'] = country_feat.shape[1]
    feat_dims['specialty']    = spec_feat.shape[1]
    feat_dims['job_position'] = pos_feat.shape[1]
    if enabled('product'):
        feat_dims['product'] = prod_feat.shape[1]

    return data, splits, data.metadata(), feat_dims


# ══════════════════════════════════════════════════════════════════════════════
# Модель
# ══════════════════════════════════════════════════════════════════════════════

class SchemaGNN(nn.Module):
    def __init__(self, metadata, feat_dims, hidden=384, heads=6,
                 dropout=0.45, num_layers=3):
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
                    nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU())

        self.convs = nn.ModuleList([
            HGTConv(hidden, hidden, metadata, heads=heads)
            for _ in range(num_layers)])

        self.norms = nn.ModuleList([
            nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in node_types})
            for _ in range(num_layers)])

        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384),        nn.LayerNorm(384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, 128),        nn.GELU(),         nn.Dropout(dropout * 0.7),
            nn.Linear(128, 1),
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
            residual = {k: v.clone() for k, v in x_dict.items()}
            h_dict   = conv(x_dict, ei_dict)
            x_dict_new = {}
            for nt in x_dict:
                h = h_dict.get(nt)
                if h is not None:
                    x_dict_new[nt] = nn.functional.gelu(
                        norm_dict[nt](h + residual[nt]))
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
        return self.classifier(torch.cat([p_emb, v_emb], dim=-1))


# ══════════════════════════════════════════════════════════════════════════════
# Тренування
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_proba):
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   float(roc_auc_score(y_true, y_proba)),
    }


def drop_edges(data, p):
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


# ══════════════════════════════════════════════════════════════════════════════
# Ablation конфігурації
# ══════════════════════════════════════════════════════════════════════════════

ABLATION_CONFIGS = [
    {
        "name":          "full_v3",
        "disabled_nodes": set(),
        "description":   "Усі 10 типів вузлів (baseline v3)",
        "node_count":    10,
    },
    {
        "name":           "no_language",
        "disabled_nodes": {"language"},
        "description":    "Без language (10 вузлів)",
        "node_count":     9,
    },
    {
        "name":           "no_country",
        "disabled_nodes": {"country"},
        "description":    "Без country (10 вузлів)",
        "node_count":     9,
    },
    {
        "name":           "no_product",
        "disabled_nodes": {"product"},
        "description":    "Без product (3 вузли)",
        "node_count":     9,
    },
    {
        "name":           "no_lang_country",
        "disabled_nodes": {"language", "country"},
        "description":    "Без language + country",
        "node_count":     8,
    },
    {
        "name":           "no_lang_country_product",
        "disabled_nodes": {"language", "country", "product"},
        "description":    "Без language + country + product (тільки 7 вузлів)",
        "node_count":     7,
    },
]

# Гіперпараметри (однакові для всіх конфігурацій — чиста ablation)
SEED         = 42
MAX_EPOCHS   = 150
PATIENCE     = 25
LR           = 1e-4
WEIGHT_DECAY = 2e-3
BATCH_SIZE   = 512
HIDDEN       = 384
HEADS        = 6
DROPOUT      = 0.45
NUM_LAYERS   = 3
EDGE_DROP    = 0.10


def train_config(cfg, train_df, val_df, test_df, device, out_dir):
    name     = cfg["name"]
    disabled = cfg["disabled_nodes"]

    print(f"\n{'='*72}")
    print(f"  ABLATION: {name}  —  {cfg['description']}")
    print(f"{'='*72}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    graph, splits, metadata, feat_dims = build_graph(
        train_df, val_df, test_df, disabled_nodes=disabled)

    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    print(f"  Вузлів:  {', '.join(feat_dims.keys())}")
    print(f"  Параметрів feat_dims: {feat_dims}")

    model = SchemaGNN(
        metadata, feat_dims,
        hidden=HIDDEN, heads=HEADS, dropout=DROPOUT, num_layers=NUM_LAYERS
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Параметрів моделі: {n_params:,}")

    pos   = float(tr_y.sum())
    neg   = float(len(tr_y)) - pos
    pos_w = torch.tensor([neg / pos]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR * 5, total_steps=MAX_EPOCHS,
        pct_start=0.1, anneal_strategy='cos')

    ckpt_path = PROJECT_ROOT / "models" / "gat" / f"ablation_{name}_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss","val_loss","train_f1","val_f1","train_auc","val_auc"]}

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = run_epoch(model, graph, device, tr_pi, tr_vi, tr_y,
                       criterion, optimizer, BATCH_SIZE, train=True, edge_drop=EDGE_DROP)
        vl = run_epoch(model, graph, device, vl_pi, vl_vi, vl_y,
                       criterion, optimizer, BATCH_SIZE, train=False)
        scheduler.step()

        for k in ["loss", "f1", "auc_roc"]:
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

        print(f"  ep{epoch:3d}  loss={tr['loss']:.4f}/{vl['loss']:.4f}  "
              f"F1={tr['f1']:.4f}/{vl['f1']:.4f}  "
              f"AUC={tr['auc_roc']:.4f}/{vl['auc_roc']:.4f}{tag}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stopping @ epoch {epoch}")
            break

    # Оцінка на тесті
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = run_epoch(model, graph, device, te_pi, te_vi, te_y,
                       criterion, optimizer, BATCH_SIZE, train=False)

    best_ep_idx = max(range(len(history['val_auc'])),
                      key=lambda i: history['val_auc'][i])
    overfitting_gap = history['train_auc'][best_ep_idx] - history['val_auc'][best_ep_idx]

    print(f"\n  --- {name} TEST ---")
    for k in ["accuracy", "f1", "auc_roc"]:
        print(f"  {k}: {test_m[k]:.4f}")
    print(f"  Overfitting gap (best epoch): {overfitting_gap:.4f}")

    # ── Збереження per-epoch JSON ─────────────────────────────────────────────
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
        "model":           "SchemaGNN_ablation",
        "config_name":     name,
        "description":     cfg["description"],
        "disabled_nodes":  list(disabled),
        "active_node_types": list(feat_dims.keys()),
        "node_count":      len(feat_dims),
        "run_date":        datetime.date.today().isoformat(),
        "total_epochs":    len(epochs_list),
        "best_epoch":      best_ep_idx + 1,
        "best_val_auc":    round(best_val_auc, 6),
        "overfitting_gap": round(overfitting_gap, 4),
        "n_params":        n_params,
        "hyperparams": {
            "hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
            "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
            "edge_drop": EDGE_DROP, "batch_size": BATCH_SIZE,
            "lr": LR, "optimizer": "AdamW", "scheduler": "OneCycleLR",
            "patience": PATIENCE,
        },
        "test_results":    {k: round(v, 6) for k, v in test_m.items()
                            if isinstance(v, float)},
        "epochs":          epochs_list,
    }

    epochs_path = out_dir / f"ablation_{name}_epochs.json"
    with open(epochs_path, "w", encoding="utf-8") as f:
        json.dump(epoch_json, f, indent=2, ensure_ascii=False)
    print(f"  Epoch JSON → {epochs_path}")

    # ── Test results JSON ─────────────────────────────────────────────────────
    test_json = {
        **test_m,
        "model":           "SchemaGNN_ablation",
        "config_name":     name,
        "description":     cfg["description"],
        "disabled_nodes":  list(disabled),
        "active_node_types": list(feat_dims.keys()),
        "node_count":      len(feat_dims),
        "n_params":        n_params,
        "best_epoch":      best_ep_idx + 1,
        "best_val_auc":    round(best_val_auc, 6),
        "overfitting_gap": round(overfitting_gap, 4),
        "run_date":        datetime.date.today().isoformat(),
    }
    test_path = out_dir / f"ablation_{name}_test_results.json"
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_json, f, indent=2, ensure_ascii=False)

    return test_json


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Ablation study: {len(ABLATION_CONFIGS)} конфігурацій\n")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")
    print(f"Дані: Train={len(train_df):,}  Val={len(val_df):,}  Test={len(test_df):,}")

    rich_path = data_dir / "person_rich_features.csv"
    if rich_path.exists():
        rich_df  = pd.read_csv(rich_path)
        train_df = train_df.merge(rich_df, on='candidate_id', how='left')
        val_df   = val_df.merge(rich_df,   on='candidate_id', how='left')
        test_df  = test_df.merge(rich_df,  on='candidate_id', how='left')
        for df in (train_df, val_df, test_df):
            df.fillna(0, inplace=True)
        print(f"[Rich features] підключено\n")

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    all_results = []
    for cfg in ABLATION_CONFIGS:
        result = train_config(cfg, train_df, val_df, test_df, device, out_dir)
        all_results.append(result)

    # ── Зведена таблиця ───────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"  ABLATION STUDY — ПІДСУМОК")
    print(f"{'='*90}")
    print(f"  {'Config':<28} {'Nodes':>6} {'AUC-ROC':>9} {'F1':>8} {'Acc':>8} {'Gap':>8}")
    print(f"  {'-'*70}")
    for r in all_results:
        disabled_str = ",".join(sorted(r["disabled_nodes"])) if r["disabled_nodes"] else "—"
        print(f"  {r['config_name']:<28} {r['node_count']:>6} "
              f"{r['auc_roc']:>9.4f} {r['f1']:>8.4f} {r['accuracy']:>8.4f} "
              f"{r['overfitting_gap']:>8.4f}  [{disabled_str}]")

    # Baseline v3 (з попереднього запуску)
    baseline_v3 = {
        "auc_roc": 0.8999, "f1": 0.8294, "accuracy": 0.8173,
        "config_name": "full_v3_prev", "description": "Попередній запуск v3",
    }

    summary = {
        "study":       "Ablation: вплив типів вузлів language / country / product",
        "run_date":    datetime.date.today().isoformat(),
        "base_model":  "SchemaGNN_v3 (HGTConv, hidden=384, heads=6, layers=3)",
        "hyperparams": {"hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
                        "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
                        "edge_drop": EDGE_DROP, "batch_size": BATCH_SIZE,
                        "lr": LR, "patience": PATIENCE},
        "baseline_v3_prev": baseline_v3,
        "configs": all_results,
        "analysis": _analyze(all_results),
    }

    summary_path = out_dir / "ablation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Зведення → {summary_path}")
    print(f"  Усі результати збережено в results/ablation_*.json")


def _analyze(results: list) -> dict:
    """Автоматичний аналіз: які вузли корисні, які шкодять."""
    full = next((r for r in results if r["config_name"] == "full_v3"), None)
    if full is None:
        return {}

    analysis = {}
    for cfg_name, disabled in [
        ("no_language",             ["language"]),
        ("no_country",              ["country"]),
        ("no_product",              ["product"]),
        ("no_lang_country",         ["language", "country"]),
        ("no_lang_country_product", ["language", "country", "product"]),
    ]:
        r = next((x for x in results if x["config_name"] == cfg_name), None)
        if r is None:
            continue
        delta_auc = round(r["auc_roc"] - full["auc_roc"], 4)
        delta_f1  = round(r["f1"]      - full["f1"],      4)
        verdict = "шкодить" if delta_auc < -0.005 else (
                  "нейтральний" if abs(delta_auc) <= 0.005 else "корисний")
        analysis[cfg_name] = {
            "disabled":  disabled,
            "delta_auc": delta_auc,
            "delta_f1":  delta_f1,
            "verdict":   verdict,
        }
    return analysis


if __name__ == "__main__":
    main()
