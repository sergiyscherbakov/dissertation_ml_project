#!/usr/bin/env python3
"""
Schema GNN v9 — Compact Hybrid (hidden 384 → 128)

╔══════════════════════════════════════════════════════════════════════╗
║  ЗМІНИ ПОРІВНЯНО З v8                                                 ║
╠══════════════════════════════════════════════════════════════════════╣
║  Проблема v8: gap=0.040 на best ep.123 (train 0.959 / val 0.919)    ║
║  Модель 22.9M параметрів — занадто велика для даних                  ║
║                                                                       ║
║  Рішення: різко зменшити ємність GNN-енкодера                        ║
║                                                                       ║
║  1. hidden: 384 → 128  (heads: 6 → 4, 128/4=32)                    ║
║     Параметрів: 22.9M → ~4M                                          ║
║     Очікуємо: gap 0.040 → ~0.005, val AUC → 0.930+                  ║
║                                                                       ║
║  2. Classifier: [GNN_p(128)|GNN_v(128)|raw_p(32)|raw_v(8)]→256→64→1 ║
║     Пропорційно зменшений відповідно до нового hidden                ║
║                                                                       ║
║  3. Все інше = v8:                                                    ║
║     dropout=0.50, feat_mask_p=0.25, patience=50,                     ║
║     layers=3, weight_decay=5e-3, batch=1024,                         ║
║     label_smooth=0.05, edge_drop=0.10                                ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import json, sys, copy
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
# Константи (ідентичні v3)
# ══════════════════════════════════════════════════════════════
ALL_SQL_SKILLS = [
    'Python', 'JavaScript', 'Java', 'C++', 'Go',
    'Solidity', 'React', 'Node.js', 'Django', 'Spring Boot',
    'MySQL', 'PostgreSQL', 'MongoDB', 'Redis',
    'Machine Learning', 'Deep Learning', 'TensorFlow', 'PyTorch',
    'NLP', 'Computer Vision',
    'Ethereum', 'Smart Contracts', 'DeFi', 'Web3.js',
    'Project Management', 'Agile/Scrum', 'Business Analysis',
    'Digital Marketing', 'SEO', 'Financial Modeling',
    'Leadership', 'Communication', 'Critical Thinking', 'Teamwork',
    'UI/UX Design', 'Figma', 'Adobe Photoshop',
    'Docker', 'Git',   # стовпці candidate_skill_Docker і candidate_skill_Git мають власні вузли (виправлення 23.12.2026)
]
NUM_SKILLS = len(ALL_SQL_SKILLS)  # 39

SKILL_CATEGORIES = [
    'IT', 'Programming', 'Database', 'AI', 'Blockchain',
    'Business', 'Management', 'Marketing', 'Finance',
    'SoftSkills', 'Communication', 'Leadership',
    'Design', 'Engineering', 'NaturalSciences',
]
NUM_CATEGORIES = len(SKILL_CATEGORIES)  # 15

SKILL_TO_CAT_IDX = [
    1, 1, 1, 1, 1, 4, 1, 1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3, 3, 3,
    4, 4, 4, 4,
    6, 6, 5, 7, 7, 8,
    11, 10, 9, 9,
    12, 12, 12,
    0, 1,   # Docker → IT, Git → Programming
]

CAT_PARENT_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4),
    (5, 6), (5, 7), (5, 8),
    (9, 10), (9, 11),
]

LANGUAGES = ['Ukrainian', 'English', 'German', 'Polish', 'French',
             'Spanish', 'Chinese', 'Russian', 'Italian', 'Japanese']
NUM_LANGUAGES = len(LANGUAGES)

COUNTRIES = ['UA', 'PL', 'DE', 'US', 'GB', 'FR', 'NL', 'CZ', 'RO', 'SK']
NUM_COUNTRIES = len(COUNTRIES)
EU_COUNTRIES = {1, 2, 5, 6, 7, 8, 9}

SPECIALTIES = [
    ('121', 'Software Engineering'), ('122', 'Computer Science'),
    ('123', 'Computer Engineering'), ('124', 'Systems Analysis'),
    ('126', 'Information Systems'),  ('113', 'Applied Mathematics'),
    ('151', 'Automation'),
]
NUM_SPECIALTIES = len(SPECIALTIES)
SPECIALTY_COVERS = {
    0: [1, 3], 1: [1, 2, 3], 2: [1, 0],
    3: [2, 5], 4: [2, 0], 5: [3, 0], 6: [0, 13],
}
EDU_LEVEL_TO_SPECIALTY = {0: None, 1: 6, 2: 0, 3: 3, 4: 5}

JOB_POSITIONS = ['Junior', 'Middle', 'Senior', 'Lead', 'Manager', 'Director']
NUM_POSITIONS = len(JOB_POSITIONS)
SALARY_RANGES = [
    (25000, 40000), (50000, 80000),  (90000, 150000),
    (120000, 200000), (80000, 130000), (150000, 250000),
]

PRODUCT_TYPES = ['Software', 'Educational', 'Service']
NUM_PRODUCT_TYPES = len(PRODUCT_TYPES)

CSV_CAND_SKILLS = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker', 'Git', 'React']
CSV_VAC_SKILLS  = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']
CSV_SKILL_TO_SQL_IDX = {
    'Python': 0, 'Java': 2, 'JavaScript': 1, 'SQL': 10,
    'ML': 14, 'Docker': 37, 'Git': 38, 'React': 6,
}
ORG_TYPE_TO_COUNTRY = {
    0: [0], 1: [0, 1, 2, 3], 2: [0],
}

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


# ══════════════════════════════════════════════════════════════
# Побудова графа — ідентично v3
# ══════════════════════════════════════════════════════════════

def build_hetero_graph_v9(train_df, val_df, test_df):
    """
    Граф ідентичний v3 (10 типів вузлів, ~40 типів ребер).
    Регуляризація відбувається в моделі та тренувальному циклі.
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
    p_cols = [c for c in PERSON_BASE_COLS  if c in all_df.columns]
    v_cols = [c for c in VACANCY_BASE_COLS if c in all_df.columns]

    p_raw = all_df[p_cols].fillna(0).values.astype(np.float32)
    v_raw = all_df[v_cols].fillna(0).values.astype(np.float32)
    scaler_p.fit(p_raw[:n_train]); scaler_v.fit(v_raw[:n_train])
    p_sc = scaler_p.transform(p_raw)
    v_sc = scaler_v.transform(v_raw)

    p_feat = np.zeros((N_cand, p_sc.shape[1]), dtype=np.float32)
    p_cnt  = np.zeros(N_cand, dtype=np.int32)
    v_feat = np.zeros((N_vac, v_sc.shape[1]), dtype=np.float32)
    v_cnt  = np.zeros(N_vac, dtype=np.int32)

    ees_per_cand = {}; edu_per_cand = {}; eng_per_cand = {}
    proj_per_cand = {}; tok_per_cand = {}; vac_level_per_vac = {}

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
        # vacancy_position_level 1 Junior, 2 Middle, 3 Senior → job_position[0], [1], [2]
        vac_level_per_vac[vi] = min(max(vl - 1, 0), NUM_POSITIONS - 1)

    p_feat /= np.maximum(p_cnt, 1)[:, None]
    v_feat /= np.maximum(v_cnt, 1)[:, None]

    # Org
    vac_comp_cols = ['vacancy_company_type', 'vacancy_company_size',
                     'vacancy_remote_allowed', 'vacancy_position_level']
    vac_comp_cols = [c for c in vac_comp_cols if c in all_df.columns]
    org_keys   = all_df[vac_comp_cols[:2]].drop_duplicates().values
    org_to_idx = {tuple(r): i for i, r in enumerate(org_keys)}
    N_org = len(org_to_idx)

    org_feat = np.zeros((N_org, 6), dtype=np.float32)
    for k, oi in org_to_idx.items():
        ot = int(k[0]) - 1 if len(k) > 0 else 0   # vacancy_company_type 1 продуктова, 2 аутсорсинг, 3 сервісна → 0, 1, 2
        os = float(k[1]) if len(k) > 1 else 0.0
        org_feat[oi] = [ot/2.0, os,
                        1.0 if ot==0 else 0.0,
                        1.0 if ot==1 else 0.0,
                        1.0 if ot==2 else 0.0,
                        1.0 if ot==1 else 0.0]
    sc_o = StandardScaler(); sc_o.fit(org_feat)
    org_feat = sc_o.transform(org_feat).astype(np.float32)

    # skill_category
    cat_feat = np.zeros((NUM_CATEGORIES, NUM_CATEGORIES + 1), dtype=np.float32)
    root_cats = {0, 5, 9, 12, 13, 14}
    for i in range(NUM_CATEGORIES):
        cat_feat[i, i] = 1.0
        cat_feat[i, NUM_CATEGORIES] = 1.0 if i in root_cats else 0.0

    # language
    lang_feat = np.eye(NUM_LANGUAGES, dtype=np.float32)

    # country
    country_feat = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES + 2), dtype=np.float32)
    for i in range(NUM_COUNTRIES):
        country_feat[i, i] = 1.0
        country_feat[i, NUM_COUNTRIES]     = 1.0 if i in EU_COUNTRIES else 0.0
        country_feat[i, NUM_COUNTRIES + 1] = 1.0 if i == 0 else 0.0

    # specialty
    bachelor_specs={0,1,2}; master_specs={3,4}; phd_specs={5}
    spec_feat = np.zeros((NUM_SPECIALTIES, NUM_SPECIALTIES + 4), dtype=np.float32)
    for i in range(NUM_SPECIALTIES):
        spec_feat[i, i] = 1.0
        spec_feat[i, NUM_SPECIALTIES]     = 1.0 if i in bachelor_specs else 0.0
        spec_feat[i, NUM_SPECIALTIES + 1] = 1.0 if i in master_specs   else 0.0
        spec_feat[i, NUM_SPECIALTIES + 2] = 1.0 if i in phd_specs      else 0.0
        spec_feat[i, NUM_SPECIALTIES + 3] = 0.8 if i <= 4 else 0.6

    # job_position
    max_sal = 250000.0
    pos_feat = np.zeros((NUM_POSITIONS, NUM_POSITIONS + 2), dtype=np.float32)
    for i in range(NUM_POSITIONS):
        pos_feat[i, i] = 1.0
        pos_feat[i, NUM_POSITIONS]     = SALARY_RANGES[i][0] / max_sal
        pos_feat[i, NUM_POSITIONS + 1] = SALARY_RANGES[i][1] / max_sal

    # product
    prod_feat = np.array([
        [1,0,0, 0.5,0.6], [0,1,0, 1.0,0.8], [0,0,1, 0.3,0.4],
    ], dtype=np.float32)

    print(f"  person:         {N_cand:4d} вузлів  ({p_sc.shape[1]} ознак)")
    print(f"  skill:          {NUM_SKILLS:4d} вузлів")
    print(f"  skill_category: {NUM_CATEGORIES:4d} вузлів")
    print(f"  vacancy:        {N_vac:4d} вузлів  ({v_sc.shape[1]} ознак)")
    print(f"  org:            {N_org:4d} вузлів")
    print(f"  language:       {NUM_LANGUAGES:4d} вузлів")
    print(f"  country:        {NUM_COUNTRIES:4d} вузлів")
    print(f"  specialty:      {NUM_SPECIALTIES:4d} вузлів")
    print(f"  job_position:   {NUM_POSITIONS:4d} вузлів")
    print(f"  product:        {NUM_PRODUCT_TYPES:4d} вузлів")

    # ── Ребра (ті самі що і v3) ─────────────────────────────────────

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

    # 1. person → skill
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

    # 2. vacancy → skill
    vr_s, vr_d = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for csv_skill in CSV_VAC_SKILLS:
            col = f'vacancy_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                vr_s.append(vi); vr_d.append(sql_idx)
    vr_s, vr_d, _ = dedup(vr_s, vr_d)

    # 3. skill → skill_category
    sc_s = list(range(NUM_SKILLS)); sc_d = SKILL_TO_CAT_IDX[:]

    # 4. skill_category → skill_category
    cp_s = [e[0] for e in CAT_PARENT_EDGES]
    cp_d = [e[1] for e in CAT_PARENT_EDGES]

    # 5. vacancy → org
    vo_s, vo_d = [], []
    for i, row in all_df.iterrows():
        vi  = vac_to_idx[row['vacancy_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None: vo_s.append(vi); vo_d.append(oi)
    vo_s, vo_d, _ = dedup(vo_s, vo_d)

    # 6. person → org
    co_s, co_d = [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None: co_s.append(ci); co_d.append(oi)
    co_s, co_d, _ = dedup(co_s, co_d)

    # 7. person → language
    pl_s, pl_d = [], []
    for ci in range(N_cand):
        pl_s.append(ci); pl_d.append(0)
        if eng_per_cand.get(ci, 0) > 0:
            pl_s.append(ci); pl_d.append(1)
    pl_s, pl_d, _ = dedup(pl_s, pl_d)

    # 8. org → country
    ol_s, ol_d = [], []
    for k, oi in org_to_idx.items():
        ot = int(k[0]) - 1 if len(k) > 0 else 0   # vacancy_company_type 1 продуктова, 2 аутсорсинг, 3 сервісна → 0, 1, 2
        for ci in ORG_TYPE_TO_COUNTRY.get(ot, [0]):
            ol_s.append(oi); ol_d.append(ci)
    ol_s, ol_d, _ = dedup(ol_s, ol_d)

    # 9. person → country
    pc_s = list(range(N_cand)); pc_d = [0] * N_cand

    # 10. person → specialty
    psp_s, psp_d = [], []
    for ci, edu_lvl in edu_per_cand.items():
        sp_idx = EDU_LEVEL_TO_SPECIALTY.get(edu_lvl)
        if sp_idx is not None: psp_s.append(ci); psp_d.append(sp_idx)
    for ci, has_tok in tok_per_cand.items():
        if has_tok > 0: psp_s.append(ci); psp_d.append(0)
    psp_s, psp_d, _ = dedup(psp_s, psp_d)

    # 11. org → specialty
    osp_s, osp_d = [], []
    for k, oi in org_to_idx.items():
        ot = int(k[0]) - 1 if len(k) > 0 else 0   # vacancy_company_type 1 продуктова, 2 аутсорсинг, 3 сервісна → 0, 1, 2
        if ot == 0:
            for sp in [0,1,2]: osp_s.append(oi); osp_d.append(sp)
        elif ot == 2:
            for sp in range(NUM_SPECIALTIES): osp_s.append(oi); osp_d.append(sp)
    osp_s, osp_d, _ = dedup(osp_s, osp_d)

    # 12. specialty → skill_category
    spc_s, spc_d = [], []
    for sp_idx, cat_list in SPECIALTY_COVERS.items():
        for cat_idx in cat_list: spc_s.append(sp_idx); spc_d.append(cat_idx)

    # 13. vacancy → job_position
    vjp_s, vjp_d = [], []
    for vi, pos_lvl in vac_level_per_vac.items():
        vjp_s.append(vi); vjp_d.append(pos_lvl)
    vjp_s, vjp_d, _ = dedup(vjp_s, vjp_d)

    # 14. person → job_position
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

    # 15. person → product
    pp_s, pp_d = [], []
    for ci in range(N_cand):
        if proj_per_cand.get(ci, 0) > 0: pp_s.append(ci); pp_d.append(0)
        if tok_per_cand.get(ci, 0) > 0:  pp_s.append(ci); pp_d.append(1)
    pp_s, pp_d, _ = dedup(pp_s, pp_d)

    # 16. org → product
    oprod_s, oprod_d = [], []
    for k, oi in org_to_idx.items():
        ot = int(k[0]) - 1 if len(k) > 0 else 0   # vacancy_company_type 1 продуктова, 2 аутсорсинг, 3 сервісна → 0, 1, 2
        if ot == 1: oprod_s.append(oi); oprod_d.append(0)
        elif ot == 0: oprod_s.append(oi); oprod_d.append(1)
    oprod_s, oprod_d, _ = dedup(oprod_s, oprod_d)

    # ─── HeteroData ──────────────────────────────────────────────────
    data = HeteroData()
    data['person'].x         = torch.tensor(p_feat, dtype=torch.float)
    data['skill'].num_nodes  = NUM_SKILLS
    data['skill_category'].x = torch.tensor(cat_feat, dtype=torch.float)
    data['vacancy'].x        = torch.tensor(v_feat, dtype=torch.float)
    data['org'].x            = torch.tensor(org_feat, dtype=torch.float)
    data['language'].x       = torch.tensor(lang_feat, dtype=torch.float)
    data['country'].x        = torch.tensor(country_feat, dtype=torch.float)
    data['specialty'].x      = torch.tensor(spec_feat, dtype=torch.float)
    data['job_position'].x   = torch.tensor(pos_feat, dtype=torch.float)
    data['product'].x        = torch.tensor(prod_feat, dtype=torch.float)

    def add_bidir(src, dst, rel_fwd, rel_rev, nt_src, nt_dst, edge_attr=None):
        ei = torch.tensor([src, dst], dtype=torch.long)
        data[nt_src, rel_fwd, nt_dst].edge_index = ei
        data[nt_dst, rel_rev, nt_src].edge_index = ei.flip(0)
        if edge_attr is not None:
            ea = torch.tensor(edge_attr, dtype=torch.float).unsqueeze(1)
            data[nt_src, rel_fwd, nt_dst].edge_attr = ea
            data[nt_dst, rel_rev, nt_src].edge_attr = ea

    def add_undir(src, dst, rel, nt_src, nt_dst):
        data[nt_src, rel, nt_dst].edge_index = torch.tensor(
            [src, dst], dtype=torch.long)

    add_bidir(ps_s, ps_d, 'has_skill', 'rev_has_skill',
              'person', 'skill', edge_attr=ps_prof)
    add_bidir(vr_s, vr_d, 'requires_skill', 'rev_req_skill', 'vacancy', 'skill')
    add_bidir(sc_s, sc_d, 'in_category', 'has_skill_type', 'skill', 'skill_category')
    if cp_s: add_undir(cp_s, cp_d, 'parent_of', 'skill_category', 'skill_category')
    if vo_s: add_bidir(vo_s, vo_d, 'posted_by', 'rev_posted', 'vacancy', 'org')
    if co_s: add_bidir(co_s, co_d, 'worked_at', 'rev_worked', 'person', 'org')
    if pl_s: add_bidir(pl_s, pl_d, 'speaks', 'spoken_by', 'person', 'language')
    if ol_s: add_bidir(ol_s, ol_d, 'based_in', 'hosts_org', 'org', 'country')
    if pc_s: add_bidir(pc_s, pc_d, 'from_country', 'has_citizen', 'person', 'country')
    if psp_s: add_bidir(psp_s, psp_d, 'studied', 'enrolled', 'person', 'specialty')
    if osp_s: add_bidir(osp_s, osp_d, 'accredits', 'accredited_by', 'org', 'specialty')
    if spc_s: add_bidir(spc_s, spc_d, 'covers', 'covered_by', 'specialty', 'skill_category')
    if vjp_s: add_bidir(vjp_s, vjp_d, 'has_position', 'position_in', 'vacancy', 'job_position')
    if pjp_s: add_bidir(pjp_s, pjp_d, 'targets_position', 'targeted_by', 'person', 'job_position')
    if pp_s:  add_bidir(pp_s, pp_d, 'contributes_to', 'has_contributor', 'person', 'product')
    if oprod_s: add_bidir(oprod_s, oprod_d, 'produces', 'produced_by', 'org', 'product')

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
    return data, splits, data.metadata()


# ══════════════════════════════════════════════════════════════
# Модель: Schema GNN v9
# ══════════════════════════════════════════════════════════════

class SchemaGNN_V9(nn.Module):
    """
    Heterogeneous Graph Transformer v9 — Compact Hybrid

    Зміни vs v8:
      - hidden: 384 → 128, heads: 6 → 4 (128/4=32)
      - Параметрів: 22.9M → ~4M
      - Classifier: [128|128|raw_p|raw_v] → 256 → 64 → 1
      - Очікуємо gap 0.040 → ~0.005
    """

    def __init__(self, metadata, feat_dims: dict,
                 hidden: int = 384, heads: int = 6,
                 dropout: float = 0.45, num_layers: int = 3,
                 feat_mask_p: float = 0.20,
                 raw_person_dim: int = 32, raw_vacancy_dim: int = 8):
        super().__init__()
        self.hidden         = hidden
        self.dropout        = dropout
        self.n_layers       = num_layers
        self.feat_mask_p    = feat_mask_p
        self.raw_person_dim = raw_person_dim
        self.raw_vacancy_dim = raw_vacancy_dim
        node_types, _       = metadata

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

        # Hybrid classifier: GNN_p + GNN_v + raw_p + raw_v
        clf_in = hidden * 2 + raw_person_dim + raw_vacancy_dim
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 64),     nn.GELU(),          nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def _apply_feat_mask(self, data, device):
        """Masking тільки для GNN входу — raw копія береться з оригіналу."""
        masked = copy.copy(data)
        for nt in ('person', 'vacancy'):
            x = getattr(masked[nt], 'x', None)
            if x is not None:
                mask = torch.bernoulli(
                    torch.full(x.shape, 1.0 - self.feat_mask_p, device=device)
                )
                masked[nt].x = x.to(device) * mask
        return masked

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
        # GNN шлях: з feature masking під час тренування
        aug    = self._apply_feat_mask(data, device) if self.training else data
        x_dict = self.encode(aug, device)
        p_gnn  = x_dict['person'][person_idx.to(device)]
        v_gnn  = x_dict['vacancy'][vacancy_idx.to(device)]

        # Raw шлях: оригінальні ознаки без masking
        p_raw = data['person'].x[person_idx].to(device)
        v_raw = data['vacancy'].x[vacancy_idx].to(device)

        combined = torch.cat([p_gnn, v_gnn, p_raw, v_raw], dim=-1)
        return self.classifier(combined)


# ══════════════════════════════════════════════════════════════
# Label Smoothing Loss
# ══════════════════════════════════════════════════════════════

class BCEWithLogitsLossSmooth(nn.Module):
    """
    BCE з label smoothing ε:
    y_smooth = y * (1 - ε) + 0.5 * ε
    """
    def __init__(self, pos_weight=None, eps: float = 0.05):
        super().__init__()
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        y_smooth = targets * (1.0 - self.eps) + 0.5 * self.eps
        return self.bce(logits, y_smooth)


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
    SEED         = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    MAX_EPOCHS   = 200
    PATIENCE     = 50     # ↑ з 40 (жорсткіша регуляризація = повільніше)
    LR           = 1e-4
    WEIGHT_DECAY = 5e-3
    BATCH_SIZE   = 1024
    HIDDEN       = 128    # ↓ з 384 (менше capacity = менше overfitting)
    HEADS        = 4      # 128 / 4 = 32 (divisible)
    DROPOUT      = 0.50
    NUM_LAYERS   = 3
    EDGE_DROP    = 0.10
    FEAT_MASK_P  = 0.25
    LABEL_SMOOTH = 0.05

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

    print("\nБудую граф v9 (= v3 структура, 10 типів вузлів)...")
    print("─" * 70)
    graph, splits, metadata = build_hetero_graph_v9(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    feat_dims = {
        'person':         graph['person'].x.shape[1],
        'skill':          NUM_SKILLS,
        'skill_category': graph['skill_category'].x.shape[1],
        'vacancy':        graph['vacancy'].x.shape[1],
        'org':            graph['org'].x.shape[1],
        'language':       graph['language'].x.shape[1],
        'country':        graph['country'].x.shape[1],
        'specialty':      graph['specialty'].x.shape[1],
        'job_position':   graph['job_position'].x.shape[1],
        'product':        graph['product'].x.shape[1],
    }

    raw_person_dim  = feat_dims['person']
    raw_vacancy_dim = feat_dims['vacancy']

    model = SchemaGNN_V9(
        metadata, feat_dims,
        hidden=HIDDEN, heads=HEADS, dropout=DROPOUT,
        num_layers=NUM_LAYERS, feat_mask_p=FEAT_MASK_P,
        raw_person_dim=raw_person_dim,
        raw_vacancy_dim=raw_vacancy_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Параметрів: {n_params:,}")

    pos   = float(tr_y.sum())
    neg   = float(len(tr_y)) - pos
    pos_w = torch.tensor([neg / pos]).to(device)
    criterion = BCEWithLogitsLossSmooth(pos_weight=pos_w, eps=LABEL_SMOOTH)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR * 5, total_steps=MAX_EPOCHS,
        pct_start=0.1, anneal_strategy='cos')

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_schema_v9_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss", "val_loss", "train_f1",
                                "val_f1", "train_auc", "val_auc"]}

    print(f"\n{'='*80}")
    print(f"  SCHEMA GNN v9 — Hybrid Classifier (GNN + raw features)")
    print(f"  classifier input: GNN_p({HIDDEN})+GNN_v({HIDDEN})+raw_p({raw_person_dim})+raw_v({raw_vacancy_dim})")
    print(f"  [з v8] hidden={HIDDEN} (↓ з 384), heads={HEADS}, layers={NUM_LAYERS}, dropout={DROPOUT}")
    print(f"  feat_mask_p={FEAT_MASK_P}, label_smooth={LABEL_SMOOTH}, edge_drop={EDGE_DROP}")
    print(f"  Граф: 10 вузлів (v3), ~40 ребер")
    print(f"{'='*80}")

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

        gap = tr["auc_roc"] - vl["auc_roc"]
        print(f"Epoch {epoch:3d}/{MAX_EPOCHS}  "
              f"loss={tr['loss']:.4f}/{vl['loss']:.4f}  "
              f"F1={tr['f1']:.4f}/{vl['f1']:.4f}  "
              f"AUC={tr['auc_roc']:.4f}/{vl['auc_roc']:.4f}"
              f"  gap={gap:.3f}{tag}")

        if patience_cnt >= PATIENCE:
            print(f"Early stopping на epoch {epoch}")
            break

    # Тест
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = run_epoch(model, graph, device, te_pi, te_vi, te_y,
                       criterion, optimizer, BATCH_SIZE, train=False)

    print(f"\n{'='*65}")
    print("  РЕЗУЛЬТАТИ НА ТЕСТІ  (Schema GNN v9)")
    print(f"{'='*65}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s}: {test_m[k]:.4f}")

    prev = {
        "Isolated":     {"accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193},
        "Transductive": {"accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202},
        "Schema v1":    {"accuracy": 0.8560, "f1": 0.8588, "auc_roc": 0.9383},
        "Schema v2":    {"accuracy": 0.8313, "f1": 0.8428, "auc_roc": 0.9164},
        "Schema v3":    {"accuracy": 0.8312, "f1": 0.8386, "auc_roc": 0.8981},
        "Schema v4":    {"accuracy": 0.8160, "f1": 0.8191, "auc_roc": 0.8951},
        "Schema v5":    {"accuracy": 0.8213, "f1": 0.8255, "auc_roc": 0.8999},
        "Schema v6":    {"accuracy": 0.8380, "f1": 0.8417, "auc_roc": 0.9126},
        "Schema v7":    {"accuracy": 0.8347, "f1": 0.8422, "auc_roc": 0.9156},
        "Schema v8":    {"accuracy": 0.8487, "f1": 0.8553, "auc_roc": 0.9217},
    }

    print(f"\n{'='*130}")
    print(f"  {'Метрика':12s} {'Isolated':>10} {'Transduct':>10} "
          f"{'v1':>9} {'v2':>9} {'v3':>9} {'v4':>9} {'v5':>9} {'v6':>9} {'v7':>9} {'v8':>9} {'v9':>9}")
    print(f"  {'-'*132}")
    for k in ["accuracy", "f1", "auc_roc"]:
        row = f"  {k:12s}"
        for name in prev:
            row += f" {prev[name][k]:>10.4f}"
        delta = test_m[k] - prev["Schema v8"][k]
        row += f" {test_m[k]:>9.4f}  ({'+' if delta>=0 else ''}{delta:.4f} vs v8)"
        print(row)

    # Збереження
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
            "gap": round(history['train_auc'][i] - history['val_auc'][i], 6),
        })

    epoch_json = {
        "model":        "SchemaGNN_v9",
        "run_date":     __import__('datetime').date.today().isoformat(),
        "total_epochs": len(epochs_list),
        "best_epoch":   best_ep_idx + 1,
        "best_val_auc": round(history['val_auc'][best_ep_idx], 6),
        "overfitting_gap_at_best": round(
            history['train_auc'][best_ep_idx] - history['val_auc'][best_ep_idx], 6),
        "hyperparams": {
            "hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
            "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
            "edge_drop": EDGE_DROP, "batch_size": BATCH_SIZE,
            "lr": LR, "optimizer": "AdamW", "scheduler": "OneCycleLR",
            "patience": PATIENCE,
            "feat_mask_p": FEAT_MASK_P,
            "label_smoothing": LABEL_SMOOTH,
        },
        "graph": {"node_types": 10, "tables_covered": "52/52"},
        "vs_v8": {k: round(test_m[k] - prev["Schema v8"][k], 6)
                  for k in ["accuracy", "f1", "auc_roc"]},
        "vs_v3": {k: round(test_m[k] - prev["Schema v3"][k], 6)
                  for k in ["accuracy", "f1", "auc_roc"]},
        "test_results": {k: round(v, 6) for k, v in test_m.items()
                         if isinstance(v, float)},
        "epochs": epochs_list,
    }

    with open(out_dir / "schema_gnn_v9_epochs.json", "w", encoding="utf-8") as f:
        json.dump(epoch_json, f, indent=2, ensure_ascii=False)

    test_m_out = {**test_m, "model": "SchemaGNN_v9", "n_params": n_params,
                  "hyperparams": epoch_json["hyperparams"]}
    with open(out_dir / "schema_gnn_v9_test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_m_out, f, indent=2, ensure_ascii=False)

    # TRAINING_LOG.md
    log_path = PROJECT_ROOT / "TRAINING_LOG.md"
    if log_path.exists():
        log_text    = log_path.read_text(encoding="utf-8")
        run_date    = epoch_json["run_date"]
        best_valauc = epoch_json["best_val_auc"]
        best_ep     = epoch_json["best_epoch"]
        total_ep    = epoch_json["total_epochs"]
        gap_best    = epoch_json["overfitting_gap_at_best"]
        delta_auc   = epoch_json["vs_v8"]["auc_roc"]
        entry = (
            f"\n### [v9-run-{run_date}] Schema GNN v9 — Compact Hybrid (hidden=128)"
            f" (epoch={total_ep}, best@{best_ep})\n"
            f"hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1\n"
            f"| Метрика | Val (best, ep.{best_ep}) | Test | Δ vs v8 |\n"
            f"|---------|--------------------------|------|---------|\n"
            f"| AUC-ROC | {best_valauc:.4f} | {test_m['auc_roc']:.4f}"
            f" | {'+' if delta_auc>=0 else ''}{delta_auc:.4f} |\n"
            f"| F1      | {history['val_f1'][best_ep_idx]:.4f}"
            f" | {test_m['f1']:.4f}"
            f" | {'+' if epoch_json['vs_v8']['f1']>=0 else '-'}{abs(epoch_json['vs_v8']['f1']):.4f} |\n"
            f"| Accuracy| — | {test_m['accuracy']:.4f}"
            f" | {'+' if epoch_json['vs_v8']['accuracy']>=0 else '-'}{abs(epoch_json['vs_v8']['accuracy']):.4f} |\n"
            f"| OvFit gap | — | {gap_best:.4f} | — |\n"
            f"| Params  | — | {n_params:,} | — |\n"
        )
        marker = "### Baseline GAT v0"
        log_text = log_text.replace(marker, entry + "\n---\n\n" + marker, 1)
        log_path.write_text(log_text, encoding="utf-8")
        print(f"  TRAINING_LOG.md оновлено")

    print(f"  Epoch JSON  → results/schema_gnn_v9_epochs.json  ({len(epochs_list)} епох)")
    print(f"  Checkpoint  → {ckpt_path}")
    return test_m


if __name__ == "__main__":
    main()
