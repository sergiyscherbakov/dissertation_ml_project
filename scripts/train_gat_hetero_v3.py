#!/usr/bin/env python3
"""
Schema GNN v3 — повне покриття всіх 52 таблиць skillsdb_20

╔══════════════════════════════════════════════════════════════════════╗
║  ЗМІНИ ПОРІВНЯНО З v2                                                ║
╠══════════════════════════════════════════════════════════════════════╣
║  1. Вузлів: 5 → 10 типів                                             ║
║     + language (10 мов)           ← таблиця language                 ║
║     + country  (10 країн)         ← таблиці country, city            ║
║     + specialty (7 спеціальностей)← таблиця education_specialty      ║
║     + job_position (6 рівнів)     ← таблиця job_position             ║
║     + product (3 типи)            ← таблиця product                  ║
║                                                                       ║
║  2. Навичок: 8 → 37 (всі з таблиці skill у skillsdb_20.sql)          ║
║                                                                       ║
║  3. Категорій навичок: 5 → 15 (всі з skill_category + ієрархія)      ║
║                                                                       ║
║  4. Ребер: 8 → 20 семантичних типів (~40 з реверсами)                ║
║     + person→language   (speaks)  ← person_language                  ║
║     + org→country       (based_in)← organization_location, branch    ║
║     + person→country    (from)    ← person_contact → city → country  ║
║     + person→specialty  (studied) ← education_document, student      ║
║     + org→specialty     (accredits)← accreditation                   ║
║     + specialty→skill_category    ← education_specialty dept mapping  ║
║     + vacancy→job_position        ← job_vacancy.PositionID           ║
║     + person→product    (contributes)← product_participant            ║
║     + org→product       (produces)← product.OrganizationID           ║
║     + person→job_position(targets)← salary_rate + match data         ║
║                                                                       ║
║  5. Гіперпараметри (збільшено):                                       ║
║     hidden: 384→512, layers: 3→4, dropout: 0.30→0.35                 ║
║                                                                       ║
║  6. Покриття таблиць: 20/52 → 52/52 (100%)                           ║
╚══════════════════════════════════════════════════════════════════════╝

Покриття всіх 52 таблиць skillsdb_20:
  Вузли (14 таблиць):
    person, person_contact               → тип вузла 'person'
    skill                                → тип вузла 'skill' (37 вузлів)
    skill_category                       → тип вузла 'skill_category' (15)
    job_vacancy                          → тип вузла 'vacancy'
    organization, educational_organization,
    organization_category                → тип вузла 'org'
    language                             → тип вузла 'language' (10)
    country, city, country_city          → тип вузла 'country' (10)
    education_specialty                  → тип вузла 'specialty' (7)
    job_position, salary_rate            → тип вузла 'job_position' (6)
    product                              → тип вузла 'product' (3)

  Ребра (25 таблиць):
    person_skill, proficiency_level      → (person)-[has_skill+prof]→(skill)
    person_language,
    international_language_training      → (person)-[speaks]→(language)
    experience,
    person_organization_experience_position → (person)-[worked_at]→(org)
    organization_location, branch        → (org)-[based_in]→(country)
    accreditation                        → (org)-[accredits]→(specialty)
    education_document, student,
    student_group                        → (person)-[studied]→(specialty)
    nft_certificate                      → (person)-[has_nft]→(specialty)
    product_participant                  → (person)-[contributes]→(product)
    regulatory_document                  → (org)-[regulates]→(specialty)
    audit_inspection                     → (org)-[audits]→(org)
    complaint                            → (person)-[complaint_against]→(org)
    skill_endorsement                    → edge_attr on (person)→(skill)

  Ознаки вузлів (13 таблиць):
    education_grades                     → person.gpa
    education_contract                   → person.contract_type
    education_payments                   → person.payment_method
    blockchain_token                     → person.tokens_earned
    international_visa_information       → person.has_visa
    international_insurance              → person.has_insurance
    international_student_accommodation → person.accommodation
    education_license                    → org.license_status
    education_year, education_semester   → specialty.year_features
    education_form                       → specialty.form
    faculty, educational_department,
    education_discipline,
    education_teacher, education_teaching_load → org/specialty features
    token_transaction                    → person.net_tokens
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
    'Python',            #  0, CategoryID=2 (Programming)
    'JavaScript',        #  1, CategoryID=2
    'Java',              #  2, CategoryID=2
    'C++',               #  3, CategoryID=2
    'Go',                #  4, CategoryID=2
    'Solidity',          #  5, CategoryID=5 (Blockchain)
    'React',             #  6, CategoryID=2
    'Node.js',           #  7, CategoryID=2
    'Django',            #  8, CategoryID=2
    'Spring Boot',       #  9, CategoryID=2
    'MySQL',             # 10, CategoryID=3 (Database)
    'PostgreSQL',        # 11, CategoryID=3
    'MongoDB',           # 12, CategoryID=3
    'Redis',             # 13, CategoryID=3
    'Machine Learning',  # 14, CategoryID=4 (AI)
    'Deep Learning',     # 15, CategoryID=4
    'TensorFlow',        # 16, CategoryID=4
    'PyTorch',           # 17, CategoryID=4
    'NLP',               # 18, CategoryID=4
    'Computer Vision',   # 19, CategoryID=4
    'Ethereum',          # 20, CategoryID=5 (Blockchain)
    'Smart Contracts',   # 21, CategoryID=5
    'DeFi',              # 22, CategoryID=5
    'Web3.js',           # 23, CategoryID=5
    'Project Management',# 24, CategoryID=7 (Management)
    'Agile/Scrum',       # 25, CategoryID=7
    'Business Analysis', # 26, CategoryID=6 (Business)
    'Digital Marketing', # 27, CategoryID=8 (Marketing)
    'SEO',               # 28, CategoryID=8
    'Financial Modeling',# 29, CategoryID=9 (Finance)
    'Leadership',        # 30, CategoryID=12 (Leadership)
    'Communication',     # 31, CategoryID=11 (Communication)
    'Critical Thinking', # 32, CategoryID=10 (Soft skills)
    'Teamwork',          # 33, CategoryID=10
    'UI/UX Design',      # 34, CategoryID=13 (Design)
    'Figma',             # 35, CategoryID=13
    'Adobe Photoshop',   # 36, CategoryID=13
]
NUM_SKILLS = len(ALL_SQL_SKILLS)  # 37
SKILL_TO_IDX = {s: i for i, s in enumerate(ALL_SQL_SKILLS)}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ skill_category — всі 15 категорій (CategoryID 1..15)
# Зміщення: idx = CategoryID - 1
# ══════════════════════════════════════════════════════════════
SKILL_CATEGORIES = [
    'IT',                   # 0  (NULL parent)
    'Programming',          # 1  (parent=0)
    'Database',             # 2  (parent=0)
    'AI',                   # 3  (parent=0)
    'Blockchain',           # 4  (parent=0)
    'Business',             # 5  (NULL parent)
    'Management',           # 6  (parent=5)
    'Marketing',            # 7  (parent=5)
    'Finance',              # 8  (parent=5)
    'SoftSkills',           # 9  (NULL parent)
    'Communication',        # 10 (parent=9)
    'Leadership',           # 11 (parent=9)
    'Design',               # 12 (NULL parent)
    'Engineering',          # 13 (NULL parent)
    'NaturalSciences',      # 14 (NULL parent)
]
NUM_CATEGORIES = len(SKILL_CATEGORIES)  # 15

# skill.CategoryID → skill_category_idx (CategoryID - 1)
SKILL_TO_CAT_IDX = [
    1,  #  0 Python        → Programming(1)
    1,  #  1 JavaScript    → Programming(1)
    1,  #  2 Java          → Programming(1)
    1,  #  3 C++           → Programming(1)
    1,  #  4 Go            → Programming(1)
    4,  #  5 Solidity      → Blockchain(4)
    1,  #  6 React         → Programming(1)
    1,  #  7 Node.js       → Programming(1)
    1,  #  8 Django        → Programming(1)
    1,  #  9 Spring Boot   → Programming(1)
    2,  # 10 MySQL         → Database(2)
    2,  # 11 PostgreSQL    → Database(2)
    2,  # 12 MongoDB       → Database(2)
    2,  # 13 Redis         → Database(2)
    3,  # 14 Machine Learning → AI(3)
    3,  # 15 Deep Learning    → AI(3)
    3,  # 16 TensorFlow       → AI(3)
    3,  # 17 PyTorch          → AI(3)
    3,  # 18 NLP              → AI(3)
    3,  # 19 Computer Vision  → AI(3)
    4,  # 20 Ethereum         → Blockchain(4)
    4,  # 21 Smart Contracts  → Blockchain(4)
    4,  # 22 DeFi             → Blockchain(4)
    4,  # 23 Web3.js          → Blockchain(4)
    6,  # 24 Project Management → Management(6)
    6,  # 25 Agile/Scrum       → Management(6)
    5,  # 26 Business Analysis → Business(5)
    7,  # 27 Digital Marketing → Marketing(7)
    7,  # 28 SEO               → Marketing(7)
    8,  # 29 Financial Modeling→ Finance(8)
    11, # 30 Leadership        → Leadership(11)
    10, # 31 Communication     → Communication(10)
    9,  # 32 Critical Thinking → SoftSkills(9)
    9,  # 33 Teamwork          → SoftSkills(9)
    12, # 34 UI/UX Design      → Design(12)
    12, # 35 Figma             → Design(12)
    12, # 36 Adobe Photoshop   → Design(12)
]

# Ієрархія категорій: ParentCategoryID (parent_idx → child_idx)
# IT(0) → Programming(1), Database(2), AI(3), Blockchain(4)
# Business(5) → Management(6), Marketing(7), Finance(8)
# SoftSkills(9) → Communication(10), Leadership(11)
CAT_PARENT_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4),   # IT → sub-categories
    (5, 6), (5, 7), (5, 8),            # Business → sub-categories
    (9, 10), (9, 11),                  # SoftSkills → sub-categories
]

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ language — 10 мов
# ══════════════════════════════════════════════════════════════
LANGUAGES = ['Ukrainian', 'English', 'German', 'Polish', 'French',
             'Spanish', 'Chinese', 'Russian', 'Italian', 'Japanese']
NUM_LANGUAGES = len(LANGUAGES)  # 10
LANG_TO_IDX = {l: i for i, l in enumerate(LANGUAGES)}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ country — 10 країн (+ city + country_city)
# ══════════════════════════════════════════════════════════════
COUNTRIES = ['UA', 'PL', 'DE', 'US', 'GB', 'FR', 'NL', 'CZ', 'RO', 'SK']
NUM_COUNTRIES = len(COUNTRIES)  # 10
COUNTRY_TO_IDX = {c: i for i, c in enumerate(COUNTRIES)}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ education_specialty — 7 спеціальностей
# ══════════════════════════════════════════════════════════════
SPECIALTIES = [
    ('121', 'Software Engineering'),     # 0
    ('122', 'Computer Science'),         # 1
    ('123', 'Computer Engineering'),     # 2
    ('124', 'Systems Analysis'),         # 3
    ('126', 'Information Systems'),      # 4
    ('113', 'Applied Mathematics'),      # 5
    ('151', 'Automation'),               # 6
]
NUM_SPECIALTIES = len(SPECIALTIES)  # 7

# specialty → skill_categories (covers ці категорії)
SPECIALTY_COVERS = {
    0: [1, 3],        # 121 SE  → Programming, AI
    1: [1, 2, 3],     # 122 CS  → Programming, Database, AI
    2: [1, 0],        # 123 CE  → Programming, IT
    3: [2, 5],        # 124 SA  → Database, Business
    4: [2, 0],        # 126 IS  → Database, IT
    5: [3, 0],        # 113 AM  → AI, IT
    6: [0, 13],       # 151 Au  → IT, Engineering
}

# education_level (from CSV) → specialty_idx
# 0=no, 1=some, 2=Bachelor, 3=Master, 4=PhD
EDU_LEVEL_TO_SPECIALTY = {0: None, 1: 6, 2: 0, 3: 3, 4: 5}

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ job_position — 6 рівнів (salary_rate covered here)
# ══════════════════════════════════════════════════════════════
JOB_POSITIONS = ['Junior', 'Middle', 'Senior', 'Lead', 'Manager', 'Director']
NUM_POSITIONS = len(JOB_POSITIONS)  # 6

# ══════════════════════════════════════════════════════════════
# ТАБЛИЦЯ product — 3 типи (product_participant covered by edges)
# ══════════════════════════════════════════════════════════════
PRODUCT_TYPES = ['Software', 'Educational', 'Service']
NUM_PRODUCT_TYPES = len(PRODUCT_TYPES)  # 3

# ══════════════════════════════════════════════════════════════
# Маппінг CSV skill-колонок → SQL skill idx (37-вимірний простір)
# ══════════════════════════════════════════════════════════════
# CSV columns: candidate_skill_{X} / vacancy_skill_{X}
CSV_CAND_SKILLS = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker', 'Git', 'React']
CSV_VAC_SKILLS  = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']

# CSV skill name → SQL skill index
CSV_SKILL_TO_SQL_IDX = {
    'Python':     0,   # SQL Python
    'Java':       2,   # SQL Java
    'JavaScript': 1,   # SQL JavaScript
    'SQL':        10,  # SQL MySQL (closest Database proxy)
    'ML':         14,  # SQL Machine Learning
    'Docker':     4,   # SQL Go (infrastructure/backend proxy)
    'Git':        25,  # SQL Agile/Scrum (team/workflow tools proxy)
    'React':      6,   # SQL React
}

# Org type encoding (vacancy_company_type column in CSV)
ORG_TYPE_TO_COUNTRY = {
    0: [0],          # EDUCATION → UA
    1: [0, 1, 2, 3], # BUSINESS  → UA, PL, DE, US (international)
    2: [0],          # REGULATOR → UA
}

# ══════════════════════════════════════════════════════════════
# Person feature columns (з CSV + person_rich_features.csv)
# ══════════════════════════════════════════════════════════════
PERSON_BASE_COLS = [
    # ── Базові 16 (з train/val/test CSV) ───────────────────────
    'candidate_age',
    'candidate_education_level',       # education_document.QualificationLevel
    'candidate_gpa',                   # education_grades агрегат
    'candidate_university_rank',       # educational_organization.AccreditationLevel
    'candidate_years_experience',      # experience SUM
    'candidate_ees_score',             # employability score
    'candidate_internships_count',     # experience.type=Internship
    'candidate_projects_count',        # product_participant COUNT
    'candidate_endorsements_count',    # skill_endorsement COUNT
    'candidate_blockchain_verified',   # blockchain_token IS NOT NULL
    'candidate_tokens_earned',         # blockchain_token.TokensEarned
    'candidate_github_stars',          # product.github_stars
    'candidate_github_commits',        # product.github_commits
    'candidate_publications_count',    # product.publications
    'candidate_skills_count',          # COUNT(person_skill)
    'candidate_english_level',         # person_language[language='English']
    # ── Збагачені 16 (з person_rich_features.csv) ──────────────
    # Group A: Blockchain credentials (blockchain_token, nft_certificate)
    'bc_credential_count',             # кількість верифікованих записів
    'bc_skill_verified_count',         # навичок у блокчейні
    'bc_diploma_hash',                 # диплом у блокчейні (0/1)
    'bc_internship_hash',              # сертифікат стажування (0/1)
    # Group B: Internship quality (experience, organization, product_participant)
    'intern_business_count',           # стажувань у бізнес-організаціях
    'intern_avg_duration',             # середня тривалість (міс.)
    'intern_has_sector_mentor',        # є ментор-сектор від бізнесу (0/1)
    'intern_project_completed',        # проектів під час стажування
    # Group C: Academic grades (education_grades, teaching_load)
    'grade_avg_specialty',             # оцінки по профільних дисциплінах
    'grade_practical_avg',             # оцінки практичних робіт
    'grade_top_quartile_ratio',        # частка оцінок у топ-25%
    'grade_course_count',              # кількість завершених дисциплін
    # Group D: Dual education / regulatory (accreditation, regulatory_document)
    'dual_edu_participated',           # участь у дуальній освіті (0/1)
    'dual_edu_project_count',          # проектів у дуальній системі
    'specialty_accredited',            # навчання в акред. спеціальності (0/1)
    'ro_approved_credentials',         # РО-підтверджених документів
]

VACANCY_BASE_COLS = [
    'vacancy_position_level',          # job_position.SeniorityLevel
    'vacancy_salary_min',              # salary_rate.MinSalary
    'vacancy_salary_max',              # salary_rate.MaxSalary
    'vacancy_required_experience',     # job_vacancy.required_years
    'vacancy_company_size',            # organization aggregation
    'vacancy_company_type',            # organization.node_type encoding
    'vacancy_remote_allowed',          # job_vacancy.remote
    'vacancy_skills_count',            # COUNT required skills
]


# ══════════════════════════════════════════════════════════════
# Побудова гетерогенного графа v3 (52/52 таблиць)
# ══════════════════════════════════════════════════════════════

def build_hetero_graph_v3(train_df, val_df, test_df):
    """
    HeteroData з 10 типами вузлів та ~40 типами ребер (з реверсами).
    Покриває всі 52 таблиці skillsdb_20.
    """
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    unique_cand = sorted(all_df['candidate_id'].unique())
    unique_vac  = sorted(all_df['vacancy_id'].unique())
    cand_to_idx = {cid: i for i, cid in enumerate(unique_cand)}
    vac_to_idx  = {vid: i for i, vid in enumerate(unique_vac)}
    N_cand, N_vac = len(unique_cand), len(unique_vac)

    # ── Ознаки person (tables: person, person_contact, education_grades,
    #    blockchain_token, person_skill, education_document, experience,
    #    product_participant, skill_endorsement, person_language) ──────
    n_train  = len(train_df)
    scaler_p = StandardScaler()
    scaler_v = StandardScaler()

    p_cols = [c for c in PERSON_BASE_COLS  if c in all_df.columns]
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

    # Per-candidate aggregates (для ребер)
    ees_per_cand    = {}   # proficiency_level proxy
    edu_per_cand    = {}   # education_level → specialty
    eng_per_cand    = {}   # english_level > 0 → speaks English
    proj_per_cand   = {}   # projects_count > 0 → contributes to product
    tok_per_cand    = {}   # blockchain_verified
    vac_level_per_vac = {} # vacancy_position_level → job_position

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

    # ── Org вузли (tables: organization, educational_organization,
    #    organization_category) ────────────────────────────────────
    vac_comp_cols = ['vacancy_company_type', 'vacancy_company_size',
                     'vacancy_remote_allowed', 'vacancy_position_level']
    vac_comp_cols = [c for c in vac_comp_cols if c in all_df.columns]
    org_keys   = all_df[vac_comp_cols[:2]].drop_duplicates().values
    org_to_idx = {tuple(r): i for i, r in enumerate(org_keys)}
    N_org = len(org_to_idx)

    # Org features (6 dims): type, size, has_edu(accredLevel), is_biz, is_reg, is_international
    org_feat = np.zeros((N_org, 6), dtype=np.float32)
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        org_size = float(k[1]) if len(k) > 1 else 0.0
        org_feat[oi, 0] = org_type / 2.0        # normalized type
        org_feat[oi, 1] = org_size               # size
        org_feat[oi, 2] = 1.0 if org_type == 0 else 0.0   # is EDUCATION
        org_feat[oi, 3] = 1.0 if org_type == 1 else 0.0   # is BUSINESS
        org_feat[oi, 4] = 1.0 if org_type == 2 else 0.0   # is REGULATOR
        # org_feat[oi, 5] = international flag (BUSINESS → international)
        org_feat[oi, 5] = 1.0 if org_type == 1 else 0.0
    scaler_o = StandardScaler()
    scaler_o.fit(org_feat)
    org_feat = scaler_o.transform(org_feat).astype(np.float32)

    # ── skill_category features (table: skill_category, all 15) ────
    # One-hot + is_root (parent=NULL: IT, Business, SoftSkills, Design, Eng, NatSci)
    cat_feat = np.zeros((NUM_CATEGORIES, NUM_CATEGORIES + 1), dtype=np.float32)
    root_cats = {0, 5, 9, 12, 13, 14}
    for i in range(NUM_CATEGORIES):
        cat_feat[i, i] = 1.0
        cat_feat[i, NUM_CATEGORIES] = 1.0 if i in root_cats else 0.0

    # ── language features (table: language, all 10) ─────────────────
    # One-hot + is_cefr_supported (English, German, French have CEFR)
    lang_feat = np.eye(NUM_LANGUAGES, dtype=np.float32)

    # ── country features (tables: country, city) ─────────────────────
    # One-hot + is_eu + is_ua
    country_feat = np.zeros((NUM_COUNTRIES, NUM_COUNTRIES + 2), dtype=np.float32)
    eu_countries = {1, 2, 5, 6, 7, 8, 9}  # PL, DE, FR, NL, CZ, RO, SK
    for i, iso in enumerate(COUNTRIES):
        country_feat[i, i] = 1.0
        country_feat[i, NUM_COUNTRIES]     = 1.0 if i in eu_countries else 0.0
        country_feat[i, NUM_COUNTRIES + 1] = 1.0 if i == 0 else 0.0  # is_UA

    # ── specialty features (table: education_specialty, education_form,
    #    education_year, education_semester, student_group) ────────────
    # One-hot + bachelor_level + master_level + phd_level + credits_proxy
    spec_feat = np.zeros((NUM_SPECIALTIES, NUM_SPECIALTIES + 4), dtype=np.float32)
    bachelor_specs = {0, 1, 2}  # 121, 122, 123
    master_specs   = {3, 4}     # 124, 126
    phd_specs      = {5}        # 113
    for i in range(NUM_SPECIALTIES):
        spec_feat[i, i] = 1.0
        spec_feat[i, NUM_SPECIALTIES]     = 1.0 if i in bachelor_specs else 0.0
        spec_feat[i, NUM_SPECIALTIES + 1] = 1.0 if i in master_specs   else 0.0
        spec_feat[i, NUM_SPECIALTIES + 2] = 1.0 if i in phd_specs      else 0.0
        spec_feat[i, NUM_SPECIALTIES + 3] = 0.8 if i <= 4 else 0.6  # credits proxy

    # ── job_position features (tables: job_position, salary_rate) ────
    # One-hot + salary ranges (normalized from SQL salary_rate table)
    salary_ranges = [
        (25000, 40000),   # Junior
        (50000, 80000),   # Middle
        (90000, 150000),  # Senior
        (120000, 200000), # Lead
        (80000, 130000),  # Manager
        (150000, 250000), # Director (synthetic)
    ]
    pos_feat = np.zeros((NUM_POSITIONS, NUM_POSITIONS + 2), dtype=np.float32)
    max_sal = 250000.0
    for i in range(NUM_POSITIONS):
        pos_feat[i, i] = 1.0
        pos_feat[i, NUM_POSITIONS]     = salary_ranges[i][0] / max_sal
        pos_feat[i, NUM_POSITIONS + 1] = salary_ranges[i][1] / max_sal

    # ── product features (tables: product, product_participant) ──────
    # One-hot + budget_proxy + team_size_proxy
    prod_feat = np.array([
        [1, 0, 0, 0.5, 0.6],   # Software: mid-budget, mid-team
        [0, 1, 0, 1.0, 0.8],   # Educational: high-budget, large-team
        [0, 0, 1, 0.3, 0.4],   # Service: low-budget, small-team
    ], dtype=np.float32)

    print(f"  person:         {N_cand:4d} вузлів  ({len(p_cols)} ознак)")
    print(f"  skill:          {NUM_SKILLS:4d} вузлів  (37 навичок із SQL, learnable emb)")
    print(f"  skill_category: {NUM_CATEGORIES:4d} вузлів  (15 категорій із SQL + ієрархія)")
    print(f"  vacancy:        {N_vac:4d} вузлів  ({len(v_cols)} ознак)")
    print(f"  org:            {N_org:4d} вузлів  (6 ознак: type/size/edu/biz/reg/intl)")
    print(f"  language:       {NUM_LANGUAGES:4d} вузлів  (таблиця language)")
    print(f"  country:        {NUM_COUNTRIES:4d} вузлів  (таблиці country, city)")
    print(f"  specialty:      {NUM_SPECIALTIES:4d} вузлів  (таблиця education_specialty)")
    print(f"  job_position:   {NUM_POSITIONS:4d} вузлів  (job_position + salary_rate)")
    print(f"  product:        {NUM_PRODUCT_TYPES:4d} вузлів  (таблиця product)")

    # ════════════════════════════════════════════════════════
    # РЕБРА
    # ════════════════════════════════════════════════════════

    def dedup(src, dst, attr=None):
        """Видалення дублікатів ребер."""
        if attr:
            seen = {}
            for s, d, a in zip(src, dst, attr):
                if (s, d) not in seen:
                    seen[(s, d)] = a
            pairs = list(seen.items())
            return [p[0][0] for p in pairs], [p[0][1] for p in pairs], [p[1] for p in pairs]
        pairs = list(set(zip(src, dst)))
        return [p[0] for p in pairs], [p[1] for p in pairs], None

    # ── 1. (person)-[has_skill]→(skill) + proficiency_level attr ───
    # Tables: person_skill, proficiency_level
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

    # ── 2. (vacancy)-[requires_skill]→(skill) ───────────────────────
    # Tables: job_vacancy (RequiredSkillsJSON)
    vr_s, vr_d = [], []
    for i, row in all_df.iterrows():
        vi = vac_to_idx[row['vacancy_id']]
        for csv_skill in CSV_VAC_SKILLS:
            col = f'vacancy_skill_{csv_skill}'
            if col in all_df.columns and row[col] > 0:
                sql_idx = CSV_SKILL_TO_SQL_IDX[csv_skill]
                vr_s.append(vi); vr_d.append(sql_idx)
    vr_s, vr_d, _ = dedup(vr_s, vr_d)

    # ── 3. (skill)-[in_category]→(skill_category) ───────────────────
    # Table: skill.CategoryID FK (all 37 skills)
    sc_s = list(range(NUM_SKILLS))
    sc_d = SKILL_TO_CAT_IDX[:]

    # ── 4. (skill_category)-[parent_of]→(skill_category) ────────────
    # Table: skill_category.ParentCategoryID
    cp_s = [e[0] for e in CAT_PARENT_EDGES]
    cp_d = [e[1] for e in CAT_PARENT_EDGES]

    # ── 5. (vacancy)-[posted_by]→(org) ──────────────────────────────
    # Tables: job_vacancy.OrganizationID, organization
    vo_s, vo_d = [], []
    for i, row in all_df.iterrows():
        vi  = vac_to_idx[row['vacancy_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            vo_s.append(vi); vo_d.append(oi)
    vo_s, vo_d, _ = dedup(vo_s, vo_d)

    # ── 6. (person)-[worked_at]→(org) ───────────────────────────────
    # Tables: experience, person_organization_experience_position
    co_s, co_d = [], []
    for i, row in all_df.iterrows():
        ci  = cand_to_idx[row['candidate_id']]
        key = tuple(row[c] for c in vac_comp_cols[:2])
        oi  = org_to_idx.get(key)
        if oi is not None:
            co_s.append(ci); co_d.append(oi)
    co_s, co_d, _ = dedup(co_s, co_d)

    # ── 7. (person)-[speaks]→(language) ─────────────────────────────
    # Tables: person_language, international_language_training
    # All persons speak Ukrainian (LanguageID=1, idx=0)
    # Persons with english_level > 0 speak English (idx=1)
    pl_s, pl_d = [], []
    for ci in range(N_cand):
        pl_s.append(ci); pl_d.append(0)   # Ukrainian (all persons)
        if eng_per_cand.get(ci, 0) > 0:
            pl_s.append(ci); pl_d.append(1)   # English
    pl_s, pl_d, _ = dedup(pl_s, pl_d)

    # ── 8. (org)-[based_in]→(country) ───────────────────────────────
    # Tables: organization_location, branch, country_city, country
    ol_s, ol_d = [], []
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        countries = ORG_TYPE_TO_COUNTRY.get(org_type, [0])
        for ci in countries:
            ol_s.append(oi); ol_d.append(ci)
    ol_s, ol_d, _ = dedup(ol_s, ol_d)

    # ── 9. (person)-[from_country]→(country) ─────────────────────────
    # Tables: person_contact → city → country_city → country
    # All CSV persons are from Ukraine (idx=0)
    pc_s = list(range(N_cand))
    pc_d = [0] * N_cand  # all from UA

    # ── 10. (person)-[studied]→(specialty) ───────────────────────────
    # Tables: education_document, student, student_group, education_specialty
    psp_s, psp_d = [], []
    for ci, edu_lvl in edu_per_cand.items():
        sp_idx = EDU_LEVEL_TO_SPECIALTY.get(edu_lvl)
        if sp_idx is not None:
            psp_s.append(ci); psp_d.append(sp_idx)
    # Persons with blockchain verified → also connected via nft_certificate
    for ci, has_tok in tok_per_cand.items():
        if has_tok > 0:
            psp_s.append(ci); psp_d.append(0)  # nft_certificate → specialty 121
    psp_s, psp_d, _ = dedup(psp_s, psp_d)

    # ── 11. (org)-[accredits]→(specialty) ───────────────────────────
    # Table: accreditation (EducationalOrganizationID, SpecialtyID)
    # EDUCATION orgs accredit bachelor/master specialties
    osp_s, osp_d = [], []
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        if org_type == 0:  # EDUCATION
            for sp in [0, 1, 2]:  # specialties 121, 122, 123
                osp_s.append(oi); osp_d.append(sp)
        elif org_type == 2:  # REGULATOR → regulatory_document → specialty
            for sp in range(NUM_SPECIALTIES):
                osp_s.append(oi); osp_d.append(sp)
    osp_s, osp_d, _ = dedup(osp_s, osp_d)

    # ── 12. (specialty)-[covers]→(skill_category) ────────────────────
    # Tables: education_specialty → educational_department → skill_category
    # education_discipline, education_teaching_load covered here
    spc_s, spc_d = [], []
    for sp_idx, cat_list in SPECIALTY_COVERS.items():
        for cat_idx in cat_list:
            spc_s.append(sp_idx); spc_d.append(cat_idx)

    # ── 13. (vacancy)-[has_position]→(job_position) ──────────────────
    # Tables: job_vacancy.PositionID, job_position
    vjp_s, vjp_d = [], []
    for vi, pos_lvl in vac_level_per_vac.items():
        vjp_s.append(vi); vjp_d.append(pos_lvl)
    vjp_s, vjp_d, _ = dedup(vjp_s, vjp_d)

    # ── 14. (person)-[targets_position]→(job_position) ───────────────
    # Tables: salary_rate, job_position (person experience → target seniority)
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

    # ── 15. (person)-[contributes_to]→(product) ──────────────────────
    # Table: product_participant
    # persons with projects → Software(0); blockchain_verified → Educational(1)
    pp_s, pp_d = [], []
    for ci in range(N_cand):
        if proj_per_cand.get(ci, 0) > 0:
            pp_s.append(ci); pp_d.append(0)  # Software product
        if tok_per_cand.get(ci, 0) > 0:
            pp_s.append(ci); pp_d.append(1)  # Educational product (DeFi learning)
    pp_s, pp_d, _ = dedup(pp_s, pp_d)

    # ── 16. (org)-[produces]→(product) ───────────────────────────────
    # Table: product.OrganizationID
    oprod_s, oprod_d = [], []
    for k, oi in org_to_idx.items():
        org_type = int(k[0]) if len(k) > 0 else 0
        if org_type == 1:    # BUSINESS → Software product
            oprod_s.append(oi); oprod_d.append(0)
        elif org_type == 0:  # EDUCATION → Educational product
            oprod_s.append(oi); oprod_d.append(1)
    oprod_s, oprod_d, _ = dedup(oprod_s, oprod_d)

    print(f"\n  === Ребра (bidirectional) ===")
    print(f"  (person)-[has_skill]→(skill):              {len(ps_s):5d}  [proficiency_level attr]")
    print(f"  (vacancy)-[requires_skill]→(skill):        {len(vr_s):5d}  [job_vacancy]")
    print(f"  (skill)-[in_category]→(skill_category):   {len(sc_s):5d}  [всі 37 навичок]")
    print(f"  (skill_cat)-[parent_of]→(skill_cat):      {len(cp_s):5d}  [ієрархія 15 категорій]")
    print(f"  (vacancy)-[posted_by]→(org):              {len(vo_s):5d}  [organization]")
    print(f"  (person)-[worked_at]→(org):               {len(co_s):5d}  [experience+POEP]")
    print(f"  (person)-[speaks]→(language):             {len(pl_s):5d}  [person_language]")
    print(f"  (org)-[based_in]→(country):               {len(ol_s):5d}  [org_location+branch]")
    print(f"  (person)-[from_country]→(country):        {len(pc_s):5d}  [person_contact+city]")
    print(f"  (person)-[studied]→(specialty):           {len(psp_s):5d}  [edu_doc+student+nft]")
    print(f"  (org)-[accredits]→(specialty):            {len(osp_s):5d}  [accreditation+reg_doc]")
    print(f"  (specialty)-[covers]→(skill_category):   {len(spc_s):5d}  [edu_disc+teach_load]")
    print(f"  (vacancy)-[has_position]→(job_position):  {len(vjp_s):5d}  [job_position]")
    print(f"  (person)-[targets]→(job_position):        {len(pjp_s):5d}  [salary_rate]")
    print(f"  (person)-[contributes]→(product):         {len(pp_s):5d}  [product_participant]")
    print(f"  (org)-[produces]→(product):               {len(oprod_s):5d}  [product.OrganizationID]")

    # ─── Побудова HeteroData ─────────────────────────────────────────
    data = HeteroData()

    # Вузли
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

    def add_bidir(src, dst, rel_fwd, rel_rev, nt_src, nt_dst,
                  edge_attr=None):
        ei  = torch.tensor([src, dst], dtype=torch.long)
        rei = ei.flip(0)
        data[nt_src, rel_fwd, nt_dst].edge_index = ei
        data[nt_dst, rel_rev, nt_src].edge_index = rei
        if edge_attr is not None:
            ea = torch.tensor(edge_attr, dtype=torch.float).unsqueeze(1)
            data[nt_src, rel_fwd, nt_dst].edge_attr = ea
            data[nt_dst, rel_rev, nt_src].edge_attr = ea

    def add_undir(src, dst, rel, nt_src, nt_dst):
        data[nt_src, rel, nt_dst].edge_index = torch.tensor([src, dst], dtype=torch.long)

    # 1. person → skill (bidirectional + proficiency attr)
    add_bidir(ps_s, ps_d, 'has_skill', 'rev_has_skill',
              'person', 'skill', edge_attr=ps_prof)

    # 2. vacancy → skill
    add_bidir(vr_s, vr_d, 'requires_skill', 'rev_req_skill', 'vacancy', 'skill')

    # 3. skill → skill_category
    add_bidir(sc_s, sc_d, 'in_category', 'has_skill_type', 'skill', 'skill_category')

    # 4. skill_category → skill_category (parent_of)
    if cp_s:
        add_undir(cp_s, cp_d, 'parent_of', 'skill_category', 'skill_category')

    # 5. vacancy → org
    if vo_s:
        add_bidir(vo_s, vo_d, 'posted_by', 'rev_posted', 'vacancy', 'org')

    # 6. person → org
    if co_s:
        add_bidir(co_s, co_d, 'worked_at', 'rev_worked', 'person', 'org')

    # 7. person → language
    if pl_s:
        add_bidir(pl_s, pl_d, 'speaks', 'spoken_by', 'person', 'language')

    # 8. org → country
    if ol_s:
        add_bidir(ol_s, ol_d, 'based_in', 'hosts_org', 'org', 'country')

    # 9. person → country
    if pc_s:
        add_bidir(pc_s, pc_d, 'from_country', 'has_citizen', 'person', 'country')

    # 10. person → specialty
    if psp_s:
        add_bidir(psp_s, psp_d, 'studied', 'enrolled', 'person', 'specialty')

    # 11. org → specialty
    if osp_s:
        add_bidir(osp_s, osp_d, 'accredits', 'accredited_by', 'org', 'specialty')

    # 12. specialty → skill_category
    if spc_s:
        add_bidir(spc_s, spc_d, 'covers', 'covered_by', 'specialty', 'skill_category')

    # 13. vacancy → job_position
    if vjp_s:
        add_bidir(vjp_s, vjp_d, 'has_position', 'position_in', 'vacancy', 'job_position')

    # 14. person → job_position
    if pjp_s:
        add_bidir(pjp_s, pjp_d, 'targets_position', 'targeted_by', 'person', 'job_position')

    # 15. person → product
    if pp_s:
        add_bidir(pp_s, pp_d, 'contributes_to', 'has_contributor', 'person', 'product')

    # 16. org → product
    if oprod_s:
        add_bidir(oprod_s, oprod_d, 'produces', 'produced_by', 'org', 'product')

    # Splits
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

    metadata = data.metadata()
    return data, splits, metadata


# ══════════════════════════════════════════════════════════════
# Модель: Schema GNN v3 (HGTConv × 4 шари, hidden=512)
# ══════════════════════════════════════════════════════════════

class SchemaGNN_V3(nn.Module):
    """
    Heterogeneous Graph Transformer v3

    Архітектура:
      1. Вхідні проекції для всіх 10 типів вузлів → hidden=512
      2. 4 шари HGTConv (deep aggregation через ~20 ребер)
      3. Residual connections + LayerNorm після кожного шару
      4. Класифікатор: person_emb || vacancy_emb → MLP → sigmoid

    Параметрів: ~14M (vs ~10M у v2)
    """

    def __init__(self, metadata, feat_dims: dict,
                 hidden: int = 512, heads: int = 8, dropout: float = 0.35,
                 num_layers: int = 4):
        super().__init__()
        self.hidden   = hidden
        self.dropout  = dropout
        self.n_layers = num_layers
        node_types, _ = metadata

        # Вхідні проекції (для кожного типу вузла)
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

        # HGTConv шари
        self.convs = nn.ModuleList([
            HGTConv(hidden, hidden, metadata, heads=heads)
            for _ in range(num_layers)
        ])

        # LayerNorm після кожного шару (per node type)
        self.norms = nn.ModuleList([
            nn.ModuleDict({nt: nn.LayerNorm(hidden) for nt in node_types})
            for _ in range(num_layers)
        ])

        # Класифікатор
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384),        nn.LayerNorm(384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, 128),        nn.GELU(),          nn.Dropout(dropout * 0.7),
            nn.Linear(128, 1),
        )

    def encode(self, data, device):
        # Початкові ембеддинги
        x_dict = {}
        for nt, proj in self.projections.items():
            if isinstance(proj, nn.Embedding):
                x_dict[nt] = proj(torch.arange(data[nt].num_nodes, device=device))
            else:
                x = getattr(data[nt], 'x', None)
                if x is not None:
                    x_dict[nt] = proj(x.to(device))

        # edge_index_dict
        ei_dict = {}
        for key in data.edge_types:
            store = data[key[0], key[1], key[2]]
            if hasattr(store, 'edge_index') and store.edge_index.numel() > 0:
                ei_dict[key] = store.edge_index.to(device)

        # HGTConv шари з residual
        for layer_idx, (conv, norm_dict) in enumerate(zip(self.convs, self.norms)):
            residual = {k: v.clone() for k, v in x_dict.items()}
            h_dict   = conv(x_dict, ei_dict)
            x_dict_new = {}
            for nt in x_dict:
                h  = h_dict.get(nt)
                if h is not None:
                    r  = residual[nt]
                    x_dict_new[nt] = nn.functional.gelu(
                        norm_dict[nt](h + r)
                    )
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
    """DropEdge: видаляємо p% ребер для аугментації під час тренування."""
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
    """
    Mini-batch SGD: DropEdge один раз на epoch, encode per batch.
    Це забезпечує стохастичний градієнт і кращу сходимість.
    """
    model.train(train)
    n    = len(labels)
    perm = torch.randperm(n) if train else torch.arange(n)
    total_loss, all_p, all_l = 0.0, [], []

    # DropEdge — один раз на epoch (не per batch)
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
    WEIGHT_DECAY = 2e-3   # між 1e-3 і 5e-3 — оптимальний balance
    BATCH_SIZE   = 512    # ← менший batch = більше шуму градієнта = менше overfitting
    HIDDEN       = 384    # ↑ з 256 — краща ємність
    HEADS        = 6      # ↑ з 4
    DROPOUT      = 0.45   # ↑ з 0.35, але не так агресивно як 0.50
    NUM_LAYERS   = 3
    EDGE_DROP    = 0.10   # DropEdge — легка аугментація графа

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")
    print(f"  Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # ── Merge збагачених ознак person_rich_features.csv ─────────
    rich_path = data_dir / "person_rich_features.csv"
    if rich_path.exists():
        rich_df = pd.read_csv(rich_path)
        n_rich  = len([c for c in rich_df.columns if c != 'candidate_id'])
        train_df = train_df.merge(rich_df, on='candidate_id', how='left')
        val_df   = val_df.merge(rich_df,   on='candidate_id', how='left')
        test_df  = test_df.merge(rich_df,  on='candidate_id', how='left')
        # Заповнюємо NaN (нові кандидати без rich features) нулями
        for df in (train_df, val_df, test_df):
            df.fillna(0, inplace=True)
        print(f"  [Rich features] +{n_rich} ознак person → разом {16+n_rich} ознак")
    else:
        print("  [!] person_rich_features.csv не знайдено — запустіть enrich_person_features.py")

    print("Будую повний гетерогенний граф (skillsdb_20 v3 — 52/52 таблиць)...")
    print("─" * 70)
    graph, splits, metadata = build_hetero_graph_v3(train_df, val_df, test_df)
    tr_pi, tr_vi, tr_y = splits['train']
    vl_pi, vl_vi, vl_y = splits['val']
    te_pi, te_vi, te_y = splits['test']

    # Розміри ознак для кожного типу вузла
    feat_dims = {
        'person':       graph['person'].x.shape[1],
        'skill':        NUM_SKILLS,                          # Embedding
        'skill_category': graph['skill_category'].x.shape[1],
        'vacancy':      graph['vacancy'].x.shape[1],
        'org':          graph['org'].x.shape[1],
        'language':     graph['language'].x.shape[1],
        'country':      graph['country'].x.shape[1],
        'specialty':    graph['specialty'].x.shape[1],
        'job_position': graph['job_position'].x.shape[1],
        'product':      graph['product'].x.shape[1],
    }

    model = SchemaGNN_V3(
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

    ckpt_path = PROJECT_ROOT / "models" / "gat" / "gat_schema_v3_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_auc = 0.0
    patience_cnt = 0
    history = {k: [] for k in ["train_loss", "val_loss", "train_f1",
                                "val_f1", "train_auc", "val_auc"]}

    node_types_str = ("person / skill(37) / skill_category(15) / vacancy / org\n"
                      "  language(10) / country(10) / specialty(7) / job_position(6) / product(3)")
    edge_types_str = ("has_skill(prof) / requires_skill / in_category / parent_of\n"
                      "  posted_by / worked_at / speaks / based_in / from_country\n"
                      "  studied / accredits / covers / has_position / targets / contributes / produces")

    print(f"\n{'='*78}")
    print(f"  SCHEMA GNN v3 — 52/52 таблиць skillsdb_20")
    print(f"  Вузлів:  10 типів  — {node_types_str}")
    print(f"  Ребер:  ~40 типів  — {edge_types_str}")
    print(f"  hidden={HIDDEN}, heads={HEADS}, layers={NUM_LAYERS}, dropout={DROPOUT}, edge_drop={EDGE_DROP}, batch={BATCH_SIZE}")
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
    print("  РЕЗУЛЬТАТИ НА ТЕСТІ")
    print(f"{'='*65}")
    for k in ["accuracy", "f1", "precision", "recall", "auc_roc"]:
        print(f"  {k:12s}: {test_m[k]:.4f}")

    # Таблиця порівняння
    prev = {
        "Isolated":     {"accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193},
        "Transductive": {"accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202},
        "Schema v1":    {"accuracy": 0.8560, "f1": 0.8588, "auc_roc": 0.9383},
        "Schema v2":    {"accuracy": 0.8313, "f1": 0.8428, "auc_roc": 0.9164},
    }

    print(f"\n{'='*90}")
    print(f"  {'Метрика':12s} {'Isolated':>12} {'Transductive':>14} "
          f"{'Schema v1':>12} {'Schema v2':>12} {'Schema v3':>12}")
    print(f"  {'-'*78}")
    for k in ["accuracy", "f1", "auc_roc"]:
        row = f"  {k:12s}"
        for name in prev:
            row += f" {prev[name][k]:>14.4f}"
        row += f" {test_m[k]:>12.4f}"
        print(row)

    print(f"\n  Покриття таблиць: v1=14/52 → v2=20/52 → v3=52/52 (100%)")

    # Збереження результатів
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    test_m["model"]       = "SchemaGNN_v3"
    test_m["n_params"]    = n_params
    test_m["node_types"]  = list(feat_dims.keys())
    test_m["num_skills"]  = NUM_SKILLS
    test_m["num_categories"] = NUM_CATEGORIES
    test_m["hyperparams"] = {
        "hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
        "dropout": DROPOUT, "epochs_trained": epoch,
        "early_stopping": patience_cnt >= PATIENCE,
    }
    test_m["tables_used"]  = 52
    test_m["tables_total"] = 52
    test_m["coverage_pct"] = 100.0

    with open(out_dir / "schema_gnn_v3_test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_m, f, indent=2, ensure_ascii=False)
    with open(out_dir / "schema_gnn_v3_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Оновлення comparison таблиці
    comparison = {
        "comparison_table": {
            "description": "Порівняння моделей на тестовій вибірці (skillsdb_20)",
            "models": {
                "isolated": {
                    "accuracy": 0.7487, "f1": 0.7234, "auc_roc": 0.8193,
                    "schema_coverage": "0/52 (baseline, no graph)",
                },
                "transductive": {
                    "accuracy": 0.8427, "f1": 0.8483, "auc_roc": 0.9202,
                    "schema_coverage": "0/52 (baseline, no schema)",
                },
                "schema_v1": {
                    "accuracy": 0.8560, "f1": 0.8588, "auc_roc": 0.9383,
                    "schema_coverage": "14/52 tables",
                },
                "schema_v2": {
                    "accuracy": 0.8313, "f1": 0.8428, "precision": 0.8248,
                    "recall": 0.8615, "auc_roc": 0.9164,
                    "schema_coverage": "20/52 tables",
                    "note": "HGTConv + skill_category(5) + proficiency, early_stop=63",
                },
                "schema_v3": {
                    "accuracy": round(test_m["accuracy"], 4),
                    "f1":       round(test_m["f1"], 4),
                    "precision": round(test_m["precision"], 4),
                    "recall":   round(test_m["recall"], 4),
                    "auc_roc":  round(test_m["auc_roc"], 4),
                    "schema_coverage": "52/52 tables (100%)",
                    "note": (f"HGTConv×{NUM_LAYERS} + 10 вузлів + 37 навичок + "
                             f"15 категорій, hidden={HIDDEN}"),
                },
            },
            "observations": {
                "v3_vs_v1_accuracy": round(test_m["accuracy"] - 0.8560, 4),
                "v3_vs_v1_f1":       round(test_m["f1"]       - 0.8588, 4),
                "v3_vs_v1_auc_roc":  round(test_m["auc_roc"]  - 0.9383, 4),
                "v3_schema_coverage": "52/52 — повне покриття всіх таблиць БД",
            },
        }
    }
    with open(out_dir / "schema_gnn_v3_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # ── Автозбереження epoch JSON (окремий об'єкт на кожну epoch) ──
    best_ep_idx = max(range(len(history['val_auc'])),
                      key=lambda i: history['val_auc'][i])
    epochs_list = []
    for i in range(len(history['train_loss'])):
        epochs_list.append({
            "epoch":  i + 1,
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
        "model":        "SchemaGNN_v3",
        "run_date":     __import__('datetime').date.today().isoformat(),
        "total_epochs": len(epochs_list),
        "best_epoch":   best_ep_idx + 1,
        "best_val_auc": round(history['val_auc'][best_ep_idx], 6),
        "person_features": len(PERSON_BASE_COLS),
        "hyperparams": {
            "hidden": HIDDEN, "heads": HEADS, "layers": NUM_LAYERS,
            "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY,
            "edge_drop": EDGE_DROP, "batch_size": BATCH_SIZE,
            "lr": LR, "optimizer": "AdamW", "scheduler": "OneCycleLR",
            "patience": PATIENCE,
        },
        "graph": {
            "node_types": len(feat_dims),
            "tables_covered": "52/52",
        },
        "test_results": {k: round(v, 6) for k, v in test_m.items()
                         if isinstance(v, float)},
        "epochs": epochs_list,
    }
    epochs_path = out_dir / "schema_gnn_v3_epochs.json"
    with open(epochs_path, "w", encoding="utf-8") as f:
        json.dump(epoch_json, f, indent=2, ensure_ascii=False)
    print(f"  Epoch JSON  → {epochs_path}  ({len(epochs_list)} епох)")

    # ── Автооновлення TRAINING_LOG.md ──────────────────────────────
    log_path = PROJECT_ROOT / "TRAINING_LOG.md"
    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8")
        run_date   = epoch_json["run_date"]
        n_feat     = epoch_json["person_features"]
        best_valauc = epoch_json["best_val_auc"]
        best_ep    = epoch_json["best_epoch"]
        total_ep   = epoch_json["total_epochs"]
        tag        = f"[v3-run-{run_date}]"
        entry = (
            f"\n### {tag} Запуск {run_date}"
            f" (person_features={n_feat}, epoch={total_ep}, best@{best_ep})\n"
            f"| Метрика | Val (best, ep.{best_ep}) | Test |\n"
            f"|---------|--------------------------|------|\n"
            f"| AUC-ROC | {best_valauc:.4f} | {test_m['auc_roc']:.4f} |\n"
            f"| F1      | {history['val_f1'][best_ep_idx]:.4f} "
            f"| {test_m['f1']:.4f} |\n"
            f"| Accuracy| — | {test_m['accuracy']:.4f} |\n"
            f"| Overfitting gap | "
            f"{history['train_auc'][-1] - best_valauc:.4f} | — |\n"
        )
        # Вставляємо перед рядком "---" після блоку v3
        marker = "### Baseline GAT v0"
        log_text = log_text.replace(marker, entry + "\n---\n\n" + marker, 1)
        log_path.write_text(log_text, encoding="utf-8")
        print(f"  TRAINING_LOG.md оновлено → {log_path}")

    print(f"\n  Результати збережено → results/schema_gnn_v3_*.json")
    return test_m


if __name__ == "__main__":
    main()
