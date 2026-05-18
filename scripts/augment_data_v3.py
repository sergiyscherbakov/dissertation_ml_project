"""
augment_data_v3.py — генерація синтетичних даних 10× від оригінального train.csv

Алгоритм:
1. Читаємо оригінальний train.csv (7 000 рядків)
2. Окремо витягуємо профілі кандидатів та вакансій (по унікальних ID)
3. Генеруємо нові профілі шляхом:
   а) Gaussian noise на неперервні ознаки
   б) Multinomial sampling для дискретних (skills, levels)
4. Комбінуємо нові пари (cand × vac) та визначаємо мітку
   через skill-overlap score (аналогічно оригінальній логіці)
5. Зберігаємо train_augmented.csv (70 000 рядків = 10×)
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
np.random.seed(SEED)

DATA_DIR  = Path(__file__).parent.parent / "data" / "processed" / "tabular"
OUT_FILE  = DATA_DIR / "train_augmented.csv"
TARGET_N  = 70_000   # 10× від 7 000

# Колонки
CAND_CONT = ['candidate_age', 'candidate_gpa', 'candidate_university_rank',
             'candidate_years_experience', 'candidate_ees_score',
             'candidate_tokens_earned', 'candidate_github_stars',
             'candidate_github_commits', 'candidate_salary_expectation'
             if False else 'candidate_endorsements_count']

CAND_INT  = ['candidate_education_level', 'candidate_internships_count',
             'candidate_projects_count', 'candidate_blockchain_verified',
             'candidate_publications_count', 'candidate_skills_count',
             'candidate_english_level']

CAND_SKILL = ['candidate_skill_Python', 'candidate_skill_Java',
              'candidate_skill_JavaScript', 'candidate_skill_SQL',
              'candidate_skill_ML', 'candidate_skill_Docker',
              'candidate_skill_Git', 'candidate_skill_React']

VAC_CONT  = ['vacancy_salary_min', 'vacancy_salary_max',
             'vacancy_required_experience']

VAC_INT   = ['vacancy_position_level', 'vacancy_company_size',
             'vacancy_company_type', 'vacancy_remote_allowed',
             'vacancy_skills_count']

VAC_SKILL = ['vacancy_skill_Python', 'vacancy_skill_Java',
             'vacancy_skill_JavaScript', 'vacancy_skill_SQL',
             'vacancy_skill_ML', 'vacancy_skill_Docker']


def match_label(row: pd.Series) -> int:
    """
    Визначає мітку за skill overlap.
    Логіка: якщо кандидат покриває ≥ 60% вимог вакансії → match (1), інакше → 0.
    """
    vac_skills  = [c for c in VAC_SKILL  if row.get(c, 0) > 0]
    cand_skills = {c.replace('vacancy_', 'candidate_'): row.get(c.replace('vacancy_', 'candidate_'), 0)
                   for c in vac_skills}
    if not vac_skills:
        return 1  # вакансія без вимог — завжди match
    covered = sum(1 for c, v in cand_skills.items() if v > 0)
    ratio   = covered / len(vac_skills)
    # level penalty: позиція рівня 3/4 потребує досвіду
    level = int(row.get('vacancy_position_level', 1))
    exp   = float(row.get('candidate_years_experience', 0))
    if level >= 3 and exp < 2.0:
        ratio -= 0.2
    threshold = 0.6
    return 1 if ratio >= threshold else 0


def match_score(row: pd.Series) -> float:
    vac_skills  = [c for c in VAC_SKILL if row.get(c, 0) > 0]
    if not vac_skills:
        return 1.0
    cand_vals = [row.get(c.replace('vacancy_', 'candidate_'), 0) for c in vac_skills]
    vac_vals  = [row.get(c, 1) for c in vac_skills]
    # зважений overlap (навичка / рівень вакансії)
    score = sum(min(cv, vv) / max(vv, 1) for cv, vv in zip(cand_vals, vac_vals)) / len(vac_skills)
    level = int(row.get('vacancy_position_level', 1))
    exp   = float(row.get('candidate_years_experience', 0))
    if level >= 3 and exp < 2.0:
        score *= 0.7
    return float(np.clip(score, 0.0, 1.0))


def perturb_cand(cand: pd.Series, noise: float = 0.08) -> pd.Series:
    """Генерує новий профіль кандидата з шумом навколо існуючого."""
    c = cand.copy()
    # Неперервні — Gaussian noise
    for col in ['candidate_gpa', 'candidate_years_experience', 'candidate_ees_score']:
        if col in c.index:
            c[col] = float(np.clip(c[col] + np.random.normal(0, abs(c[col]) * noise + 1e-6), 0, None))
    if 'candidate_age' in c.index:
        c['candidate_age'] = int(np.clip(c['candidate_age'] + np.random.randint(-3, 4), 18, 45))
    if 'candidate_university_rank' in c.index:
        c['candidate_university_rank'] = int(np.clip(
            c['candidate_university_rank'] + np.random.randint(-5, 6), 1, 100))
    # Дискретні — невеликий фліп
    for col in CAND_INT:
        if col in c.index and col not in ('candidate_education_level', 'candidate_blockchain_verified'):
            val = int(c[col])
            if np.random.rand() < 0.15:
                c[col] = max(0, val + np.random.choice([-1, 0, 1]))
    # Skills — flip one skill with 20% prob
    for col in CAND_SKILL:
        if col in c.index:
            if np.random.rand() < 0.20:
                max_val = 5
                c[col] = np.random.choice([0, 0, 0, int(c[col]), min(max_val, int(c[col]) + 1)])
    return c


def perturb_vac(vac: pd.Series, noise: float = 0.08) -> pd.Series:
    """Генерує нову вакансію з шумом навколо існуючої."""
    v = vac.copy()
    for col in ['vacancy_salary_min', 'vacancy_salary_max', 'vacancy_required_experience']:
        if col in v.index:
            v[col] = float(np.clip(v[col] + np.random.normal(0, abs(v[col]) * noise + 1e-6), 0, None))
    for col in VAC_INT:
        if col in v.index and col != 'vacancy_company_type':
            val = int(v[col])
            if np.random.rand() < 0.15:
                v[col] = max(0, val + np.random.choice([-1, 0, 1]))
    for col in VAC_SKILL:
        if col in v.index:
            if np.random.rand() < 0.20:
                c_val = int(v[col])
                v[col] = np.random.choice([0, 0, c_val, min(5, c_val + 1)])
    return v


def main():
    print("Читаємо оригінальний train.csv...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    print(f"  Оригінал: {len(train):,} рядків, {len(train.columns)} колонок")

    # Унікальні профілі кандидатів і вакансій
    # candidate_id та vacancy_id вже є серед стовпців з відповідним префіксом
    cand_cols = list(dict.fromkeys(['candidate_id'] + [c for c in train.columns if c.startswith('candidate_')]))
    vac_cols  = list(dict.fromkeys(['vacancy_id']   + [c for c in train.columns if c.startswith('vacancy_')]))
    label_cols = ['match_label', 'match_score']

    # groupby().first() — гарантує одну строку на ID навіть при неточних дублікатах
    cands = train[cand_cols].groupby('candidate_id').first()
    vacs  = train[vac_cols].groupby('vacancy_id').first()

    n_cands = len(cands)
    n_vacs  = len(vacs)
    print(f"  Унікальних кандидатів: {n_cands}, вакансій: {n_vacs}")

    # Скільки нових рядків генерувати
    n_synth = TARGET_N - len(train)
    print(f"  Генеруємо {n_synth:,} синтетичних рядків...")

    rows = []
    synth_cand_counter = 0
    synth_vac_counter  = 0

    # Пул нових профілів (перероблені оригінальні з шумом)
    synth_cand_pool = []
    synth_vac_pool  = []

    pool_size = min(5000, n_synth // 2)
    cand_idx_list = list(cands.index)
    vac_idx_list  = list(vacs.index)

    for _ in range(pool_size):
        cid = cand_idx_list[np.random.randint(n_cands)]
        synth_c = perturb_cand(cands.loc[cid])
        synth_cand_counter += 1
        synth_c_id = f"CAND_S{synth_cand_counter:05d}"
        synth_cand_pool.append((synth_c_id, synth_c))

        vid = vac_idx_list[np.random.randint(n_vacs)]
        synth_v = perturb_vac(vacs.loc[vid])
        synth_vac_counter += 1
        synth_v_id = f"VAC_S{synth_vac_counter:04d}"
        synth_vac_pool.append((synth_v_id, synth_v))

    all_cand_pool = [(cid, cands.loc[cid]) for cid in cand_idx_list] + synth_cand_pool
    all_vac_pool  = [(vid, vacs.loc[vid])  for vid in vac_idx_list]  + synth_vac_pool

    print(f"  Пул: {len(all_cand_pool)} кандидатів × {len(all_vac_pool)} вакансій")

    # Баланс класів: 50% match / 50% no-match (аналогічно оригіналу)
    half = n_synth // 2
    pos_rows, neg_rows = [], []

    attempts = 0
    max_attempts = n_synth * 20

    while (len(pos_rows) < half or len(neg_rows) < half) and attempts < max_attempts:
        attempts += 1
        ci, cand = all_cand_pool[np.random.randint(len(all_cand_pool))]
        vi, vac  = all_vac_pool[np.random.randint(len(all_vac_pool))]

        combined = pd.concat([cand.rename(lambda x: x), vac.rename(lambda x: x)])
        combined['candidate_id'] = ci
        combined['vacancy_id']   = vi
        lbl   = match_label(combined)
        score = match_score(combined)
        combined['match_label'] = lbl
        combined['match_score'] = score

        if lbl == 1 and len(pos_rows) < half:
            pos_rows.append(combined)
        elif lbl == 0 and len(neg_rows) < half:
            neg_rows.append(combined)

    synth_df = pd.DataFrame(pos_rows + neg_rows)
    print(f"  Синтетичних: {len(synth_df):,} рядків  "
          f"(pos={len(pos_rows)}, neg={len(neg_rows)}, attempts={attempts})")

    # Вирівнюємо колонки
    synth_df = synth_df.reindex(columns=train.columns, fill_value=0)

    # Об'єднуємо
    combined_df = pd.concat([train, synth_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    combined_df.to_csv(OUT_FILE, index=False)
    print(f"\n  Збережено → {OUT_FILE}")
    print(f"  Фінальний розмір: {len(combined_df):,} рядків")
    print(f"  Баланс класів: {combined_df['match_label'].mean():.3f} (pos ratio)")


if __name__ == "__main__":
    main()
