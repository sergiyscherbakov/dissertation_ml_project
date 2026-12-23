"""Записи досвіду кандидатів, з яких обчислено candidate_ees_score.

generate_synthetic.py рахує EES з переліку стажувань і проєктів кожного кандидата (тип, тривалість у місяцях,
інтенсивність, давність у роках), але в train.csv, validation.csv і test.csv зберігає лише кількості й підсумковий EES.
Скрипт повторює генерацію з тим самим початковим значенням (configs/config.yaml, random_seed), записує ці переліки
в data/processed/tabular/candidate_experience.csv і перевіряє, що EES кожного кандидата датасету точно
перераховується з файлу формулою utils/helpers.calculate_ees.

    python scripts/export_candidate_experience.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import generate_synthetic as g  # noqa: E402
from utils.helpers import calculate_ees, load_config  # noqa: E402

TAB = ROOT / "data" / "processed" / "tabular"


def main():
    cfg = load_config(str(ROOT / "configs" / "config.yaml"))
    calls = []
    orig = g.calculate_ees

    def spy(exps, endorsements, skills, config):
        calls.append((exps, endorsements, skills))
        return orig(exps, endorsements, skills, config)

    g.calculate_ees = spy
    full = g.generate_dataset(cfg["dataset"]["total_samples"], cfg, seed=cfg["random_seed"])
    g.calculate_ees = orig
    # кандидати генеруються першими, по 1 виклику calculate_ees на кандидата: CAND_00000 … CAND_01999
    cand = {f"CAND_{i:05d}": calls[i] for i in range(min(cfg["dataset"]["total_samples"], 2000))}

    data = pd.concat([pd.read_csv(TAB / n) for n in ("train.csv", "validation.csv", "test.csv")], ignore_index=True)
    people = data.drop_duplicates("candidate_id").set_index("candidate_id")
    rows = []
    for cid in people.index:
        exps, _, _ = cand[cid]
        for k, e in enumerate(exps, 1):
            rows.append({"candidate_id": cid, "experience_no": k, "experience_type": e["type"],
                         "duration_months": int(e["duration_months"]), "intensity": e["intensity"],
                         "years_ago": round(float(e["years_ago"]), 6)})
    out = pd.DataFrame(rows)

    # перевірка: EES з файлу дорівнює candidate_ees_score датасету
    worst = 0.0
    for cid, r in people.iterrows():
        exps = out[out.candidate_id == cid].to_dict("records")
        exps = [{"type": e["experience_type"], "duration_months": e["duration_months"], "intensity": e["intensity"],
                 "years_ago": e["years_ago"]} for e in exps]
        skills = [c[16:] for c in people.columns if c.startswith("candidate_skill_") and r[c] > 0]
        v = calculate_ees(exps, int(r["candidate_endorsements_count"]), skills, cfg)
        worst = max(worst, abs(v - r["candidate_ees_score"]))
        assert len(exps) == int(r["candidate_internships_count"]) + int(r["candidate_projects_count"]), cid
    print("кандидатів", len(people), "записів досвіду", len(out), "найбільша розбіжність EES", worst)
    assert worst < 1e-5
    out.to_csv(TAB / "candidate_experience.csv", index=False)
    print("збережено", TAB / "candidate_experience.csv")


if __name__ == "__main__":
    main()
