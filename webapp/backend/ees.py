"""Показник еквівалентності досвіду EES (Experience Equivalence Score).

Формула з `utils/helpers.py` проєкту
    EES = base^0.8 × endorsement_factor × synergy × time_decay × threshold_bonus,  EES ≤ 5
    base               = Σ weight_type × intensity × ln(1 + тривалість у місяцях)
    endorsement_factor = base_e + multiplier × (1 − exp(−decay_rate × рекомендації))
    synergy            = добуток множників стеків навичок (backend, ML, blockchain)
    time_decay         = exp(−time_decay_rate × років тому)
    threshold_bonus    = 1 + 0.2 / (1 + exp(−5 (base − 2))), якщо base > 1.5
Параметри беруться з `configs/config.yaml` (розділ ees_model).

Табличні дані містять кількість епізодів, а не тривалість кожного, тому
використовуються середні тривалості з генератора даних проєкту
(`scripts/generate_synthetic.py`)
    стажування   епізод 2 місяці,   інтенсивність 0.8, вага internship
    проєкт       епізод 3.5 місяця, інтенсивність 0.5, вага university_project
Комерційний досвід, фриланс і коміти GitHub за задумом EES не входять у
перетворення автоматично, їх можна зіставити вручну
    комерційний досвід (роки) × 12 місяців, інтенсивність 1, вага commercial_work
    фриланс (місяці),                       інтенсивність 1, вага freelance
    коміти GitHub / 20 місяців,             інтенсивність 1, вага open_source
Синергія стеків за правилами проєкту
    backend     Python, Django, PostgreSQL
    ML          Python, TensorFlow або PyTorch, Machine Learning
    blockchain  Solidity, Web3, Blockchain
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CFG = {
    "weights": {"internship": 0.5, "university_project": 0.3, "commercial_work": 1.0, "freelance": 0.7, "open_source": 0.4},
    "endorsement": {"base": 1.0, "multiplier": 0.5, "decay_rate": 0.3},
    "time_decay_rate": 0.15,
    "synergy": {"backend_stack": 1.3, "ml_stack": 1.4, "blockchain_stack": 1.5},
}

ROLES = {
    "internship": ("Стажування, кількість", ["internships_count", "internship"]),
    "project": ("Проєкти, кількість", ["projects_count", "project"]),
    "endorsements": ("Рекомендації", ["endorsements_count", "endorsement", "endorse"]),
    "years_ago": ("Років від останнього досвіду", ["years_ago", "years_since"]),
    "commercial": ("Комерційний досвід, роки (вручну)", []),
    "freelance": ("Фриланс, місяці (вручну)", []),
    "open_source": ("Коміти GitHub (вручну)", []),
    "existing": ("Наявний стовпець EES", ["ees_score", "ees"]),
}


def load_cfg(project: Path) -> dict:
    f = project / "configs" / "config.yaml"
    try:
        import yaml
        cfg = yaml.safe_load(f.read_text(encoding="utf-8")).get("ees_model")
        if cfg:
            return cfg
    except Exception:
        pass
    return DEFAULT_CFG


def detect(df: pd.DataFrame, user_map: dict | None = None) -> dict:
    """Повертає зіставлення ролей EES зі стовпцями таблиці."""
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    low = {c: c.lower() for c in cols}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()
    for role, (_, keys) in ROLES.items():
        mapping[role] = None
        if user_map and role in user_map:
            mapping[role] = user_map[role] or None
            if mapping[role]:
                used.add(mapping[role])
            continue
        if not keys:
            continue
        for k in keys:
            hit = [c for c in cols if k in low[c] and c not in used and
                   not (role != "existing" and "ees" in low[c]) and
                   not (role == "commercial" and ("required" in low[c] or "vacancy" in low[c]))]
            # перевага стовпцям кандидата
            hit.sort(key=lambda c: (0 if any(t in low[c] for t in ("candidate", "person", "student")) else 1, len(c)))
            if hit:
                mapping[role] = hit[0]
                used.add(hit[0])
                break
    skills = [c for c in df.columns if "skill_" in c.lower() and "vacancy" not in c.lower()
              and pd.api.types.is_numeric_dtype(df[c])]
    return {"mapping": mapping, "skills": skills}


def _skill(df, skills, *names):
    for n in names:
        for c in skills:
            if c.lower().endswith("skill_" + n.lower()):
                return df[c].fillna(0).astype(float) > 0
    return pd.Series(False, index=df.index)


def compute(df: pd.DataFrame, cfg: dict, det: dict) -> dict:
    m, skills = det["mapping"], det["skills"]
    exp_roles = ["internship", "project", "commercial", "freelance", "open_source"]
    if not any(m.get(r) for r in exp_roles):
        return {"available": False,
                "reason": "У таблиці не знайдено стовпців академічного досвіду (кількість стажувань і проєктів). "
                          "Зіставте стовпці вручну в налаштуваннях запуску"}
    w = cfg["weights"]
    get = lambda r: df[m[r]].fillna(0).astype(float).clip(lower=0) if m.get(r) else pd.Series(0.0, index=df.index)
    contrib = {
        "internship": w.get("internship", 0.5) * 0.8 * np.log1p(2.0) * get("internship"),
        "project": w.get("university_project", 0.3) * 0.5 * np.log1p(3.5) * get("project"),
        "commercial": w.get("commercial_work", 1.0) * np.log1p(get("commercial") * 12),
        "freelance": w.get("freelance", 0.7) * np.log1p(get("freelance")),
        "open_source": w.get("open_source", 0.4) * np.log1p(get("open_source") / 20),
    }
    base = sum(contrib.values())
    e = cfg["endorsement"]
    endorse = e["base"] + e["multiplier"] * (1 - np.exp(-e["decay_rate"] * get("endorsements")))
    syn_cfg = cfg["synergy"]
    py = _skill(df, skills, "Python")
    backend = py & _skill(df, skills, "Django") & _skill(df, skills, "PostgreSQL")
    ml = py & _skill(df, skills, "TensorFlow", "PyTorch") & _skill(df, skills, "Machine Learning", "Machine_Learning", "MachineLearning")
    chain = _skill(df, skills, "Solidity") & _skill(df, skills, "Web3", "Web3.js") & _skill(df, skills, "Blockchain")
    synergy = (np.where(backend, syn_cfg["backend_stack"], 1.0) * np.where(ml, syn_cfg["ml_stack"], 1.0) *
               np.where(chain, syn_cfg["blockchain_stack"], 1.0))
    decay = np.exp(-cfg["time_decay_rate"] * get("years_ago"))
    bonus = np.where(base > 1.5, 1 + 0.2 / (1 + np.exp(-5 * (base - 2.0))), 1.0)
    ees = np.minimum((base.clip(lower=0) ** 0.8) * endorse * synergy * decay * bonus, 5.0)
    comp = pd.DataFrame({"base": base, "endorsement_factor": endorse, "synergy": synergy,
                         "time_decay": decay, "threshold_bonus": bonus, "ees": ees}, index=df.index)
    counts, edges = np.histogram(ees, bins=20, range=(0, max(5.0, float(ees.max()))))
    out = {
        "available": True,
        "mapping": [{"role": r, "label": ROLES[r][0], "column": m.get(r)} for r in ROLES],
        "skills": skills,
        "params": cfg,
        "stats": {k: {"mean": float(comp[k].mean()), "min": float(comp[k].min()), "max": float(comp[k].max())} for k in comp.columns},
        "contrib_mean": {k: float(v.mean()) for k, v in contrib.items()},
        "stacks": {"backend": int(backend.sum()), "ml": int(ml.sum()), "blockchain": int(chain.sum())},
        "hist": [{"x0": round(float(edges[i]), 3), "x1": round(float(edges[i + 1]), 3), "count": int(c)} for i, c in enumerate(counts)],
        "capped": int((ees >= 5.0).sum()),
        "sample": comp.head(8).round(4).reset_index().rename(columns={"index": "row"}).to_dict("records"),
    }
    if m.get("existing"):
        ex = df[m["existing"]].astype(float)
        out["existing_corr"] = float(np.corrcoef(ex.fillna(ex.mean()), ees)[0, 1]) if ex.std() > 0 else None
    return {"result": out, "values": comp}
