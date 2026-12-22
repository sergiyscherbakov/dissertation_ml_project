"""Модель для оцінки одного кандидата у браузері.

Навчає XGBoost на парах кандидат — вакансія з data/real/pairs.csv і зберігає в matcher.json
    дерева рішень (обчислюються у браузері без сервера), назви ознак і порядок,
    вакансії з ознаками, довідники професійних груп і навичок, параметри формули EES.
Ознаки ті самі, що будує scripts/build_jobs_dataset.py, без джерел і ідентифікаторів.

    python webapp/export_matcher.py data/real webapp/static_data
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "webapp" / "backend"))
import build_jobs_dataset as bj  # noqa: E402
import ees as ees_mod  # noqa: E402

ROLE_LABELS = {
    "backend": "Розробка (бекенд, загальна)", "frontend": "Фронтенд", "mobile": "Мобільна розробка", "qa": "Тестування (QA)",
    "devops": "DevOps і хмара", "data_ml": "Дані й машинне навчання", "design": "Дизайн", "pm_ba": "Проєкти й аналітика",
    "support_admin": "Системне адміністрування й підтримка", "cybersecurity": "Кібербезпека", "management": "Керівництво",
    "marketing": "Маркетинг і контент", "sales_retail": "Продажі й торгівля", "customer_service": "Обслуговування клієнтів",
    "accounting_finance": "Бухгалтерія й фінанси", "legal_hr": "Право і HR", "office_admin": "Офіс і адміністрування",
    "logistics_warehouse": "Логістика й склад", "driver": "Водії й транспорт", "production": "Виробництво",
    "construction": "Будівництво", "hospitality": "Готелі, ресторани, туризм", "medical": "Медицина", "education": "Освіта",
    "security": "Охорона", "defense_drones": "Безпілотники й оборона", "beauty_sports": "Краса і спорт", "culture": "Культура",
    "real_estate": "Нерухомість", "agriculture": "Сільське господарство", "other": "Інше",
}
SKILL_LABELS = {
    "Python": "Python", "Java": "Java", "JavaScript": "JavaScript", "TypeScript": "TypeScript", "CSharp": "C# / .NET", "CPP": "C++",
    "PHP": "PHP", "Go": "Go", "Kotlin": "Kotlin", "Swift": "Swift / iOS", "Android": "Android", "SQL": "SQL", "NoSQL": "NoSQL",
    "React": "React", "Angular": "Angular", "Vue": "Vue", "NodeJS": "Node.js", "Django": "Django / Flask / FastAPI", "Spring": "Spring",
    "HTML_CSS": "HTML / CSS", "Docker": "Docker", "Kubernetes": "Kubernetes", "Cloud": "AWS / Azure / GCP", "Linux": "Linux",
    "Git": "Git", "CI_CD": "CI/CD", "ML": "Машинне навчання", "Data": "Аналіз даних", "QA": "Тестування", "Design": "Дизайн, Figma",
    "Network": "Мережі", "Support": "Технічна підтримка", "Excel": "Excel", "Jira": "Jira", "Agile": "Scrum / Agile", "1C": "1С",
    "Marketing": "Маркетинг, SEO, SMM", "Blockchain": "Блокчейн", "Security": "Кібербезпека", "Sales": "Продажі",
    "Cashier": "Каса", "DriverLicense": "Посвідчення водія", "Accounting": "Бухоблік", "Medical": "Медицина", "Teaching": "Викладання",
    "Cooking": "Кулінарія", "Construction": "Будівельні роботи", "Warehouse": "Склад, логістика", "CustomerService": "Робота з клієнтами",
    "Legal": "Юридична робота", "Languages": "Іноземні мови", "OfficeSoft": "Офісні програми", "Equipment": "Обладнання, механіка",
    "Security_Guard": "Охорона",
}


def features(P: pd.DataFrame, roles: list[str]) -> pd.DataFrame:
    X = P.drop(columns=[c for c in P.columns if c in ("candidate_id", "vacancy_id", "match_label", "candidate_source", "vacancy_source")])
    for side in ("candidate", "vacancy"):
        col = f"{side}_role"
        for r in roles:
            X[f"{col}_{r}"] = (X[col] == r).astype(int)
        X = X.drop(columns=[col])
    return X.astype(float)


def main(src: Path, out: Path):
    P = pd.read_csv(src / "pairs.csv")
    V = pd.read_csv(src / "vacancies.csv")
    roles = sorted(set(P["candidate_role"]) | set(P["vacancy_role"]) | set(V["vacancy_role"]))
    X = features(P, roles)
    y = P["match_label"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                      random_state=42, n_jobs=2, eval_metric="logloss")
    m.fit(Xtr, ytr)
    pr = m.predict_proba(Xte)[:, 1]
    metrics = {"auc_roc": round(float(roc_auc_score(yte, pr)), 4), "f1": round(float(f1_score(yte, pr >= 0.5)), 4),
               "accuracy": round(float(accuracy_score(yte, pr >= 0.5)), 4), "train_pairs": int(len(Xtr)), "test_pairs": int(len(Xte))}
    print("XGBoost на тесті", metrics)

    booster = m.get_booster()
    names = list(X.columns)
    trees = [json.loads(t) for t in booster.get_dump(dump_format="json", with_stats=True)]

    def compact(n):
        """Лист — число. Вузол — [ознака, поріг, так, ні, пропуск, середнє піддерева, вага].
        Середнє піддерева (за кількістю навчальних пар) потрібне для пояснення: зміна середнього
        на кожному кроці шляху приписується ознаці цього вузла, сума внесків дорівнює відповіді дерева."""
        if "leaf" in n:
            return round(n["leaf"], 6)
        kids = {c["nodeid"]: c for c in n["children"]}
        f = names.index(n["split"]) if n["split"] in names else int(n["split"][1:])
        yes, no = kids[n["yes"]], kids[n["no"]]
        cy, cn = compact(yes), compact(no)
        wy, wn = float(yes.get("cover", 1)), float(no.get("cover", 1))
        val = lambda c: c if not isinstance(c, list) else c[5]
        mean = (val(cy) * wy + val(cn) * wn) / max(wy + wn, 1e-12)
        return [f, n["split_condition"], cy, cn, 0 if n["missing"] == n["yes"] else 1, round(mean, 6)]
    cfg = json.loads(booster.save_config())
    base = float(str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]"))
    base_margin = float(np.log(base / (1 - base)))
    # перевірка: сума листів дерев + base_margin має давати ту саму ймовірність, що й модель
    margin = booster.predict(__import__("xgboost").DMatrix(Xte.iloc[:200]), output_margin=True)
    assert np.allclose(1 / (1 + np.exp(-margin)), pr[:200], atol=1e-5)

    ctrees = [compact(t) for t in trees]

    def walk(n, x):  # те саме обчислення, що робить браузер (порівняння у float32, як у XGBoost)
        while isinstance(n, list):
            v = x[n[0]]
            n = (n[2] if n[4] == 0 else n[3]) if np.isnan(v) else (n[2] if np.float32(v) < np.float32(n[1]) else n[3])
        return n
    xs = Xte.iloc[:200].values
    mine = np.array([base_margin + sum(walk(t, r) for t in ctrees) for r in xs])
    err = float(np.abs(mine - margin).max())
    print("розбіжність з моделлю", err, "середня різниця", float((mine - margin).mean()))
    assert err < 1e-3

    def explain(n, x, acc):  # внески ознак уздовж шляху
        while isinstance(n, list):
            v = x[n[0]]
            nxt = (n[2] if n[4] == 0 else n[3]) if np.isnan(v) else (n[2] if np.float32(v) < np.float32(n[1]) else n[3])
            acc[n[0]] = acc.get(n[0], 0.0) + ((nxt[5] if isinstance(nxt, list) else nxt) - n[5])
            n = nxt
    r0 = xs[0]
    acc: dict = {}
    for t in ctrees:
        explain(t, r0, acc)
    expected = base_margin + sum(t[5] if isinstance(t, list) else t for t in ctrees)
    print("пояснення: базове", round(expected, 4), "+ внески", round(sum(acc.values()), 4), "=", round(expected + sum(acc.values()), 4), "модель", round(float(margin[0]), 4))
    assert abs(expected + sum(acc.values()) - margin[0]) < 1e-3

    vcols = [c for c in V.columns if c != "vacancy_title"]
    vac = {"columns": ["vacancy_title"] + vcols,
           "rows": [[None if (isinstance(v, float) and np.isnan(v)) else (round(v, 2) if isinstance(v, float) else v) for v in r]
                    for r in V[["vacancy_title"] + vcols].itertuples(index=False)]}
    data = {
        "model": "XGBoost", "metrics": metrics, "feature_names": names, "base_margin": base_margin,
        "trees": ctrees,
        "roles": [{"key": r, "label": ROLE_LABELS.get(r, r)} for r in roles],
        "skills": [{"key": k, "label": SKILL_LABELS.get(k, k)} for k in bj.SKILLS],
        "ees_cfg": ees_mod.load_cfg(ROOT),
        "vacancies": vac,
        "defaults": {c: (None if pd.isna(v) else float(v)) for c, v in P.filter(like="candidate_").select_dtypes("number").median().items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "matcher.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("збережено", out / "matcher.json", round((out / "matcher.json").stat().st_size / 1e6, 2), "МБ, дерев", len(trees))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
