"""Реальний датасет «кандидат — вакансія» з відкритих IT-вакансій і резюме українських сайтів.

Вхід — каталог із сирими JSON, зібраними з work.ua, robota.ua, djinni.co і dou.ua
(файли *.json, кожен — список записів {source, type: vacancy|resume, url, title, ...}).
Вихід — каталог з трьома таблицями
    vacancies.csv   вакансії з ознаками (рівень, зарплата, досвід, віддалено, англійська, навички)
    candidates.csv  кандидати з ознаками (вік, досвід, стажування, проєкти, освіта, англійська, навички)
    pairs.csv       пари кандидат — вакансія з ознаками відповідності і міткою match_label

Персональні дані (імена, контакти, фото, адреси сторінок) у таблиці не потрапляють.

Мітка відповідності. Справжніх рішень роботодавців у відкритому доступі немає, тому мітка
будується з повних текстів: косинусна близькість TF-IDF між текстом резюме і текстом вакансії,
верхні 35% пар отримують match_label = 1. Сама близькість у таблицю не потрапляє, а
структуровані ознаки пари рахуються окремо, тож модель вчиться відновлювати текстову
відповідність за ознаками.

Запуск
    python scripts/build_jobs_dataset.py <каталог сирих JSON> data/real
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

USD_UAH = 41.5
SEED = 42
PAIRS_PER_CANDIDATE = 10

SKILLS = {
    "Python": r"\bpython\b", "Java": r"\bjava\b(?!\s*script)", "JavaScript": r"\bjava\s*script\b|\bjs\b", "TypeScript": r"\btypescript\b",
    "CSharp": r"c#|\.net\b|\bdotnet\b", "CPP": r"c\+\+", "PHP": r"\bphp\b|laravel|symfony", "Go": r"\bgolang\b|\bgo developer\b",
    "Kotlin": r"\bkotlin\b", "Swift": r"\bswift\b|\bios\b", "Android": r"\bandroid\b", "SQL": r"\bsql\b|mysql|postgres|ms sql|oracle",
    "NoSQL": r"mongodb|redis|elasticsearch", "React": r"\breact\b", "Angular": r"\bangular\b", "Vue": r"\bvue\b",
    "NodeJS": r"node\.?js", "Django": r"\bdjango\b|\bflask\b|fastapi", "Spring": r"\bspring\b", "HTML_CSS": r"\bhtml\b|\bcss\b",
    "Docker": r"\bdocker\b", "Kubernetes": r"kubernetes|\bk8s\b", "Cloud": r"\baws\b|\bazure\b|\bgcp\b|google cloud",
    "Linux": r"\blinux\b|\bunix\b", "Git": r"\bgit\b|github|gitlab", "CI_CD": r"ci/cd|jenkins|github actions|gitlab ci",
    "ML": r"machine learning|машинн\w* навчан|\bml\b|deep learning|tensorflow|pytorch|scikit", "Data": r"pandas|data analy|аналітик даних|power bi|tableau|\betl\b",
    "QA": r"\bqa\b|тестуван|тестувальник|selenium|cypress|playwright", "Design": r"figma|ui/ux|\bux\b|дизайн", "Network": r"cisco|мереж|tcp/ip|mikrotik",
    "Support": r"технічн\w* підтримк|helpdesk|service desk|сисадмін|системн\w* адміністратор", "Excel": r"\bexcel\b",
    "Jira": r"\bjira\b|confluence", "Agile": r"scrum|agile|kanban", "1C": r"\b1с\b|\b1c\b", "Marketing": r"\bseo\b|\bsmm\b|маркетинг|ppc|google ads|таргет",
    "Blockchain": r"blockchain|блокчейн|solidity|web3", "Security": r"кібербезпек|security|pentest|\bsoc\b",
    # навички поза IT
    "Sales": r"продаж|sales|клієнтськ\w* баз|холодн\w* дзвін|переговор", "Cashier": r"касов|каса\b|касир|розрахунк\w* з покупц|pos-термінал",
    "DriverLicense": r"посвідченн\w* водія|категорі\w* [bcde]\b|водійськ|кат\. [bcde]", "Accounting": r"бухгалтер|облік|податков|звітніст|m\.?e\.?doc|баланс",
    "Medical": r"медичн|пацієнт|ін'єкц|лікуван|фармац|аптек", "Teaching": r"викладан|навчанн\w* дітей|педагог|уроки|репетитор",
    "Cooking": r"кухн|готуванн|страв|кондитер|піца|суші", "Construction": r"будівн|ремонт|монтаж|зварюв|штукатур|електромонтаж",
    "Warehouse": r"склад|комплектуван|вантаж|навантажувач|логісти", "CustomerService": r"обслуговуванн\w* клієнт|кол-центр|call.?cent|консультуванн",
    "Legal": r"юридичн|договор|правов|адвокат|судов", "Languages": r"англійськ|німецьк|польськ|english", "OfficeSoft": r"\bms office\b|\bword\b|outlook|google docs",
    "Equipment": r"верстат|обладнанн|техобслуговуванн|слюсар|механік", "Security_Guard": r"охорон|пропускн|відеоспостереженн",
}
SKILL_RE = {k: re.compile(v, re.I) for k, v in SKILLS.items()}

ROLES = [
    ("defense_drones", r"бпла|дрон|\bfpv\b|\buav\b|\bреб\b|\bрер\b|\bнрк\b|оператор 3d"),
    ("cybersecurity", r"кібербезпек|cyber|security (?:assessment|officer|engineer|analyst)|pentest|antifraud|фрод"),
    ("accounting_finance", r"payment|billing|finance|financial|accountant|tax|risk manager|loan|\bpsp\b|бухгалтер|економіст|фінанс"),
    ("marketing", r"copywrit|social media|\baso\b|link building|\bcrm\b|retention|media buy|influence|creative|ad operations|seo|smm|marketing|маркетолог|контент|content|affiliate|таргет"),
    ("sales_retail", r"business development|growth|partner|account acquisition|customer success|vip manager|provider manager|bdm\b"),
    ("legal_hr", r"talent|sourcing|recruit|рекрутер|\bhr\b|кадр|юрист|legal"),
    ("hospitality", r"ресторан|кафе|готел"),
    ("management", r"директор|\bcto\b|\bcio\b|chief|head of|керівник|технічн\w* керівник|управляюч|operations manager|операційн\w* менеджер|team lead|tech lead|architect|program manager"),
    ("pm_ba", r"technical writer|технічн\w* письменник|consultant|консультант sap"),
    ("support_admin", r"системн\w* (?:адміністратор|администратор)|адміністратор баз|сисадмін|адміністратор мереж|\bi[tт][ -]?(?:спеціаліст|специалист|specialist|фахівець)|^\s*[iі][tт]\s*$|технічн\w* підтримк|техническ\w* поддержк|tech\w* support"),
    ("customer_service", r"customer (?:care|service|support)|оператор (?:чат|кол|call)|кол.?центр|клієнтськ\w* підтримк"),
    ("legal_hr", r"recruit|рекрутер|юрист|юрисконсульт|адвокат|\bhr\b|кадр|legal"),
    ("marketing", r"seo|smm|marketing|маркетолог|ppc|content|контент|affiliate|media buyer|farmer|lead generation|таргет|копірайтер"),
    ("sales_retail", r"account manager|акаунт|менеджер по роботі з клієнт|менеджер з роботи з клієнт|procurement|закупів"),
    ("pm_ba", r"аналітик|аналитик|analyst|координатор|проєктн\w* менеджер|менеджер проє?е?кт|project|product owner"),
    ("backend", r"программист|програміст|инженер-программист|розробник|разработчик|coder|верстальник"),
    ("driver", r"водій|водитель|driver|далекобій|експедитор|кур'єр|курьер"),
    ("sales_retail", r"продав|касир|консультант|торгов|мерчендайзер|менеджер з продаж|sales|супервайзер"),
    ("accounting_finance", r"бухгалтер|економіст|фінанс|аудитор|касов\w* операц"),
    ("medical", r"лікар|медсестр|медбрат|фармацевт|провізор|стоматолог|санітар|масажист"),
    ("education", r"вчитель|викладач|вихователь|педагог|репетитор|тренер"),
    ("hospitality", r"кухар|повар|бариста|офіціант|бармен|адміністратор ресторан|кондитер|пекар|посудомий|покоївк"),
    ("construction", r"будів|муляр|штукатур|маляр|електрик|зварюваль|сантехнік|монтажник|покрівельник|плиточник"),
    ("production", r"оператор верстат|слюсар|токар|механік|робітник|виробництв|швачк|технолог|контролер якост"),
    ("logistics_warehouse", r"комірник|кладовщик|вантажник|комплектувальник|логіст|склад"),
    ("office_admin", r"офіс.?менеджер|секретар|адміністратор|асистент|діловод|оператор пк|рецепціоніст"),
    ("legal_hr", r"юрист|юрисконсульт|адвокат|hr|рекрутер|кадр"),
    ("security", r"охоронник|охорона|сторож"),
    ("data_ml", r"data scien|machine learning|\bml\b|data analy|аналітик даних|data engineer|\bbi\b"),
    ("qa", r"\bqa\b|тестувальник|tester|test engineer|automation"),
    ("devops", r"devops|sre\b|cloud engineer|platform engineer"),
    ("frontend", r"front.?end|react|angular|vue|верстальник|web.?designer"),
    ("backend", r"back.?end|python|java\b|\.net|php|golang|node|ruby|c\+\+|developer|розробник|програміст|engineer"),
    ("mobile", r"android|ios|mobile|flutter"),
    ("design", r"design|дизайнер|ui/ux"),
    ("pm_ba", r"project manager|product manager|\bpm\b|business analyst|бізнес.?аналітик|scrum master|delivery"),
    ("support_admin", r"адміністратор|admin|support|підтримк|helpdesk|інженер|технік|network"),
    ("marketing", r"seo|smm|marketing|маркетолог|ppc|content"),
]
ROLE_RE = [(n, re.compile(p, re.I)) for n, p in ROLES]

LEVEL = [(4, r"\blead\b|head of|керівник|тімлід|team lead|architect|cto"), (3, r"\bsenior\b|\bсеньйор\b|провідний"),
         (2, r"\bmiddle\b|strong junior"), (1, r"\bjunior\b|джун|стажер|intern|trainee|початківц|без досвіду")]
ENG = [(5, r"c2|proficient|вільн"), (4, r"c1|advanced"), (3, r"b2|upper"), (2, r"b1|intermediate|середн"), (1, r"a2|pre.?intermediate|elementary|базов|a1|beginner")]


CAT_ROLE = {  # рубрики work.ua → професійні групи
    "administration": "office_admin", "construction-architecture": "construction", "accounting": "accounting_finance",
    "hotel-restaurant-tourism": "hospitality", "design-art": "design", "publishing-media": "marketing", "beauty-sports": "beauty_sports",
    "culture-music-showbiz": "culture", "logistic-supply-chain": "logistics_warehouse", "marketing-advertising-pr": "marketing",
    "healthcare": "medical", "real-estate": "real_estate", "education-scientific": "education", "security": "security",
    "sales": "sales_retail", "production-engineering": "production", "retail": "sales_retail", "office-secretarial": "office_admin",
    "agriculture": "agriculture", "insurance": "accounting_finance", "customer-service": "customer_service",
    "telecommunications": "support_admin", "management-executive": "management", "auto-transport": "driver",
    "hr-recruitment": "legal_hr", "banking-finance": "accounting_finance", "legal": "legal_hr",
}


def role_of(title: str, category: str | None = None) -> str:
    for n, r in ROLE_RE:
        if r.search(title or ""):
            return n
    return CAT_ROLE.get(category or "", "other")


def level_of(text: str) -> int:
    for lv, p in LEVEL:
        if re.search(p, text or "", re.I):
            return lv
    return 2


def english_of(text: str) -> int:
    m = re.search(r"(англійськ\w*|english)[^|.;]{0,40}", text or "", re.I)
    if not m:
        return 0
    seg = m.group(0)
    for lv, p in ENG:
        if re.search(p, seg, re.I):
            return lv
    return 2


def skills_of(text: str) -> dict:
    return {k: int(bool(r.search(text or ""))) for k, r in SKILL_RE.items()}


def money(s: str) -> tuple[float | None, float | None]:
    """Діапазон зарплати в гривнях з рядка «70 000 – 100 000 грн», «$1 500», «до $3000»."""
    if not s:
        return None, None
    t = s.replace(" ", " ").replace(" ", " ")
    usd = "$" in t or "usd" in t.lower()
    nums = [float(x.replace(" ", "")) for x in re.findall(r"\d[\d ]{2,}\d|\d{3,}", t)]
    nums = [n for n in nums if 100 <= n <= 2_000_000]
    if not nums:
        return None, None
    k = USD_UAH if usd else 1.0
    lo, hi = min(nums[:2]) * k, max(nums[:2]) * k
    if re.search(r"\bдо\b|up to", t, re.I) and len(nums) == 1:
        lo = None
    return lo, hi


def years_from_text(s: str) -> float:
    total = 0.0
    for y, m in re.findall(r"\((?:(\d+)\s*(?:рік|роки|років))?\s*(?:(\d+)\s*(?:місяць|місяці|місяців))?\)", s or ""):
        if y or m:
            total += int(y or 0) + int(m or 0) / 12
    return round(total, 2)


def diff_years(s: str) -> float:
    y = re.search(r"(\d+)\s*р", s or "")
    m = re.search(r"(\d+)\s*міс", s or "")
    return (int(y.group(1)) if y else 0) + (int(m.group(1)) / 12 if m else 0)


def sid(prefix: str, url: str) -> str:
    return f"{prefix}_{hashlib.sha1(url.encode()).hexdigest()[:8].upper()}"


def load(raw: Path) -> list[dict]:
    """Унікальні записи за адресою; повна сторінка має перевагу над карткою зі списку."""
    by_url: dict[str, dict] = {}
    for f in sorted(raw.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for o in data:
            u = (o.get("url") or "").split("?")[0].rstrip("/")
            if not u or not o.get("title"):
                continue
            if u not in by_url or (by_url[u].get("card") and not o.get("card")):
                by_url[u] = o
    return list(by_url.values())


def vacancy_row(o: dict) -> dict:
    meta, text, title = o.get("meta") or "", o.get("text") or "", o.get("title") or ""
    if o.get("card"):   # картка зі сторінки списку: зарплата, компанія, місто і короткий опис в одному тексті
        meta = text
    full = f"{title} {meta} {text} {o.get('skills') or ''}"
    lo = hi = None
    if o["source"] == "djinni.co" and o.get("salary") not in (None, "null"):
        try:
            v = json.loads(o["salary"]).get("value", {})
            lo, hi = (v.get("minValue") or v.get("value")), (v.get("maxValue") or v.get("value"))
            lo, hi = (lo * USD_UAH if lo else None), (hi * USD_UAH if hi else None)
        except Exception:
            pass
    if lo is None and hi is None:
        lo, hi = money(o.get("salary") or (meta.split("|")[3] if o["source"] == "work.ua" and meta.count("|") >= 3 else meta))
        if lo is None and hi is None:
            lo, hi = money(" ".join(p for p in meta.split("|") if re.search(r"грн|\$", p)))
    req = None
    if o["source"] == "djinni.co" and o.get("experience") not in (None, "null"):
        try:
            req = json.loads(o["experience"]).get("monthsOfExperience", 0) / 12
        except Exception:
            pass
    if req is None:
        m = re.search(r"(?:досвід\w*[^.|]{0,40}?|від|from|at least)\s*(\d+(?:[.,]\d)?)\s*\+?\s*(?:рок|рік|рр|year)", full, re.I)
        req = float(m.group(1).replace(",", ".")) if m else (0.0 if re.search(r"без досвіду|no experience", full, re.I) else None)
    remote = int(bool(re.search(r"віддален|remote|дистанц|telecommute", f"{meta} {o.get('remote') or ''} {title}", re.I)))
    sk = skills_of(full)
    return {"vacancy_id": sid("VAC", o["url"]), "vacancy_source": o["source"], "vacancy_title": title[:120], "vacancy_role": role_of(title, o.get("category")),
            "vacancy_position_level": level_of(title + " " + text[:600]), "vacancy_salary_min": lo, "vacancy_salary_max": hi,
            "vacancy_required_experience": req, "vacancy_remote_allowed": remote, "vacancy_english_level": english_of(full),
            "vacancy_skills_count": sum(sk.values()), **{f"vacancy_skill_{k}": v for k, v in sk.items()}, "_text": full}


def candidate_row(o: dict) -> dict:
    title = o.get("title") or ""
    if o["source"] == "robota.ua":
        exp = o.get("experience") or []
        years = round(sum(diff_years(e.get("datesDiff")) for e in exp), 2)
        positions = " ".join(e.get("position") or "" for e in exp)
        kw = " ".join(o.get("keywords") or [])
        full = f"{title} {positions} {kw}"
        age = re.search(r"(\d+)", o.get("age") or "")
        ends = [e.get("end") for e in exp if e.get("end")]
        current = any(not e.get("end") for e in exp)
        years_ago = 0.0 if current or not exp else (round((datetime.now() - datetime.fromisoformat(max(ends)[:10])).days / 365, 2) if ends else None)
        sal_lo, sal_hi = money(o.get("salary") or "")
        edu, student = None, int(bool(o.get("is_student")))
        intern = sum(bool(re.search(r"стаж|intern|trainee", e.get("position") or "", re.I)) for e in exp)
        n_jobs = len(exp)
    elif o.get("card"):   # картка резюме зі сторінки списку
        text = o.get("text") or ""
        full = f"{title} {text}"
        age = re.search(r"(\d{2})\s*(?:рік|роки|років)\b", text)
        # тривалості досвіду в картці: «Посада, Компанія, 2 роки 3 місяці» (вік — перший збіг «NN років», його пропускаємо)
        rest = text[age.end():] if age else text
        years = 0.0
        for y, m in re.findall(r"(?:(\d+)\s*(?:рік|роки|років))?\s*(?:(\d+)\s*(?:місяць|місяці|місяців))?(?=[,\s]|$)", rest):
            if y or m:
                years += int(y or 0) + int(m or 0) / 12
        years = round(years, 2) if years else (years_from_text(text) or None)
        sal_lo, sal_hi = money((re.search(r"\d[\d\s]{2,}\s*грн", text) or [""])[0])
        edu = 3 if re.search(r"вища освіта|вища\b", text, re.I) else None
        student = int(bool(re.search(r"студент", text, re.I)))
        intern = len(re.findall(r"стажист|стажер|стажуван|intern", text, re.I))
        n_jobs = None
        years_ago = None
    else:
        text = o.get("text") or ""
        full = f"{title} {o.get('skills') or ''} {text}"
        a = text.find("Досвід роботи")
        e = text.find("Освіта", a if a >= 0 else 0)
        exp_part = text[a:e] if a >= 0 else ""
        years = years_from_text(exp_part)
        age = re.search(r"Вік:\s*(\d+)", text)
        sal_lo, sal_hi = money((re.search(r"(\d[\d\s]{2,}\s*грн)", text[:400]) or [""])[0] if re.search(r"(\d[\d\s]{2,}\s*грн)", text[:400]) else "")
        edu_seg = text[e:e + 120] if e >= 0 else ""
        edu = 3 if re.search(r"вища|магістр|бакалавр|університет|інститут|академі", edu_seg, re.I) else (2 if re.search(r"неповна вища|коледж|технікум", edu_seg, re.I) else (1 if edu_seg else None))
        student = int(bool(re.search(r"студент", text, re.I)))
        intern = len(re.findall(r"стажист|стажер|стажуван|intern", exp_part, re.I))
        n_jobs = len(re.findall(r"\(\d+\s*(?:рік|роки|років|місяц)", exp_part))
        years_ago = 0.0 if re.search(r"по теперішній час|по нинішній час|по сьогодні", exp_part) else (None if not exp_part else 1.0)
    projects = len(re.findall(r"проєкт|проект|project|портфоліо|github", full, re.I))
    sk = skills_of(full)
    return {"candidate_id": sid("CAND", o["url"]), "candidate_source": o["source"], "candidate_title": title[:120], "candidate_role": role_of(title, o.get("category")),
            "candidate_age": int(age.group(1)) if age else None, "candidate_education_level": edu, "candidate_is_student": student,
            "candidate_years_experience": years, "candidate_jobs_count": n_jobs, "candidate_internships_count": intern,
            "candidate_projects_count": min(projects, 10), "candidate_years_ago": years_ago,
            "candidate_salary_expected": sal_hi or sal_lo, "candidate_english_level": english_of(full),
            "candidate_skills_count": sum(sk.values()), **{f"candidate_skill_{k}": v for k, v in sk.items()}, "_text": full}


def build(raw: Path, out: Path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    recs = load(raw)
    V = pd.DataFrame([vacancy_row(o) for o in recs if o["type"] == "vacancy"]).drop_duplicates("vacancy_id")
    C = pd.DataFrame([candidate_row(o) for o in recs if o["type"] == "resume"]).drop_duplicates("candidate_id")
    print(f"вакансій {len(V)}, кандидатів {len(C)}")
    V, C = V.reset_index(drop=True), C.reset_index(drop=True)
    # викиди розбору: зарплати поза 3 тис. — 500 тис. грн, нереальні строки досвіду
    for df, cols in ((V, ["vacancy_salary_min", "vacancy_salary_max"]), (C, ["candidate_salary_expected"])):
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[(df[c] < 3000) | (df[c] > 500_000), c] = np.nan
    C["candidate_age"] = pd.to_numeric(C["candidate_age"], errors="coerce")
    C.loc[(C["candidate_age"] < 15) | (C["candidate_age"] > 80), "candidate_age"] = np.nan
    for df, c, mx in ((C, "candidate_years_experience", 50), (C, "candidate_years_ago", 40), (V, "vacancy_required_experience", 15)):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] > mx, c] = np.nan

    # EES кандидата за формулою вебінтерфейсу (webapp/backend/ees.py): стажування, проєкти, давність досвіду
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp" / "backend"))
    import ees as ees_mod
    cfg = ees_mod.load_cfg(Path(__file__).resolve().parents[1])
    C["_ees"] = ees_mod.compute(C, cfg, ees_mod.detect(C))["values"]["ees"].values

    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vec.fit(pd.concat([V["_text"], C["_text"]]))
    VX, CX = vec.transform(V["_text"]), vec.transform(C["_text"])

    rng = np.random.default_rng(SEED)
    sim_all = (CX @ VX.T).toarray()
    by_role = {r: np.where(V["vacancy_role"].values == r)[0] for r in V["vacancy_role"].unique()}
    rows = []
    sk = list(SKILLS)
    vs = V[[f"vacancy_skill_{k}" for k in sk]].values
    cs = C[[f"candidate_skill_{k}" for k in sk]].values
    # близько 30 тис. пар: від 5 до 10 вакансій на кандидата
    per = max(5, min(PAIRS_PER_CANDIDATE, 30000 // max(1, len(C))))
    for i in range(len(C)):
        top = np.argsort(-sim_all[i])[:40]
        same = by_role.get(C["candidate_role"].iat[i], np.array([], int))
        # 4 найближчі за текстом, 3 тієї ж професійної групи, решта випадкові
        pick = set(rng.choice(top, 4, replace=False).tolist())
        if len(same):
            pick.update(rng.choice(same, min(3, len(same)), replace=False).tolist())
        while len(pick) < per:
            pick.add(int(rng.integers(len(V))))
        for j in list(pick)[:per]:
            need = vs[j].sum()
            matched = int((vs[j] & cs[i]).sum())
            union = int((vs[j] | cs[i]).sum())
            req = V["vacancy_required_experience"].iat[j]
            yrs = C["candidate_years_experience"].iat[i]
            smax = V["vacancy_salary_max"].iat[j]
            sexp = C["candidate_salary_expected"].iat[i]
            rows.append({
                "candidate_id": C["candidate_id"].iat[i], "vacancy_id": V["vacancy_id"].iat[j],
                "pair_skills_matched": matched, "pair_skill_coverage": round(matched / need, 4) if need else None,
                "pair_skill_jaccard": round(matched / union, 4) if union else 0.0,
                "pair_same_role": int(C["candidate_role"].iat[i] == V["vacancy_role"].iat[j]),
                "pair_experience_gap": round(yrs - req, 2) if pd.notna(req) and pd.notna(yrs) else None,
                # досвіду достатньо: комерційний досвід ≥ потрібного; з EES — комерційний + EES ≥ потрібного
                "pair_experience_ok": int((0 if pd.isna(yrs) else yrs) >= req) if pd.notna(req) else None,
                "pair_experience_ok_ees": int((0 if pd.isna(yrs) else yrs) + C["_ees"].iat[i] >= req) if pd.notna(req) else None,
                "pair_salary_fit": (int(sexp <= smax * 1.1) if pd.notna(sexp) and pd.notna(smax) else None),
                "pair_level_gap": int(V["vacancy_position_level"].iat[j]) - min(4, int((0 if pd.isna(yrs) else yrs) // 2) + 1),
                "match_score": round(float(sim_all[i, j]), 4),
            })
    P = pd.DataFrame(rows)
    # мітка лише з текстової близькості (TF-IDF), якої немає серед ознак пари
    thr = float(P["match_score"].quantile(0.65))
    P["match_label"] = (P["match_score"] >= thr).astype(int)
    # як EES змінює оцінку достатності досвіду (для сторінки результатів)
    k = P.dropna(subset=["pair_experience_ok"])
    grp = lambda m: {"pairs": int(m.sum()), "match_rate": round(float(k.loc[m, "match_label"].mean()), 4) if m.any() else None}
    ees_exp = {
        "pairs_with_requirement": int(len(k)),
        "ok_without_ees": round(float(k["pair_experience_ok"].mean()), 4),
        "ok_with_ees": round(float(k["pair_experience_ok_ees"].mean()), 4),
        "groups": [
            {"name": "Досвіду достатньо без EES", **grp(k["pair_experience_ok"] == 1)},
            {"name": "Достатньо лише завдяки EES", **grp((k["pair_experience_ok"] == 0) & (k["pair_experience_ok_ees"] == 1))},
            {"name": "Недостатньо навіть з EES", **grp(k["pair_experience_ok_ees"] == 0)},
        ],
        "ees_mean": round(float(C["_ees"].mean()), 4), "ees_max": round(float(C["_ees"].max()), 4),
        "ees_share_over_05": round(float((C["_ees"] > 0.5).mean()), 4),
    }
    P = P.merge(C.drop(columns=["_text", "candidate_title", "_ees"]), on="candidate_id").merge(V.drop(columns=["_text", "vacancy_title"]), on="vacancy_id")
    P = P.sample(frac=1, random_state=SEED).reset_index(drop=True)
    # match_score у таблицю не потрапляє: з нього мітка відновлюється напряму (витік цілі)
    cols = [c for c in P.columns if c not in ("match_score", "match_label")] + ["match_label"]
    P = P[cols]

    out.mkdir(parents=True, exist_ok=True)
    V.drop(columns=["_text"]).to_csv(out / "vacancies.csv", index=False)
    C.drop(columns=["_text", "_ees"]).to_csv(out / "candidates.csv", index=False)
    P.to_csv(out / "pairs.csv", index=False)
    src = pd.concat([V["vacancy_source"].value_counts().rename("vacancy"), C["candidate_source"].value_counts().rename("resume")], axis=1).fillna(0).astype(int)
    about = {
        "collected": datetime.now().strftime("%d.%m.%Y"),
        "sources": [{"name": s, "vacancy": int(r.vacancy), "resume": int(r.resume), "total": int(r.vacancy + r.resume)} for s, r in src.iterrows()],
        "tables": [
            {"name": "pairs.csv", "rows": len(P), "cols": P.shape[1], "note": "Пари кандидат — вакансія з ознаками обох сторін, ознаками відповідності і міткою match_label"},
            {"name": "candidates.csv", "rows": len(C), "cols": C.shape[1] - 1, "note": "Кандидати з резюме: досвід, освіта, англійська, навички"},
            {"name": "vacancies.csv", "rows": len(V), "cols": V.shape[1] - 1, "note": "Вакансії: рівень, зарплата, досвід, віддалено, навички"},
        ],
        "positive_share": round(float(P["match_label"].mean()), 4),
        "ees_experience": ees_exp,
        "usd_uah": USD_UAH,
    }
    (out / "about.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(about, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
