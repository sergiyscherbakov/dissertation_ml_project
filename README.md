# Dissertation ML Project

**Modeling Transparent Interaction Between Education and Business in the Digital Economy Based on Blockchain**



---

## Фінальна модель: Schema GNN v9 — Compact Hybrid

> AUC-ROC **0.9262** | F1 **0.8604** | Accuracy **0.8547** | Params **2.87M** | Overfitting gap **0.017**

**Архітектура:**
```
HGTConv (Heterogeneous Graph Transformer)
  8 типів вузлів × hidden=128, heads=4, layers=3
  DropEdge=0.10, Feature Masking p=0.25, Dropout=0.50, Label Smoothing ε=0.05

Classifier: [GNN_person(128) ‖ GNN_vacancy(128) ‖ raw_person(32) ‖ raw_vacancy(8)]
            → Linear(768→256) → GELU → BN → Dropout(0.50)
            → Linear(256→64)  → GELU → BN → Dropout(0.50)
            → Linear(64→1)    → Sigmoid
```

**Запуск фінальної моделі:**
```bash
pip install -r requirements.txt
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python scripts/train_gat_hetero_v9.py
# Checkpoint: models/gat/gat_schema_v9_best.pth
```

---

## Задача

Українські випускники потрапляють у "замкнене коло":
- **Компанії вимагають**: 2–3 роки комерційного досвіду
- **Випускники мають**: університетські проекти та стажування
- **Результат**: неможливо отримати роботу без досвіду, неможливо отримати досвід без роботи

**Рішення:** Гетерогенна GNN що моделює граф із 52 таблиць реальної навчально-бізнес БД (`skillsdb_20`) і передбачає відповідність кандидата вакансії.

---

## Результати — порівняння всіх версій

| Версія | Архітектура | AUC-ROC | F1 | Accuracy | Параметри |
|--------|------------|---------|-----|----------|-----------|
| v0 Baseline GAT | Гомогенний GATConv | 0.5147 | 0.688 | 0.525 | 1.47M |
| v1 Improved GAT | HeteroConv(GATConv) | 0.8193 | 0.723 | 0.749 | — |
| v2 Schema HGT | HGTConv, 5 типів вузлів | 0.9181 | 0.842 | 0.835 | 10.7M |
| v3 Full Schema | HGTConv, 10 типів, 52/52 таблиць | 0.9093 | 0.836 | 0.831 | 23.3M |
| v4 no country/lang | HGTConv, 8 типів вузлів | 0.8951 | 0.819 | 0.816 | 18.5M |
| v5 Anti-overfit | + Feature Masking + Label Smoothing | 0.8999 | 0.826 | 0.821 | 11.2M |
| v6 Scale Up | hidden=384, техніки v5 | 0.9126 | 0.842 | 0.838 | 22.6M |
| v7 Hybrid Clf | + raw features у classifier | 0.9156 | 0.842 | 0.835 | 22.9M |
| v8 Tight Reg | dropout=0.50, feat_mask=0.25 | 0.9217 | 0.855 | 0.849 | 22.9M |
| **v9 Compact** | **hidden=128, heads=4 ← ФІНАЛЬНА** | **0.9262** | **0.860** | **0.855** | **2.87M** |

---

## Структура графу (v9)

**Вузли — 8 типів:**

| Тип | К-сть | Ознаки |
|-----|-------|--------|
| person | ~6 984 | 32 (вік, GPA, токени, country_id, language_id, ...) |
| skill | 37 | learnable embedding |
| skill_category | 15 | one-hot + is_root |
| vacancy | ~6 488 | 8 (позиція, зарплата, тип компанії, ...) |
| org | ~150 | 6 (тип, розмір, is_edu, is_biz, ...) |
| specialty | 7 | one-hot + edu_level + credits |
| job_position | 6 | one-hot + salary proxy |
| product | 3 | one-hot + budget + team_size |

> `country` і `language` видалені як окремі вузли (ablation study показав шум від хабів) і додані як ознаки до `person`/`vacancy`.

**Ребра — 31 тип** (16 семантичних + 15 реверсів):

```
person → has_skill → skill
vacancy → requires_skill → skill
skill → in_category → skill_category
vacancy → posted_by → org
person → worked_at → org
person → studied → specialty
org → accredits → specialty
specialty → covers → skill_category
vacancy → has_position → job_position
person → targets → job_position
person → contributes → product
org → produces → product
+ реверси всіх вище
```

---

## Ablation Study

Мета: визначити які типи вузлів корисні, а які шкодять.

| Конфігурація | AUC-ROC | F1 | Overfitting gap |
|-------------|---------|-----|-----------------|
| full_v3 (baseline) | 0.8981 | 0.8298 | 0.0402 |
| no_language | 0.9046 | 0.8284 | 0.0509 |
| **no_country** | **0.9055** | **0.8417** | **0.0366** |
| no_product | 0.9027 | 0.8415 | 0.0688 |
| no_lang_country | 0.9009 | 0.8376 | 0.0470 |
| no_lang_country_product | 0.8999 | 0.8230 | 0.0396 |

**Висновок:** `country` і `language` є "шумними хабами" — кожен з них з'єднаний із тисячами вузлів `person`, що розмиває embeddings. Видалення як вузлів (з переносом у side features) дало +0.0074 AUC.

---

## Структура репозиторію

```
dissertation_ml_project/
│
├── scripts/
│   ├── train_gat_hetero_v9.py      ← ФІНАЛЬНА МОДЕЛЬ
│   ├── train_gat_hetero_v8.py      — попередня версія
│   ├── train_gat_hetero_v7.py
│   ├── train_gat_hetero_v6.py
│   ├── train_gat_hetero_v5.py
│   ├── train_gat_hetero_v4.py
│   ├── train_gat_hetero_v3.py      — Full Schema 52/52
│   ├── train_gat_hetero_v2.py
│   ├── train_gat_improved.py       — v1
│   ├── train_gat.py                — v0 Baseline
│   └── ablation_node_types.py      — Ablation study
│
├── models/gat/
│   ├── gat_schema_v9_best.pth      ← ФІНАЛЬНИЙ CHECKPOINT
│   ├── gat_schema_v8_best.pth
│   ├── gat_schema_v3_best.pth      — Full Schema (порівняння)
│   ├── gat_best.pth                — Baseline
│   └── ablation_*_best.pth         — Ablation checkpoints
│
├── results/
│   ├── schema_gnn_v9_test_results.json  ← фінальні метрики
│   ├── schema_gnn_v9_epochs.json        ← крива навчання
│   ├── ablation_summary.json            ← ablation зведення
│   ├── schema_gnn_v3_comparison.json    — порівняння v0–v3
│   └── learning_curves.png
│
├── data/processed/                 — CSV train/val/test
├── configs/                        — конфігурації
├── utils/                          — helpers, metrics, EES
├── webapp/                         — вебінтерфейс (React + FastAPI)
├── skillsdb_20.sql                 — схема БД (52 таблиці)
├── TRAINING_LOG.md                 — повний лог експериментів
├── requirements.txt
└── README.md
```

---

## Швидкий старт

```bash
# 1. Клонувати
git clone https://github.com/sergiyscherbakov/dissertation_ml_project.git
cd dissertation_ml_project

# 2. Встановити залежності
pip install -r requirements.txt

# 3. Навчити фінальну модель (v9)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python scripts/train_gat_hetero_v9.py

# Або запустити будь-яку версію для порівняння:
python scripts/train_gat.py               # v0 baseline
python scripts/train_gat_hetero_v3.py     # v3 full schema
```

---

## Вебінтерфейс аналізу датасетів

Папка `webapp/` містить застосунок з фронтендом на React (TypeScript, Vite, Recharts) і бекендом на FastAPI. Користувач завантажує датасет будь-якого формату і будь-якої структури, переглядає його зміст і спостерігає кожен етап обробки наживо.

Запуск у Windows

```
webapp\start.cmd
```

Скрипт встановлює залежності, збирає фронтенд, запускає сервер на http://127.0.0.1:8765 і відкриває сторінку в браузері.

Підтримувані формати

| Група | Формати |
|---|---|
| Таблиці | CSV, TSV, TXT з автоматичним роздільником, XLSX, XLS, ODS (усі аркуші), Parquet, Feather, ORC, SPSS, Stata, SAS |
| Бази даних | SQL-дамп (MySQL, PostgreSQL, SQLite) з усіма таблицями, файл SQLite |
| Вкладені структури | JSON, JSON Lines, YAML, XML, HTML-таблиці. Дерево структури і автоматичне розгортання списків записів у таблиці |
| Архіви | ZIP, TAR, GZIP з розбором кожного файлу |
| Інше | NumPy, зображення, будь-який текст, шістнадцятковий перегляд невідомих файлів |

Етапи конвеєра

| № | Етап | Що показує інтерфейс |
|---|---|---|
| 1 | Розпізнавання і читання | формат, джерело, розмір таблиці |
| 2 | Аудит якості | типи стовпців, пропуски, дублікати |
| 3 | Очищення | вилучені стовпці з причиною (ідентифікатор, ключ сутності, витік цілі), заповнені пропуски |
| 4 | Кодування ознак | метод для кожного стовпця, матриця ознак після масштабування |
| 5 | Показник EES | зіставлення стовпців з ролями формули, множники, розподіл, кореляція з наявним EES |
| 6 | Розбиття вибірки | 70/15/15 зі стратифікацією за класами |
| 7 | Гетерогенний граф | типи вузлів (записи, сутності, значення), типи ребер, k найближчих сусідів |
| 8 | Базові моделі | логістична регресія, випадковий ліс, XGBoost |
| 9 | Тришарова модель HGT | втрати і метрика по епохах, частка уваги за типами ребер на кожному шарі наживо |
| 10 | Аналіз шарів | апріорні ваги зв'язків p_rel, статистика ваг уваги ребер, ворота пропуску, проєкція PCA і роздільність представлень після кожного шару, внесок ознак |
| 11 | Оцінювання | порівняння моделей, ROC-криві, матриця помилок, важливість ознак |
| 12 | Підсумок | таблиця для кожного запису з EES і прогнозом, експорт у CSV |

Без цільового стовпця виконується розвідувальний аналіз (EES, PCA, KMeans). Сторінка «Модель v9» показує результати останньої версії моделі з папки `results/`. Метрики якості (на сторінці моделі, в журналі конвеєра і на графіках) з'являються лише тоді, коли модель відпрацює.

### Реальний датасет вакансій і резюме

`scripts/build_jobs_dataset.py` будує датасет з відкритих вакансій і резюме українських сайтів пошуку роботи (work.ua, robota.ua, djinni.co, dou.ua) і кладе в `data/real/`

| Таблиця | Що містить |
|---|---|
| `pairs.csv` | пари кандидат — вакансія, ознаки обох сторін, ознаки відповідності (збіг навичок, розрив досвіду, рівня, зарплати) і мітка `match_label` |
| `candidates.csv` | кандидати: вік, досвід, стажування, проєкти, освіта, англійська, професійна група, навички |
| `vacancies.csv` | вакансії: рівень, зарплата в гривнях, потрібний досвід, віддалена робота, англійська, професійна група, навички |
| `about.json` | джерела, кількість записів, дата збору |

Мітка відповідності визначається за косинусною близькістю TF-IDF повних текстів резюме і вакансії (верхні 35% пар). Сама близькість у таблицю не потрапляє, тому модель вчиться відновлювати відповідність за структурованими ознаками. Імена, контакти, фото й адреси сторінок у таблиці не потрапляють.

```
python scripts/build_jobs_dataset.py <каталог сирих JSON> data/real
```

### Оцінка кандидата навченою моделлю

Сторінка «Оцінка кандидата» відкривається після завершення конвеєра. Користувач вводить дані одного кандидата (професійна група, навички, досвід, вік, освіта, англійська, стажування, проєкти, зарплата), і модель оцінює його відповідність кожній вакансії датасету. Для обраної вакансії показано, як саме порахована оцінка:

- внески ознак уздовж шляху в кожному дереві (базове значення + сума внесків дорівнює відповіді моделі),
- ознаки пари з формулами і джерелом даних,
- покроковий розрахунок EES з параметрами `configs/config.yaml`.

Набір кандидатів можна завантажити з CSV (є шаблон): для кожного рахуються EES, кількість вакансій з відповідністю від 50% і три найкращі вакансії, результат вивантажується в CSV.

Оцінку виконує модель XGBoost, навчена на тих самих парах (`webapp/export_matcher.py` зберігає дерева в `matcher.json`, обчислення в браузері перевірено на збіг з моделлю до 1e-5). Графова модель HGT потребує всього графу і в браузері не виконується.

### Архітектура моделі на сторінці «Граф і зв'язки»

Тришарова модель HGT показана розгорнутою по шарах: вхідні ознаки кожного типу вузлів, вхідна проєкція, три шари HGT з повідомленнями по кожному типу ребер (товщина — частка уваги на шарі), з'єднання пропуску з воротами α і класифікатор записів.

### Онлайн-версія з входом за логіном і паролем

Хостинг без Python, тому онлайн-версія статична: конвеєр проганяється локально, а всі відповіді API зберігаються в JSON і відтворюються у браузері в реальному часі.

```
webapp\start.cmd                                             # локальний бекенд на 127.0.0.1:8765
python webapp/export_static.py data/real webapp/static_data  # прогін і збереження відповідей
python webapp/export_matcher.py data/real webapp/static_data # модель для оцінки кандидата в браузері
cd webapp/frontend && set VITE_STATIC=1 && npx vite build --outDir dist-static
python webapp/deploy_ees.py webapp/static_data               # FTP_HOST, FTP_USER, FTP_PASS, FTP_ROOT
```

`webapp/hosting/` містить сторінку входу (`login.php`), вихід (`logout.php`) і `gate.php`, який віддає файли застосунку з каталогу `app/` лише після входу. Облікові записи з хешами паролів — у `auth.php`.

Показник EES розраховується за формулою з `utils/helpers.py` і параметрами `configs/config.yaml`. На таблиці `data/processed/tabular/train.csv` розрахований EES має кореляцію 0,971 зі стовпцем `candidate_ees_score`.

---

## Математична модель EES

Experience Equivalence Score — перетворення університетського досвіду у комерційний еквівалент:

```
EES = base_experience^0.8 × endorsement_factor × synergy_score × time_decay × threshold_bonus
```

- `base_experience` — логарифмічне зростання (перші місяці важливіші)
- `endorsement_factor` — експоненціальне насичення (спадна корисність)
- `synergy_score` — поліноміальна взаємодія навичок (Python+Django+PostgreSQL = бонус)
- `time_decay` — експоненціальне згасання старого досвіду
- `threshold_bonus` — сигмоїд для психологічного порогу 2 роки

---

## Гіперпараметри v9

```python
HIDDEN       = 128
HEADS        = 4
NUM_LAYERS   = 3
DROPOUT      = 0.50
EDGE_DROP    = 0.10
FEAT_MASK_P  = 0.25
LABEL_SMOOTH = 0.05
LR           = 1e-4
WEIGHT_DECAY = 2e-3
BATCH_SIZE   = 1024
MAX_EPOCHS   = 300
PATIENCE     = 50
# Optimizer: AdamW
# Scheduler: OneCycleLR(max_lr=LR×5, pct_start=0.1, anneal_strategy='cos')
# Loss: BCEWithLogitsLoss(pos_weight=neg/pos) з label smoothing
```

---

## Цитування

```bibtex
@phdthesis{shcherbakov2026blockchain,
  title     = {Modeling Transparent Interaction Between Education and Business
               in the Digital Economy Based on Blockchain},
  author    = {Shcherbakov, Sergiy},
  year      = {2026},
  school    = {KPI Igor Sikorsky},
  type      = {PhD dissertation}
}
```

---

## Ліцензія

MIT License — see LICENSE file
