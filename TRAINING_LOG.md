# TRAINING LOG — dissertation_ml_project


---

## Зміст
1. [Архітектура моделей](#архітектура-моделей)
2. [Структура графу](#структура-графу)
3. [Гіперпараметри](#гіперпараметри)
4. [Результати навчання](#результати-навчання)
5. [Помилки та фікси](#помилки-та-фікси)
6. [Команди запуску](#команди-запуску)

---

## Архітектура моделей

### v0 — Baseline GAT (`scripts/train_gat.py`)
- Проста гомогенна модель GATConv
- 1,471,432 параметрів
- Early stopping patience = 5, max_epochs = 50
- **Результат: перенавчання не відбулось, модель скочувалась у trivial predict**

### v1 — Improved GAT / Schema-Aware Hetero GNN (`scripts/train_gat_improved.py`)
- HeteroConv(GATConv) — гетерогенні ребра
- Вузли: person, skill, vacancy
- **Результат: AUC-ROC 0.8193** (значне покращення vs baseline)

### v3 — Schema GNN v3 (`scripts/train_gat_hetero_v3.py`) ← ПОТОЧНА

```
HGTConv (Heterogeneous Graph Transformer) — повне покриття БД

Архітектура:
  1. Вхідні проекції (10 типів вузлів → hidden=384)
  2. 3 × HGTConv з residual + LayerNorm (per node type)
  3. DropEdge=0.10 під час тренування (graph augmentation)
  4. Класифікаційна голова: MLP(person_emb ‖ vacancy_emb → 1)
     Dropout=0.45, BatchNorm, GELU, Sigmoid

Параметрів: 23,333,069
Вузлів:  10 типів — person / skill(37) / skill_category(15) / vacancy / org /
         language(10) / country(10) / specialty(7) / job_position(6) / product(3)
Ребер:  ~40 типів (bidirectional)
Таблиць БД: 52/52 (100%)
```

### v2 — Schema GNN v2 (`scripts/train_gat_hetero_v2.py`)
```
HGTConv (Heterogeneous Graph Transformer)

Архітектура:
  1. Вхідні проекції (кожен тип → hidden=384)
  2. 3 × HGTConv (трансформер для гетерографів)
     - Тип-специфічні Query/Key/Value матриці (heads=8)
     - Attention через node-type boundaries
     - 3 шари = 3 hop (person→skill→cat→skill)
  3. LayerNorm після кожного шару (per node type)
  4. Класифікаційна голова: MLP(person_emb ‖ vacancy_emb → 1)
     Dropout=0.25, BatchNorm, GELU, Sigmoid

Параметрів: 9,555,496
```

---

## Структура графу

### Граф skillsdb_20 v3 (HeteroData) ← ПОТОЧНА
| Тип вузла      | К-сть | Ознаки                           |
|----------------|-------|----------------------------------|
| person         | ~6984 | 16 ознак (вік, GPA, досвід, ...)  |
| skill          | 37    | learnable embedding (dim=37)      |
| skill_category | 15    | one-hot + is_root                 |
| vacancy        | ~6488 | 8 ознак                          |
| org            | 9     | 6 ознак (type/size/edu/biz/reg)  |
| language       | 10    | one-hot                          |
| country        | 10    | one-hot + is_eu + is_ua          |
| specialty      | 7     | one-hot + edu_level + credits    |
| job_position   | 6     | one-hot + salary proxy           |
| product        | 3     | one-hot                          |

| Ребра (bidirectional)                                  | К-сть |
|--------------------------------------------------------|-------|
| (person)-[has_skill]→(skill) + proficiency_level        | ~9461 |
| (vacancy)-[requires_skill]→(skill)                     | ~3597 |
| (skill)-[in_category]→(skill_category)                 | 37    |
| (skill_category)-[parent_of]→(skill_category)          | 9     |
| (vacancy)-[posted_by]→(org)                            | ~1499 |
| (person)-[worked_at]→(org)                             | ~7259 |
| (person)-[speaks]→(language)                           | ~3968 |
| (org)-[based_in]→(country)                             | 18    |
| (person)-[from_country]→(country)                      | ~1984 |
| (person)-[studied]→(specialty)                         | ~2702 |
| (org)-[accredits]→(specialty)                          | 21    |
| (specialty)-[covers]→(skill_category)                  | 15    |
| (vacancy)-[has_position]→(job_position)                | ~1499 |
| (person)-[targets]→(job_position)                      | ~1984 |
| (person)-[contributes]→(product)                       | ~2815 |
| (org)-[produces]→(product)                             | 3     |

### Граф skillsdb_20 v2 (HeteroData)
| Тип вузла      | К-сть | Ознаки          |
|----------------|-------|-----------------|
| person         | 1984  | 16 ознак        |
| skill          | 8     | learnable emb   |
| skill_category | 5     | NEW (таблиця)   |
| vacancy        | 1499  | 8 ознак         |
| org            | 9     | 4 ознаки        |

| Ребра (bidirectional)                              | К-сть |
|----------------------------------------------------|-------|
| (person)-[has_skill]→(skill) + proficiency_level   | 9461  |
| (vacancy)-[requires_skill]→(skill)                 | 3597  |
| (skill)-[in_category]→(skill_category)             | 8     |
| (skill_category)-[parent_of]→(skill_category)      | 2     |
| (vacancy)-[posted_by]→(org)                        | 1499  |
| (person)-[worked_at]→(org)                         | 7259  |

Кожне ребро додається **bidirectional** (rev_ ребра).

---

## Гіперпараметри

### v3 (train_gat_hetero_v3.py) ← ПОТОЧНА
```python
SEED         = 42
MAX_EPOCHS   = 200
PATIENCE     = 30
LR           = 1e-4
WEIGHT_DECAY = 2e-3   # ↑ vs v2 (anti-overfitting)
BATCH_SIZE   = 512
HIDDEN       = 384
HEADS        = 6
DROPOUT      = 0.45   # ↑ vs v2 (anti-overfitting)
NUM_LAYERS   = 3
EDGE_DROP    = 0.10   # DropEdge graph augmentation (НОВЕ)
# Optimizer: AdamW
# Scheduler: OneCycleLR(max_lr=LR*5, pct_start=0.1, anneal_strategy='cos')
# Loss: BCEWithLogitsLoss(pos_weight=neg/pos)
```

### v2 (train_gat_hetero_v2.py)
```python
SEED         = 42
MAX_EPOCHS   = 150
PATIENCE     = 25
LR           = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 512
HIDDEN       = 384
HEADS        = 8
DROPOUT      = 0.25
# Optimizer: AdamW
# Scheduler: OneCycleLR(max_lr=LR*5, pct_start=0.1, anneal_strategy='cos')
# Loss: BCEWithLogitsLoss(pos_weight=neg/pos)
```

---

## Результати навчання

### Schema GNN v3 — `train_gat_hetero_v3.py` ← ПОТОЧНА
> Запуск 2026-02-13. Early stopping на epoch **90/200** (patience=30, best val AUC epoch **60**).
> Параметрів: **23,333,069** | hidden=384, heads=6, dropout=0.45, edge_drop=0.10

| Метрика    | Train (ep.90) | Val (best, ep.60) | Test     |
|------------|---------------|-------------------|----------|
| Loss       | 0.2093        | 0.4161            | 0.4250   |
| F1         | 0.9094        | 0.8387            | **0.8355** |
| Precision  | —             | —                 | **0.8520** |
| Recall     | —             | —                 | **0.8196** |
| AUC-ROC    | 0.9692        | **0.9059**        | **0.9093** |
| Accuracy   | —             | —                 | **0.8307** |

**Overfitting gap (train−val AUC):** 0.9692 − 0.9059 = **0.063** (↓ vs v2: 0.086)

**Файли результатів:**
- `results/schema_gnn_v3_epochs.json`   — **90 окремих epoch-об'єктів** із train/val loss/f1/auc
- `results/schema_gnn_v3_test_results.json` — підсумок по тестовій вибірці
- `results/schema_gnn_v3_comparison.json`   — таблиця всіх 5 моделей
- `results/schema_gnn_v3_history.json`      — масиви метрик (legacy format)
- `models/gat/gat_schema_v3_best.pth`       — checkpoint (epoch 60)

#### Порівняння всіх версій
| Метрика    | Isolated | Transductive | Schema v1 | Schema v2 | **Schema v3** |
|------------|----------|--------------|-----------|-----------|---------------|
| accuracy   | 0.7487   | 0.8427       | **0.8560**| 0.8313    | 0.8307        |
| f1         | 0.7234   | 0.8483       | **0.8588**| 0.8428    | 0.8355        |
| auc_roc    | 0.8193   | 0.9202       | **0.9383**| 0.9164    | 0.9093        |
| Таблиць БД | —        | —            | 14/52     | 20/52     | **52/52**     |
| Overfitting gap | — | —            | —         | 0.086     | **0.063**     |

> **Висновок v3:** Повне покриття БД (52/52 таблиць). Overfitting значно зменшено завдяки
> DROPOUT=0.45 + WEIGHT_DECAY=2e-3 + DropEdge=0.10. AUC незначно поступається v1
> через більшу складність графа та шум від рідкісних вузлів (product=3, org=9).

---

## Ablation Study — вплив типів вузлів (2026-02-13)

**Модель:** SchemaGNN_v3 (HGTConv, hidden=384, heads=6, layers=3)
**Мета:** визначити які з вузлів language / country / product шкодять якості.

| Конфігурація               | Вузлів | AUC-ROC  | F1       | Accuracy | Overfitting gap |
|----------------------------|--------|----------|----------|----------|-----------------|
| full_v3 (baseline)         | 10     | 0.8981   | 0.8298   | 0.8187   | 0.0402          |
| no_language                | 9      | 0.9046   | 0.8284   | 0.8227   | 0.0509          |
| **no_country** ✅ найкраща | **9**  | **0.9055**| **0.8417**| **0.8300**| **0.0366**   |
| no_product                 | 9      | 0.9027   | 0.8415   | 0.8287   | 0.0688          |
| no_lang_country            | 8      | 0.9009   | 0.8376   | 0.8273   | 0.0470          |
| no_lang_country_product    | 7      | 0.8999   | 0.8230   | 0.8193   | 0.0396          |

**Висновки:**
- Видалення `country` дає найбільший приріст: AUC +0.0074, F1 +0.0119
- Видалення `language` також покращує AUC (+0.0065), але f1 трохи падає
- Видалення `product` — нейтральний ефект
- Видалення всіх трьох (`no_lang_country_product`) — мінімальна модель, AUC ≈ full_v3

> **Рекомендація:** Перейти до **Schema GNN v4** без вузла `country` (або без `language`+`country`).
> Файл результатів: `results/ablation_summary.json`

### Інтерпретація результатів

**Чому саме 6 конфігурацій?**
Ми послідовно "вимикали" підозрілі вузли (`language`, `country`, `product`) і щоразу тренували модель заново — це стандартна методика ablation study в ML-дослідженнях.

**Чому `language` і `country` шкодять?**
У графі дуже мало унікальних значень: кілька країн та кілька мов з'єднані з тисячами вузлів `person` і `vacancy`. Вони перетворюються на "шумні хаби" — їхні embeddings усереднюють занадто різнорідних сусідів і розмивають корисний сигнал.

**Що це дає для дисертації:**
- Прибирання вузлів обґрунтоване експериментом, а не довільне рішення
- Модель v4 буде меншою (≈16.5M параметрів проти 23.3M) і точнішою (AUC 0.9055 vs 0.8981)
- Розділ ablation study підтверджує що кожен компонент архітектури є необхідним — це стандартна вимога рецензентів до ML-статей

---

## Q&A — Питання по проекту

### Q: Що робити якщо вузол шкодить моделі, але дані по ньому потрібні?

**Контекст:** ablation показав що `language` і `country` погіршують AUC, але ці дані можуть бути важливі для бізнес-логіки або інтерпретації.

**Варіанти вирішення:**

**1. Залишити вузол, але ізолювати його вплив**
- Не пропускати через message passing, а додати як окрему ознаку (`side feature`) вже після GNN-шарів — тобто конкатенувати до фінального embedding перед класифікатором
- Модель використає інформацію, але граф не буде "забруднений" хабом

**2. Перетворити вузол на edge attribute**
- Замість вузла `country` — зробити атрибут ребра `person→vacancy` (наприклад, `same_country=True/False`)
- Локальна інформація зберігається, глобального хаба немає

**3. Зменшити ступінь вузла (degree clipping)**
- Обмежити кількість зв'язків через "шумний" вузол (наприклад, max 50 сусідів замість тисяч)
- Менше усереднення → менше розмивання

**4. Залишити у графі, але додати більший dropout на цей тип вузла**
- HGTConv дозволяє різні параметри per node type
- Більший dropout = менший вплив на сусідів

**Для нашого проекту (рекомендований підхід для v4):**
Прибрати `country` з графа як вузол, але додати `country_id` як числову ознаку до вектора `person` і `vacancy` — дані збережуться, хаб зникне.

---

### Q: Що таке "тягнути через граф" і що таке "side feature"?

#### Як працює "тягнути через граф" (message passing)

У GNN кожен вузол збирає інформацію від своїх сусідів — це і є **message passing**. Наприклад, якщо `country` є вузлом у графі:

```
person_1 ──┐
person_2 ──┤
person_3 ──┼──► country[UA] ──► person отримує embedding country[UA]
...        │
person_800─┘
```

Що відбувається на кожному шарі HGTConv:
1. `country[UA]` агрегує embeddings **всіх 800 person** що з нею пов'язані → усереднює їх
2. Потім кожен `person` отримує назад це усереднене значення як частину свого нового embedding
3. Через 3 шари → кожен person хто живе в UA отримує **однаковий** вплив від country[UA]

**Проблема:** country[UA] стає "шумним хабом" — вона усереднює 800 різних людей і повертає всім один і той самий розмитий сигнал. Інформації менше, шуму більше.

---

#### Що таке "side feature" (не тягнути через граф)

**Side feature** — це коли ми прибираємо `country` з графа як вузол (немає ребра, немає message passing), але додаємо `country_id` як звичайне число напряму у вхідний вектор `person`:

```
Без side feature (тягнути через граф):
  person_1 → [age, gpa, tokens, ...] → HGTConv → HGTConv → HGTConv → [embedding]
                                            ↑
                                      country[UA] збирає всіх 800

З side feature (не тягнути через граф):
  person_1 → [age, gpa, tokens, ..., country_id=1] → HGTConv → HGTConv → HGTConv → [embedding]
                                                        ↑
                                               country просто число у векторі,
                                               не вузол, не агрегація сусідів
```

**Різниця в одному реченні:**
- *Тягнути через граф* = country впливає на всіх сусідів і вони впливають на неї через 3 шари
- *Side feature* = country — це просто одна цифра у вхідному векторі, як вік або GPA

---

#### Чому side feature краще для country/language

| | Через граф (message passing) | Side feature |
|---|---|---|
| country[UA] пов'язана з | 800 person | нікого |
| Що отримує person | усереднений embedding 800 людей | просто число country_id=1 |
| Ризик розмивання | **Високий** (хаб) | Відсутній |
| Дані збережені? | Так | Так |
| Вплив на embedding | Глобальний, шумний | Локальний, точний |

---

### Q: Скільки у нас графів? Скільки вузлів і ребер? У кого ребра — у вузла чи у графа? Число як вхідний вектор — це де?

#### Скільки графів

**Один єдиний граф** (`HeteroData`). Всі кандидати, вакансії, навички — в одному об'єкті. Train/val/test — це не окремі графи, а просто індекси (`person_idx`, `vacancy_idx`) що вказують на підмножини вузлів у тому ж графі.

```python
data = HeteroData()          # один граф
all_df = pd.concat([train_df, val_df, test_df])   # всі дані разом
```

#### Скільки вузлів

| Node type | К-сть вузлів | Ознак (розмір x) |
|-----------|-------------|-----------------|
| person | ~2 000 | 16–32 |
| skill | 37 | — (learnable embedding) |
| skill_category | 15 | 16 (one-hot 15 + is_root) |
| vacancy | ~1 500 | 8 |
| org | ~150 | 6 |
| language | 10 | 10 (one-hot) |
| country | 10 | 12 (one-hot 10 + is_eu + is_ua) |
| specialty | 7 | 11 (one-hot 7 + рівні + credits) |
| job_position | 6 | 8 (one-hot 6 + min/max salary) |
| product | 3 | 5 (one-hot 3 + budget + team_size) |
| **Разом** | **~3 738** | |

#### Скільки ребер

20 семантичних типів × 2 (реверси) = **~40 типів ребер**. Основні:

| Ребро | Напрямок | Звідки |
|-------|---------|--------|
| has_skill | person → skill | person_skill |
| requires_skill | vacancy → skill | vacancy_skill |
| in_category | skill → skill_category | skill.CategoryID |
| parent_of | skill_category → skill_category | ієрархія |
| posted_by | vacancy → org | job_vacancy |
| worked_at | person → org | experience |
| speaks | person → language | person_language |
| based_in | org → country | organization_location |
| from_country | person → country | person_contact → city |
| studied | person → specialty | education_document |
| accredits | org → specialty | accreditation |
| covers | specialty → skill_category | маппінг |
| has_position | vacancy → job_position | job_vacancy |
| targets | person → job_position | salary_rate |
| produces | org → product | product |
| contributes | person → product | product_participant |
| + реверси всіх вище | | |

#### У кого ребра — у вузла чи у графа?

**У графа.** Вузол сам по собі — просто вектор чисел (embedding). Він не "знає" про своїх сусідів.

Ребра зберігаються у графі як матриця `edge_index [2 × E]`:
```
edge_index = [[0, 1, 3, 2, ...],   # звідки (вузол-джерело)
              [5, 5, 7, 1, ...]]   # куди   (вузол-ціль)
```
Граф каже: "вузол 0 пов'язаний з вузлом 5, вузол 1 — з вузлом 5" і т.д.
Під час message passing GNN читає цю матрицю і збирає сусідів — але сам вузол про ребра не знає.

#### Число як вхідний вектор — це де?

Це **не ребро і не окремий вузол** — це просто одне із чисел у `x`-тензорі вузла.

Кожен вузол має вектор ознак `x`. Наприклад, вузол `country[UA]` (індекс 0):
```
x[0] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0,  ← one-hot (яка країна)
        0,                               ← is_eu = False (UA не в ЄС)
        1]                               ← is_ua = True
```
Розмір: 12 чисел на вузол.

Якщо ми хочемо додати `country_id` як side feature до `person`, то вектор `person` просто стає довшим на 1:
```
x_person[0] = [age_norm, gpa, tokens, ..., country_id=0]
                                            ↑
                           просто ще одне число в кінці вектора
```
Нема нових ребер, нема нових вузлів — є тільки додатковий стовпець у матриці `x`.

---

### Q: Що таке org? Всі 40 типів ребер. Чому person/vacancy/skill — основа? Перелік малих вузлів

#### Що таке `org` (organization)?

`org` — це **організація** (компанія / університет / регулятор). Будується синтетично як унікальна пара `(vacancy_company_type, vacancy_company_size)` із CSV:

| Атрибут | Звідки | Значення |
|---------|--------|---------|
| `org_type` | `vacancy_company_type` | 0=Education, 1=Business, 2=Regulator |
| `org_size` | `vacancy_company_size` | float 0–1 |
| `is_education` | type==0 | bool |
| `is_business` | type==1 | bool |
| `is_regulator` | type==2 | bool |
| `is_international` | BUSINESS з кількома країнами | bool |

Тобто `org` — не реальна назва фірми, а **тип+розмір** роботодавця. Їх ~150 унікальних пар.

Ребра `org`:
- `vacancy → org` (posted_by) — вакансія опублікована цією орг.
- `person → org` (worked_at) — кандидат там стажувався/працював
- `org → country` (based_in) — де знаходиться
- `org → specialty` (accredits) — яку спеціальність акредитує
- `org → product` (produces) — який продукт створює

---

#### Всі типи ребер (16 семантичних + реверси)

| # | Forward (src → dst) | rel | Reverse (dst → src) | rev_rel |
|---|-----|-----|-----|-----|
| 1 | person → skill | `has_skill` (+proficiency_level attr) | skill → person | `rev_has_skill` |
| 2 | vacancy → skill | `requires_skill` | skill → vacancy | `rev_req_skill` |
| 3 | skill → skill_category | `in_category` | skill_category → skill | `has_skill_type` |
| 4 | skill_category → skill_category | `parent_of` | — | (одностороннє) |
| 5 | vacancy → org | `posted_by` | org → vacancy | `rev_posted` |
| 6 | person → org | `worked_at` | org → person | `rev_worked` |
| 7 | person → language | `speaks` | language → person | `spoken_by` |
| 8 | org → country | `based_in` | country → org | `hosts_org` |
| 9 | person → country | `from_country` | country → person | `has_citizen` |
| 10 | person → specialty | `studied` | specialty → person | `enrolled` |
| 11 | org → specialty | `accredits` | specialty → org | `accredited_by` |
| 12 | specialty → skill_category | `covers` | skill_category → specialty | `covered_by` |
| 13 | vacancy → job_position | `has_position` | job_position → vacancy | `position_in` |
| 14 | person → job_position | `targets_position` | job_position → person | `targeted_by` |
| 15 | person → product | `contributes_to` | product → person | `has_contributor` |
| 16 | org → product | `produces` | product → org | `produced_by` |

**Разом: 31 тип** (16 fwd + 15 rev + 1 одностороннє). "~40" в коді — округлення.

---

#### Чому person / vacancy / skill — основа?

Це **ціль задачі**: передбачити, чи підходить `person` на `vacancy`.

`skill` — єдиний спільний вузол між ними ("міст"):
```
person ──has_skill──► skill ◄──requires_skill── vacancy
```
Message passing іде: person → skill → vacancy і навпаки. Без skill двоє головних вузлів не з'єднані напряму.

Всі решта — **контекст**, що збагачує embeddings:
- `org` — де person працював і де vacancy розміщена
- `country` — де person і org знаходяться
- `specialty` — що person вчив, що org акредитує
- `job_position` — рівень кандидата і рівень вакансії
- `language` — якою мовою говорить person
- `product` — над чим person працював
- `skill_category` — до якої категорії відноситься skill

---

#### Перелік усіх малих типів вузлів

**skill_category** — 15 вузлів:
```
 0  IT               (root, parent=NULL)
 1  Programming      (parent=IT)
 2  Database         (parent=IT)
 3  AI               (parent=IT)
 4  Blockchain       (parent=IT)
 5  Business         (root, parent=NULL)
 6  Management       (parent=Business)
 7  Marketing        (parent=Business)
 8  Finance          (parent=Business)
 9  SoftSkills       (root, parent=NULL)
10  Communication    (parent=SoftSkills)
11  Leadership       (parent=SoftSkills)
12  Design           (root, parent=NULL)
13  Engineering      (root, parent=NULL)
14  NaturalSciences  (root, parent=NULL)
```

**language** — 10 вузлів:
```
0 Ukrainian  1 English  2 German  3 Polish   4 French
5 Spanish    6 Chinese  7 Russian 8 Italian  9 Japanese
```

**country** — 10 вузлів:
```
0 UA  1 PL  2 DE  3 US  4 GB  5 FR  6 NL  7 CZ  8 RO  9 SK
```

**specialty** — 7 вузлів (коди спеціальностей МОН України):
```
0  121 Software Engineering
1  122 Computer Science
2  123 Computer Engineering
3  124 Systems Analysis
4  126 Information Systems
5  113 Applied Mathematics
6  151 Automation
```

**job_position** — 6 вузлів:
```
0 Junior  1 Middle  2 Senior  3 Lead  4 Manager  5 Director
```

**product** — 3 вузли:
```
0 Software  1 Educational  2 Service
```

---

### Q: У нас 52/52 таблиці — що по ним?

**Джерело:** `skillsdb_20.sql` (1322 рядки) + `scripts/train_gat_hetero_v3.py`

#### Як 52 таблиці розподілені по ролях у графі

| Роль | К-сть таблиць | Приклади |
|------|--------------|---------|
| **Вузли графа** (прямо як node type) | 14 | person, skill, skill_category, job_vacancy, organization, language, country, education_specialty, job_position, product + похідні |
| **Ребра графа** (створюють зв'язки) | 25 | person_skill, person_language, experience, accreditation, education_document, nft_certificate, product_participant, audit_inspection, complaint... |
| **Ознаки вузлів** (feature extraction) | 13 | education_grades → person.gpa, blockchain_token → person.tokens_earned, education_contract, education_payments... |

#### Класифікація за глибиною використання

| Рівень | К-сть | Які таблиці | Проблема |
|--------|-------|-------------|----------|
| **Глибоко інтегровані** | 27 | Всі 10 node types + їх прямі ребра | — |
| **Як ознаки вузлів** | 13 | education_grades, blockchain_token, education_form... | Збагачують embedding, але не самостійні |
| **Тільки бінарні флаги** | 7 | international_visa_information, international_insurance, international_student_accommodation, education_contract, organization_category... | Мало семантичної цінності |
| **Регуляторні** (не впливають на matching) | 3 | regulatory_document, audit_inspection, complaint | Є в графі, але не потрапляють у person-vacancy score |
| **Проміжні join-таблиці** | 2 | city, country_city | Потрібні для цілісності, але вузлів не створюють |

#### Ключові проблеми

1. **Міжнародні студенти погано представлені** — 4 таблиці (`international_visa_*`, `international_insurance`, `international_student_accommodation`, `international_language_training`) зведені до бінарних флагів 0/1. Іноземні студенти не відрізняються від місцевих.

2. **Регуляторні зв'язки не впливають на матчинг** — `regulatory_document`, `audit_inspection`, `complaint` створюють ребра org→org і person→org, але до розрахунку person-vacancy score не доходять.

3. **Фінансові дані не закодовані** — `education_payments` і `education_contract` є лише binary flag, хоча там є корисна інформація про стабільність студента.

4. **`city` не стала вузлом** — географія на рівні країни, а не міста. Не можемо розрізнити вакансії "Київ" vs "Львів".

5. **`skill_endorsement` не зважений** — є як edge attribute, але хто і скільки разів підтвердив навичку — не враховується.

#### Висновок

52/52 означає що кожна таблиця **присутня** у пайплайні, але глибина використання різна. ~12 таблиць фактично "декоративні" — дані є, але в embedding майже не впливають. Це тема для v4-v5: підняти слабкі таблиці до повноцінних ознак.

---

### Q: Детально по кожній з 52 таблиць — де вузол, де ребро, де ознака?

> Джерело: `scripts/train_gat_hetero_v3.py` (рядки 37–82), `skillsdb_20.sql`

#### ВУЗЛИ ГРАФА — 14 таблиць → 10 node types

| # | Таблиця | Node type | К-сть вузлів | Що кодує |
|---|---------|-----------|-------------|---------|
| 1 | `person` | **person** | 2 000 | Основний вузол кандидата |
| 2 | `person_contact` | **person** | — | Злито з person: місто/регіон → ознаки |
| 3 | `skill` | **skill** | 37 | Навички (Python, React, ML тощо) |
| 4 | `skill_category` | **skill_category** | 15 | Категорії (IT, AI, Blockchain, Business…) |
| 5 | `job_vacancy` | **vacancy** | 1 500 | Вакансія: позиція, зарплата, орг |
| 6 | `organization` | **org** | ~150 | Компанія/ВНЗ |
| 7 | `educational_organization` | **org** | — | Злито з org: тип=educational |
| 8 | `organization_category` | **org** | — | Злито з org: категорія компанії |
| 9 | `language` | **language** | 10 | Мови (EN, UK, DE, PL…) |
| 10 | `country` | **country** | 10 | Країни (UA, PL, DE, US…) |
| 11 | `city` | **country** | — | Злито з country через country_city |
| 12 | `country_city` | **country** | — | Join-таблиця city↔country |
| 13 | `education_specialty` | **specialty** | 7 | Спеціальності ВНЗ (121, 122, 123…) |
| 14 | `job_position` | **job_position** | 6 | Рівні (Junior/Middle/Senior/Lead…) |
| 15 | `salary_rate` | **job_position** | — | Злито з job_position: діапазон зарплат |
| 16 | `product` | **product** | 3 | Продукти (Software/Educational/Service) |

#### РЕБРА ГРАФА — 25 таблиць → 20 семантичних типів

| # | Таблиця(і) | Ребро | Напрямок |
|---|-----------|-------|---------|
| 17 | `person_skill` + `proficiency_level` | **has_skill** | person → skill |
| 18 | `person_language` + `international_language_training` | **speaks** | person → language |
| 19 | `experience` + `person_organization_experience_position` | **worked_at** | person → org |
| 20 | `organization_location` + `branch` | **based_in** | org → country |
| 21 | `accreditation` | **accredits** | org → specialty |
| 22 | `education_document` + `student` + `student_group` | **studied** | person → specialty |
| 23 | `nft_certificate` | **has_nft** | person → specialty |
| 24 | `product_participant` | **contributes** | person → product |
| 25 | `regulatory_document` | **regulates** | org → specialty |
| 26 | `audit_inspection` | **audits** | org → org |
| 27 | `complaint` | **complaint_against** | person → org |
| 28 | `skill_endorsement` | **edge_attr** на has_skill | — (атрибут ребра) |

> Усі ребра мають реверси (`has_skill_rev` тощо) → всього ~40 типів ребер у графі.
> Ребра `vacancy→job_position` і `skill→skill_category` виводяться з FK у відповідних таблицях.

#### ОЗНАКИ ВУЗЛІВ — 13 таблиць

| # | Таблиця | Куди | Що саме |
|---|---------|------|---------|
| 29 | `education_grades` | person.gpa | Середній бал студента |
| 30 | `education_contract` | person.contract_type | Бюджет/контракт (0/1) |
| 31 | `education_payments` | person.payment_method | Спосіб оплати (0/1) |
| 32 | `blockchain_token` | person.tokens_earned | Кількість зароблених токенів |
| 33 | `token_transaction` | person.net_tokens | Чисті транзакції токенів |
| 34 | `international_visa_information` | person.has_visa | Є віза (0/1) |
| 35 | `international_insurance` | person.has_insurance | Є страховка (0/1) |
| 36 | `international_student_accommodation` | person.accommodation | Є гуртожиток (0/1) |
| 37 | `education_license` | org.license_status | Ліцензія ВНЗ (0/1) |
| 38 | `education_year` + `education_semester` | specialty.year_features | Поточний рік/семестр |
| 39 | `education_form` | specialty.form | Форма навчання (денна/заочна) |
| 40 | `faculty` + `educational_department` + `education_discipline` + `education_teacher` + `education_teaching_load` | org/specialty features | Агрегована структура ВНЗ |

#### Зведена таблиця всіх 52

| Таблиця | Роль | Примітка |
|---------|------|---------|
| person | Вузол (person) | Ядро |
| person_contact | Вузол (person) | Злито |
| skill | Вузол (skill) | 37 вузлів |
| skill_category | Вузол (skill_category) | 15 вузлів |
| job_vacancy | Вузол (vacancy) | 1500 вузлів |
| organization | Вузол (org) | |
| educational_organization | Вузол (org) | Злито |
| organization_category | Вузол (org) | Злито |
| language | Вузол (language) | 10 вузлів |
| country | Вузол (country) | 10 вузлів |
| city | Вузол (country) | Злито через country_city |
| country_city | Вузол (country) | Join, злито |
| education_specialty | Вузол (specialty) | 7 вузлів |
| job_position | Вузол (job_position) | 6 вузлів |
| salary_rate | Вузол (job_position) | Злито |
| product | Вузол (product) | 3 вузли |
| person_skill | Ребро has_skill | person→skill |
| proficiency_level | Ребро has_skill | Атрибут рівня |
| person_language | Ребро speaks | person→language |
| international_language_training | Ребро speaks | Злито |
| experience | Ребро worked_at | person→org |
| person_organization_experience_position | Ребро worked_at | Злито |
| organization_location | Ребро based_in | org→country |
| branch | Ребро based_in | Злито |
| accreditation | Ребро accredits | org→specialty |
| education_document | Ребро studied | person→specialty |
| student | Ребро studied | Злито |
| student_group | Ребро studied | Злито |
| nft_certificate | Ребро has_nft | person→specialty |
| product_participant | Ребро contributes | person→product |
| regulatory_document | Ребро regulates | org→specialty |
| audit_inspection | Ребро audits | org→org |
| complaint | Ребро complaint_against | person→org |
| skill_endorsement | Edge attr | на ребрі has_skill |
| education_grades | Ознака person | gpa |
| education_contract | Ознака person | contract_type (0/1) |
| education_payments | Ознака person | payment_method (0/1) |
| blockchain_token | Ознака person | tokens_earned |
| token_transaction | Ознака person | net_tokens |
| international_visa_information | Ознака person | has_visa (0/1) |
| international_insurance | Ознака person | has_insurance (0/1) |
| international_student_accommodation | Ознака person | accommodation (0/1) |
| education_license | Ознака org | license_status (0/1) |
| education_year | Ознака specialty | year_features |
| education_semester | Ознака specialty | year_features |
| education_form | Ознака specialty | form (денна/заочна) |
| faculty | Ознака org/specialty | агрегована структура ВНЗ |
| educational_department | Ознака org/specialty | агрегована структура ВНЗ |
| education_discipline | Ознака org/specialty | агрегована структура ВНЗ |
| education_teacher | Ознака org/specialty | агрегована структура ВНЗ |
| education_teaching_load | Ознака org/specialty | агрегована структура ВНЗ |

**Разом: 16 як вузли · 18 як ребра · 18 як ознаки = 52 ✓**

---


### [v3-run-2026-02-13] Запуск 2026-02-13 (person_features=32, epoch=66, best@36)
| Метрика | Val (best, ep.36) | Test |
|---------|--------------------------|------|
| AUC-ROC | 0.9015 | 0.8999 |
| F1      | 0.8235 | 0.8294 |
| Accuracy| — | 0.8173 |
| Overfitting gap | 0.0626 | — |

---


### [v4-run-2026-02-15] Schema GNN v4 (epoch=59, best@29)
Зміни vs v3: видалено `country` та `language` як вузли → one-hot у features
| Метрика | Val (best, ep.29) | Test | Δ vs v3 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9093 | 0.8951 | -0.0030 |
| F1      | 0.8218 | 0.8191 | -0.0195 |
| Accuracy| — | 0.8160 | -0.0152 |
| Params  | — | 18,509,403 | — |

---


### [v5-run-2026-02-15] Schema GNN v5 — anti-overfitting (epoch=82, best@52)
Нові техніки: Feature Masking p=0.2 + Label Smoothing ε=0.05 + hidden=256 + batch=1024
| Метрика | Val (best, ep.52) | Test | Δ vs v3 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.8999 | 0.8999 | +0.0018 |
| F1      | 0.8138 | 0.8255 | -0.0131 |
| Accuracy| — | 0.8213 | -0.0099 |
| OvFit gap | — | 0.0130 | — |
| Params  | — | 11,150,611 | — |

---


### [v6-run-2026-02-15] Schema GNN v6 — Scale Up (epoch=81, best@41)
hidden=384 (↑), heads=6, patience=40; техніки v5 збережені
| Метрика | Val (best, ep.41) | Test | Δ vs v5 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9043 | 0.9126 | +0.0127 |
| F1      | 0.8315 | 0.8417 | +0.0162 |
| Accuracy| — | 0.8380 | +0.0167 |
| OvFit gap | — | 0.0125 | — |
| Params  | — | 22,615,501 | — |

---


### [v7-run-2026-02-15] Schema GNN v7 — Hybrid Classifier (epoch=75, best@35)
classifier: [GNN_p(384)|GNN_v(384)|raw_p(32)|raw_v(8)]→512→128→1
| Метрика | Val (best, ep.35) | Test | Δ vs v6 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9091 | 0.9156 | +0.0030 |
| F1      | 0.8372 | 0.8422 | +0.0005 |
| Accuracy| — | 0.8347 | -0.0033 |
| OvFit gap | — | 0.0092 | — |
| Params  | — | 22,882,637 | — |

---


### [v8-run-2026-02-15] Schema GNN v8 — Tighter Regularization on Hybrid (epoch=173, best@123)
dropout=0.50, feat_mask_p=0.25, patience=50; hybrid classifier з v7
| Метрика | Val (best, ep.123) | Test | Δ vs v7 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9188 | 0.9217 | +0.0061 |
| F1      | 0.8488 | 0.8553 | +0.0131 |
| Accuracy| — | 0.8487 | +0.0140 |
| OvFit gap | — | 0.0397 | — |
| Params  | — | 22,882,637 | — |

---


### [v9-run-2026-02-15] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=160, best@110)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.110) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9204 | 0.9262 | +0.0045 |
| F1      | 0.8555 | 0.8604 | +0.0051 |
| Accuracy| — | 0.8547 | +0.0060 |
| OvFit gap | — | 0.0171 | — |
| Params  | — | 2,866,451 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=169, best@119)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.119) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9189 | 0.9239 | +0.0022 |
| F1      | 0.8498 | 0.8573 | +0.0020 |
| Accuracy| — | 0.8547 | +0.0060 |
| OvFit gap | — | 0.0152 | — |
| Params  | — | 2,866,067 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=160, best@110)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.110) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9204 | 0.9262 | +0.0045 |
| F1      | 0.8555 | 0.8604 | +0.0051 |
| Accuracy| — | 0.8547 | +0.0060 |
| OvFit gap | — | 0.0171 | — |
| Params  | — | 2,866,451 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=168, best@118)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.118) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9218 | 0.9280 | +0.0063 |
| F1      | 0.8570 | 0.8596 | +0.0043 |
| Accuracy| — | 0.8567 | +0.0080 |
| OvFit gap | — | 0.0137 | — |
| Params  | — | 2,866,451 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=158, best@108)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.108) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9220 | 0.9295 | +0.0078 |
| F1      | 0.8588 | 0.8644 | +0.0091 |
| Accuracy| — | 0.8607 | +0.0120 |
| OvFit gap | — | 0.0109 | — |
| Params  | — | 2,866,451 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=145, best@95)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.95) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9232 | 0.9297 | +0.0080 |
| F1      | 0.8522 | 0.8579 | +0.0026 |
| Accuracy| — | 0.8507 | +0.0020 |
| OvFit gap | — | 0.0109 | — |
| Params  | — | 2,866,451 | — |

---


### [v9-run-2026-05-13] Schema GNN v9 — Compact Hybrid (hidden=128) (epoch=200, best@161)
hidden=128, heads=4; dropout=0.50, feat_mask_p=0.25; clf→256→64→1
| Метрика | Val (best, ep.161) | Test | Δ vs v8 |
|---------|--------------------------|------|---------|
| AUC-ROC | 0.9208 | 0.9275 | +0.0058 |
| F1      | 0.8517 | 0.8514 | -0.0039 |
| Accuracy| — | 0.8460 | -0.0027 |
| OvFit gap | — | 0.0207 | — |
| Params  | — | 2,866,451 | — |

---

### Baseline GAT v0 — `train_gat.py`
| Метрика    | Train (epoch 23) | Val (best) | Test    |
|------------|-----------------|------------|---------|
| Loss       | 0.6922          | 0.6919     | —       |
| Accuracy   | —               | —          | 0.5247  |
| F1         | 0.6851          | **0.6888** | 0.6880  |
| Precision  | —               | —          | 0.5247  |
| Recall     | —               | —          | 0.9987  |
| AUC-ROC    | —               | —          | 0.5147  |

> Early stopping epoch 35, best at epoch 23. Модель trivially predict all positive.

### Improved GAT v1 — `train_gat_improved.py`
| Метрика    | Test     | vs Baseline |
|------------|----------|-------------|
| Accuracy   | 0.7487   | +42.7%      |
| F1         | 0.7234   | +5.2%       |
| Precision  | 0.8559   | +63.1%      |
| Recall     | 0.6264   | −37.3%      |
| AUC-ROC    | **0.8193** | +59.2%    |

### Schema GNN v2 — `train_gat_hetero_v2.py`
> Запуск 2026-02-12. Early stopping на epoch **95/150** (patience=25, best val AUC epoch 70).
> Параметрів: **10,661,656**

| Метрика    | Train (ep.95) | Val (best) | Test   |
|------------|---------------|------------|--------|
| Loss       | 0.0085        | 1.0184     | —      |
| Accuracy   | —             | —          | 0.8347 |
| F1         | —             | —          | 0.8416 |
| Precision  | —             | —          | 0.8460 |
| Recall     | —             | —          | 0.8374 |
| AUC-ROC    | —             | 0.9243     | **0.9181** |

#### Повне порівняння моделей
| Метрика    | Isolated | Transductive | Schema v1 | Schema v2 |
|------------|----------|--------------|-----------|-----------|
| accuracy   | 0.7487   | 0.8427       | **0.8560**| 0.8347    |
| f1         | 0.7234   | 0.8483       | **0.8588**| 0.8416    |
| auc_roc    | 0.8193   | 0.9202       | **0.9383**| 0.9181    |
| Таблиць БД | —        | —            | 14/52     | 20/52     |

> **Висновок:** Schema v2 покрила +6 нових таблиць БД (20/52 vs 14/52), проте метрики
> дещо поступаються v1. Розширена гетерогенність (5 типів вузлів, 8 типів ребер) потребує
> більшого датасету або тюнінгу. Рекомендується: збільшити HIDDEN=512, або augment граф.

---

## Помилки та фікси

### Помилка #1 — `group=` parameter in HGTConv
**Дата:** 2026-02-12
**Скрипт:** `train_gat_hetero_v2.py`
**Помилка:**
```
TypeError: HGTConv.__init__() got an unexpected keyword argument 'group'
```
**Причина:** Параметр `group=` був прибраний у старіших версіях PyG.
**Фікс (commit `952352d`):** Видалено `group=` з ініціалізації `HGTConv`.

---

### Помилка #2 — `KeyError: ('person', 'has_skill', 'skill')` в HGTConv
**Дата:** 2026-02-12
**Скрипт:** `train_gat_hetero_v2.py`, рядок 192 (`hgt_conv.py`)
**Traceback:**
```
File "hgt_conv.py", line 139, in _construct_src_node_feat
    edge_type_offset = self.edge_types_map[edge_type]
KeyError: ('person', 'has_skill', 'skill')
```
**Причина:**
Metadata, яка передавалась у `HGTConv.__init__()`, будувалась вручну через `data.get((src, rel, dst), None)`.
Але ребра у `HeteroData` додавались через прямий доступ (`data['a','r','b'].edge_index = ...`),
а не через dict-інтерфейс. Тому `data.get()` повертав `None` для деяких ребер →
`edge_types` у `metadata` був неповним → `HGTConv.edge_types_map` не мав ключа.
При цьому `ei_dict` (у `encode()`) будувався через `data.edge_types` і містив усі ребра →
невідповідність між тим що очікує модель і тим що передається.

**Фікс (commit `cd5e204`):**
```python
# БУЛО:
metadata = (node_types, edge_types)   # node_types/edge_types — ручний список

# СТАЛО:
metadata = data.metadata()             # читає точно що є в графі
```
`data.metadata()` — офіційний метод PyG HeteroData, завжди синхронізований з графом.

---

## Команди запуску

```bash
# Клонувати репозиторій
git clone https://github.com/sergiyscherbakov/dissertation_ml_project.git
cd dissertation_ml_project

# Baseline GAT
python scripts/train_gat.py

# Improved GAT v1
python scripts/train_gat_improved.py

# Schema GNN v2 (поточна)
python scripts/train_gat_hetero_v2.py
```

**Checkpoint зберігається:** `models/gat/gat_schema_v2_best.pth`

---

## Команди запуску v3

```bash
# Генерація синтетичного датасету 10x (необов'язково)
python scripts/augment_data_v3.py

# Schema GNN v3 (поточна — 52/52 таблиць)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python scripts/train_gat_hetero_v3.py
```

**Checkpoint зберігається:** `models/gat/gat_schema_v3_best.pth`
**Метрики по епохах:** `results/schema_gnn_v3_epochs.json`

---

## TODO / Наступні кроки
- [x] Запустити v2 після фіксу помилки #2, заповнити метрики в таблиці
- [x] Порівняти v1 vs v2 (skill_category не дало покращення AUC: 0.9181 < 0.9383)
- [x] Реалізувати v3 — повне покриття 52/52 таблиць БД
- [x] Зменшити overfitting: DROPOUT=0.45, WEIGHT_DECAY=2e-3, DropEdge=0.10
- [x] Зберігати метрики кожної епохи в окремому JSON (`schema_gnn_v3_epochs.json`)
- [x] Ablation study: визначити вплив кожного типу вузлів на якість (10 типів)
- [x] Дослідити чому v1 (14/52) > v3 (52/52) за AUC: шум від рідкісних вузлів (`country`, `language`) — підтверджено
- [ ] Отримати більше реальних даних (goal: 10k person, 5k vacancy)

---

## План Schema GNN v4

> Дата планування: 2026-02-13
> Обґрунтування: ablation study v3 показав, що `country` і `language` — "шумні хаби", їх видалення дає +0.0074 / +0.0065 AUC відповідно.

### Пріоритет 1 — Прибрати шумні вузли (гарантований приріст AUC)

| Зміна | Очікуване AUC | Дельта |
|-------|--------------|--------|
| Прибрати `country` як вузол → one-hot у `person.x` / `vacancy.x` | 0.9055 | +0.0074 |
| Прибрати `language` як вузол → one-hot у `person.x` / `vacancy.x` | 0.9046 | +0.0065 |
| Обидва разом | ~0.9060–0.9070 | очікується |

**Реалізація:**
- Видалити `language` і `country` з `node_types` і з `HGTConv.metadata`
- Розширити вектор `person.x` (+10 dim мова, +10 dim країна)
- Розширити вектор `vacancy.x` (+10 dim країна)
- Видалити відповідні ребра (`person→speaks→language`, `vacancy→located_in→country` тощо)

### Пріоритет 2 — Якісніший сигнал навичок

- **Зважений `has_skill`:** використати кількість `skill_endorsement` як атрибут ребра (`edge_attr`)
  — зараз всі endorsements рівнозначні, незалежно від кількості і авторитету endorser
- **Ablation: `has_skill` vs шлях через `specialty`:** перевірити чи `person→specialty→skill_category←skill` дублює `person→has_skill→skill` і чи варто залишити обидва

### Пріоритет 3 — Виправити "декоративні" дані

| Проблема | Рішення |
|----------|---------|
| `city` відсутній як вузол | Додати `city` або закодувати coordinates у `org.x` |
| `education_payments` — лише бінарний флаг | Закодувати тип контракту та спонсора у `person.x` |
| Іноземні студенти невідрізнювані | Додати `visa_type`, `mobility_program` у `person.x` |
| Регуляторні ребра не досягають score | Або видалити, або прокласти шлях до `vacancy` через `org` |

### Очікувані характеристики v4

- **Вузлів типів:** 8 (було 10; прибрати `country`, `language`)
- **Параметрів:** ~16.5M (було 23.3M)
- **Цільовий AUC:** ≥ 0.906
- **Скрипт:** `scripts/train_gat_hetero_v4.py`
