# Quick Start Guide

Повна інструкція для запуску проекту на Windows.

## Передумови

- Python 3.8+ встановлений
- Git встановлений (опціонально)

## Крок 1: Відкрити термінал

**Windows Command Prompt:**
```
Win + R → cmd → Enter
```

**Windows PowerShell:**
```
Win + R → powershell → Enter
```

## Крок 2: Перейти в папку проекту

```cmd
cd шлях\до\dissertation_ml_project
```

Наприклад:
```cmd
cd C:\Users\Sergiy\Documents\dissertation_ml_project
```

## Крок 3: Створити віртуальне середовище

```cmd
python -m venv venv
```

## Крок 4: Активувати віртуальне середовище

**Command Prompt:**
```cmd
venv\Scripts\activate
```

**PowerShell:**
```powershell
venv\Scripts\Activate.ps1
```

Ви побачите `(venv)` перед вашим prompt.

## Крок 5: Встановити залежності

```cmd
pip install --upgrade pip
pip install -r requirements.txt
```

⏱️ Це займе ~5-10 хвилин

## Крок 6: Згенерувати датасет

```cmd
python scripts\generate_synthetic.py
```

⏱️ ~1-2 хвилини

**Результат:**
- `data/processed/tabular/train.csv` (7000 зразків)
- `data/processed/tabular/validation.csv` (1500 зразків)
- `data/processed/tabular/test.csv` (1500 зразків)

## Крок 7: Навчити GAT модель

```cmd
python scripts\train_gat.py
```

⏱️ З GPU: ~10-20 хвилин | Без GPU: ~30-60 хвилин

**Результат:**
- `models/gat/gat_best.pth` - найкраща модель
- `models/gat/gat_final.pth` - фінальна модель
- `results/training_history.json` - історія навчання
- `results/learning_curves.png` - графіки навчання
- `results/test_results.json` - результати на тестовій вибірці

## Крок 8: Навчити базові моделі

```cmd
python scripts\train_baseline.py
```

⏱️ З GPU: ~20-30 хвилин | Без GPU: ~40-60 хвилин

**Результат:**
- `models/baseline/xgboost_model.json` - XGBoost
- `models/baseline/feedforward_best.pth` - Feedforward NN
- `models/baseline/gcn_best.pth` - GCN
- `results/*_results.json` - результати кожної моделі

## Крок 9: Порівняти всі моделі

```cmd
python scripts\evaluate.py
```

⏱️ ~5-10 хвилин

**Результат:**
- `results/model_comparison.csv` - таблиця порівняння
- `results/model_comparison.png` - графіки порівняння
- `results/evaluation_results.json` - детальні результати

---

## Повний конвеєр (все разом)

```cmd
# 1. Активувати venv
venv\Scripts\activate

# 2. Згенерувати дані
python scripts\generate_synthetic.py

# 3. Навчити GAT
python scripts\train_gat.py

# 4. Навчити базові моделі
python scripts\train_baseline.py

# 5. Порівняти всі моделі
python scripts\evaluate.py

# 6. Відкрити результати
start results\model_comparison.png
```

---

## Структура результатів

```
results/
├── training_history.json          # Історія навчання GAT
├── learning_curves.png            # Графіки навчання GAT
├── test_results.json              # Результати GAT на тесті
├── xgboost_results.json           # Результати XGBoost
├── feedforward_results.json       # Результати Feedforward NN
├── gcn_results.json               # Результати GCN
├── baseline_summary.json          # Зведення базових моделей
├── model_comparison.csv           # Порівняльна таблиця
├── model_comparison.png           # Графіки порівняння
└── evaluation_results.json        # Всі результати
```

---

## Що робити якщо виникла помилка?

### Помилка: `pip` не розпізнається

**Рішення:**
```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Помилка: CUDA out of memory

**Рішення:** Зменшити batch_size в `configs/config.yaml`:
```yaml
training:
  batch_size: 16  # замість 32
```

### Помилка: Файл не знайдено

**Рішення:** Переконайтеся, що ви в правильній папці:
```cmd
dir  # Повинні бачити scripts/, models/, data/
```

---

## Очікувані результати

### GAT модель:
- Accuracy: ~0.75-0.85
- F1 Score: ~0.70-0.80
- AUC-ROC: ~0.80-0.90

### Базові моделі:
- XGBoost: F1 ~0.65-0.75
- Feedforward NN: F1 ~0.60-0.70
- GCN: F1 ~0.68-0.78

**GAT повинен перевершити всі базові моделі!**

---

## Jupyter Notebook (опціонально)

Для аналізу даних та експериментів:

```cmd
pip install jupyter
jupyter lab
```

Створіть новий notebook та завантажте дані:

```python
import pandas as pd

# Завантажити дані
train = pd.read_csv('data/processed/tabular/train.csv')

# Переглянути
print(train.head())
print(train.describe())
```

---

## Контакти

Автор: Sergiy Scherbakov
Email: sergiyscherbakov@ukr.net

---

Успіхів! 🚀
