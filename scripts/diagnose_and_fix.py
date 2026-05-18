#!/usr/bin/env python3
"""
Діагностика та виправлення проблем навчання GAT-моделі.
Аналізує поточний стан та запускає виправлений baseline.

Автор: Sergiy Scherbakov
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ─────────────────────────────────────────
# 1. АНАЛІЗ ПОТОЧНОГО СТАНУ
# ─────────────────────────────────────────

def analyze_training_history():
    history_path = PROJECT_ROOT / "results" / "training_history.json"
    test_path    = PROJECT_ROOT / "results" / "test_results.json"

    with open(history_path) as f:
        hist = json.load(f)
    with open(test_path) as f:
        test = json.load(f)

    epochs     = len(hist["train_loss"])
    best_epoch = int(np.argmax(hist["val_f1"])) + 1
    best_val   = max(hist["val_f1"])
    last_loss  = hist["train_loss"][-1]
    ln2        = 0.6931

    print("=" * 60)
    print("  АНАЛІЗ РЕЗУЛЬТАТІВ НАВЧАННЯ")
    print("=" * 60)
    print(f"\n  Кількість епох:        {epochs}")
    print(f"  Краща епоха (val_F1):  {best_epoch}")
    print(f"  Краща val_F1:          {best_val:.4f}")
    print(f"  Остання train_loss:    {last_loss:.4f}")
    print(f"  ln(2) (рандом):        {ln2:.4f}")

    print("\n  TEST RESULTS:")
    for k, v in test.items():
        mark = ""
        if k == "auc_roc" and v < 0.55:
            mark = "  ← КРИТИЧНО: майже рандом!"
        if k == "recall" and v > 0.99:
            mark = "  ← КРИТИЧНО: модель передбачає все як 1"
        print(f"    {k:12s}: {v:.4f}{mark}")

    print("\n" + "=" * 60)
    print("  ДІАГНОЗ")
    print("=" * 60)

    problems = []

    if test["auc_roc"] < 0.55:
        problems.append("AUC-ROC < 0.55 — модель не розрізняє класи (рандом)")
    if test["recall"] > 0.99:
        problems.append("Recall ≈ 1.0 — модель передбачає ВСЕ як позитивний клас")
    if abs(last_loss - ln2) < 0.01:
        problems.append(f"Loss ≈ ln(2) = 0.693 — нічого не вивчено за {epochs} епох")

    if problems:
        print("\n  ЗНАЙДЕНІ ПРОБЛЕМИ:")
        for i, p in enumerate(problems, 1):
            print(f"  {i}. {p}")
        print("\n  ВИСНОВОК: GAT-модель НЕ НАВЧИЛАСЬ.")
        print("  F1=0.688 — математичний артефакт (recall=1, precision≈base_rate).")
    else:
        print("  Проблем не виявлено.")

    return len(problems) > 0


# ─────────────────────────────────────────
# 2. АНАЛІЗ ДАНИХ
# ─────────────────────────────────────────

def analyze_data():
    print("\n" + "=" * 60)
    print("  АНАЛІЗ ДАНИХ")
    print("=" * 60)

    train_path = PROJECT_ROOT / "data" / "processed" / "tabular" / "train.csv"
    df = pd.read_csv(train_path)

    print(f"\n  Розмір train: {df.shape}")
    print(f"  Колонки:      {list(df.columns)[:6]} ...")

    if "match_label" in df.columns:
        vc = df["match_label"].value_counts()
        total = len(df)
        print(f"\n  Розподіл класів (match_label):")
        for label, count in vc.items():
            print(f"    Клас {label}: {count} ({count/total*100:.1f}%)")
        ratio = vc.get(0, 0) / max(vc.get(1, 1), 1)
        print(f"  Дисбаланс (0/1): {ratio:.2f}x")
        if ratio > 1.5 or ratio < 0.67:
            print("  → Потрібен pos_weight або oversampling!")
    else:
        print("  Колонка match_label не знайдена!")

    # Перевірка числових значень
    num_cols = df.select_dtypes(include=[np.number]).columns
    nan_count = df[num_cols].isna().sum().sum()
    inf_count = np.isinf(df[num_cols].values).sum()
    print(f"\n  NaN значень:  {nan_count}")
    print(f"  Inf значень:  {inf_count}")

    print("\n  Статистика числових ознак:")
    print(df[num_cols[:8]].describe().T[["mean", "std", "min", "max"]].to_string())


# ─────────────────────────────────────────
# 3. ШВИДКИЙ BASELINE (sklearn)
# ─────────────────────────────────────────

def run_quick_baseline():
    print("\n" + "=" * 60)
    print("  ШВИДКИЙ BASELINE (без графів)")
    print("=" * 60)

    try:
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        print(f"  scikit-learn не встановлено: {e}")
        return

    data_dir = PROJECT_ROOT / "data" / "processed" / "tabular"
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "validation.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    if "match_label" not in train_df.columns:
        print("  Помилка: немає колонки match_label")
        return

    # Exclude non-numeric and target columns
    exclude = {"match_label", "match_score"}
    num_types = [int, float, "int64", "float64", "int32", "float32"]
    feature_cols = [c for c in train_df.columns
                    if c not in exclude
                    and train_df[c].dtype.kind in ("i", "f", "u")]

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df["match_label"]
    X_val   = val_df[feature_cols].fillna(0)
    y_val   = val_df["match_label"]
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df["match_label"]

    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale = neg / max(pos, 1)

    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, C=1.0),
        "RandomForest":       RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            max_depth=10, n_jobs=-1, random_state=42),
    }

    results = {}
    for name, clf in models.items():
        print(f"\n  Навчання {name}...")
        if "Logistic" in name:
            clf.fit(X_train_s, y_train)
            proba = clf.predict_proba(X_test_s)[:, 1]
            pred  = clf.predict(X_test_s)
        else:
            clf.fit(X_train, y_train)
            proba = clf.predict_proba(X_test)[:, 1]
            pred  = clf.predict(X_test)

        acc  = accuracy_score(y_test, pred)
        f1   = f1_score(y_test, pred)
        auc  = roc_auc_score(y_test, proba)
        results[name] = {"accuracy": acc, "f1": f1, "auc_roc": auc}

        print(f"    Accuracy: {acc:.4f}")
        print(f"    F1:       {f1:.4f}")
        print(f"    AUC-ROC:  {auc:.4f}")

    print("\n  ПОРІВНЯННЯ (GAT vs Baselines):")
    print(f"  {'Модель':22s} {'Accuracy':>10} {'F1':>10} {'AUC-ROC':>10}")
    print(f"  {'-'*55}")
    print(f"  {'GAT (поточний)':22s} {'0.5247':>10} {'0.6879':>10} {'0.5147':>10}")
    for name, r in results.items():
        print(f"  {name:22s} {r['accuracy']:>10.4f} {r['f1']:>10.4f} {r['auc_roc']:>10.4f}")

    # Зберегти
    out_path = PROJECT_ROOT / "results" / "baseline_quick_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Результати збережено: {out_path}")

    return results


# ─────────────────────────────────────────
# 4. РЕКОМЕНДАЦІЇ
# ─────────────────────────────────────────

def print_recommendations():
    print("\n" + "=" * 60)
    print("  ЩО РОБИТИ ДАЛІ")
    print("=" * 60)
    print("""
  КРОК 1 — Виправити функцію втрат (найважливіше):
    # В train_gat.py замінити:
    criterion = nn.BCELoss()
    # На:
    pos_weight = torch.tensor([neg_count / pos_count])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # + прибрати sigmoid з виходу моделі

  КРОК 2 — Перевірити побудову графу:
    # Переконатись що вузли в графі відповідають
    # рядкам у train.csv, і є ребра між кандидатом і вакансією
    # Перевірити: data_loader.py → клас CandidateVacancyDataset

  КРОК 3 — Запустити baseline спочатку:
    python scripts/train_baseline.py
    # XGBoost/LightGBM на табличних даних дасть реальний AUC-ROC
    # Якщо baseline теж ~0.51 → проблема в даних, не в моделі

  КРОК 4 — Збільшити dropout і перевірити витік даних:
    # Перевірити чи train/val/test не перетинаються
    # Перевірити нормалізацію ознак (StandardScaler)

  КРОК 5 — Переключитись на train_improved.py:
    python scripts/train_improved_gat.py
    # З правильними вагами класів + gradient clipping

  ОЧІКУВАНІ РЕЗУЛЬТАТИ після виправлень:
    AUC-ROC: 0.70-0.80 (табличні baseline)
    AUC-ROC: 0.75-0.85 (GAT після виправлення)
    F1:      0.65-0.75
""")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    has_problems = analyze_training_history()
    analyze_data()
    run_quick_baseline()
    print_recommendations()

    if has_problems:
        sys.exit(1)
