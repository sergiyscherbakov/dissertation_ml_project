"""Профіль таблиці: типи стовпців, пропуски, статистика, гістограми, кореляції."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def col_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        nn = s.dropna()
        if len(nn) and nn.nunique() <= 2 and set(np.unique(nn)) <= {0, 1}:
            return "bool"
        return "number"
    nn = s.dropna()
    if not len(nn):
        return "empty"
    if nn.map(lambda x: isinstance(x, (list, dict))).any():
        return "nested"
    st = nn.astype(str)
    if st.str.len().mean() > 40 and nn.nunique() > 0.5 * len(nn):
        return "text"
    return "category"


def jsonable(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, (list, dict)):
        return str(v)[:300]
    if isinstance(v, bytes):
        return f"<{len(v)} байт>"
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v if isinstance(v, (int, str, bool)) else str(v)


def profile_column(s: pd.Series) -> dict:
    kind = col_kind(s)
    n = len(s)
    missing = int(s.isna().sum())
    try:
        unique = int(s.nunique(dropna=True))
    except TypeError:
        unique = int(s.astype(str).nunique(dropna=True))
    out = {"name": s.name, "kind": kind, "dtype": str(s.dtype), "missing": missing,
           "missing_pct": round(100 * missing / n, 2) if n else 0, "unique": unique,
           "unique_pct": round(100 * unique / n, 2) if n else 0}
    nn = s.dropna()
    if kind == "number" and len(nn):
        x = nn.astype(float)
        q = x.quantile([0.25, 0.5, 0.75]).tolist()
        out["stats"] = {k: jsonable(v) for k, v in {
            "min": x.min(), "q1": q[0], "median": q[1], "q3": q[2], "max": x.max(),
            "mean": x.mean(), "std": x.std(), "skew": x.skew() if len(x) > 2 else 0,
            "zeros": int((x == 0).sum())}.items()}
        iqr = q[2] - q[0]
        out["stats"]["outliers"] = int(((x < q[0] - 1.5 * iqr) | (x > q[2] + 1.5 * iqr)).sum()) if iqr > 0 else 0
        bins = min(20, max(5, unique))
        counts, edges = np.histogram(x, bins=bins)
        out["hist"] = [{"x0": float(edges[i]), "x1": float(edges[i + 1]), "count": int(c)} for i, c in enumerate(counts)]
    elif kind == "datetime" and len(nn):
        out["stats"] = {"min": jsonable(nn.min()), "max": jsonable(nn.max())}
        vc = nn.dt.to_period("M").astype(str).value_counts().sort_index().head(40)
        out["hist"] = [{"label": k, "count": int(v)} for k, v in vc.items()]
    if kind in ("category", "bool", "text", "nested", "datetime") and len(nn):
        vc = nn.astype(str).value_counts().head(12)
        out["top"] = [{"value": k[:80], "count": int(v)} for k, v in vc.items()]
    elif kind == "number" and len(nn) and unique <= 12:
        vc = nn.value_counts().sort_index().head(12)
        out["top"] = [{"value": str(jsonable(k)), "count": int(v)} for k, v in vc.items()]
    if len(nn):
        out["sample"] = [jsonable(v) for v in nn.head(5).tolist()]
    return out


def profile_table(df: pd.DataFrame) -> dict:
    n, m = df.shape
    cols = [profile_column(df[c]) for c in df.columns]
    try:
        dup = int(df.astype(str).duplicated().sum()) if n <= 300_000 else None
    except Exception:
        dup = None
    kinds: dict[str, int] = {}
    for c in cols:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    num_cols = [c["name"] for c in cols if c["kind"] in ("number", "bool")][:30]
    corr = None
    if len(num_cols) >= 2:
        cm = df[num_cols].apply(pd.to_numeric, errors="coerce").corr().round(3)
        corr = {"columns": num_cols, "matrix": [[jsonable(v) for v in row] for row in cm.values.tolist()]}
    total_missing = int(df.isna().sum().sum())
    warnings = []
    for c in cols:
        if c["missing_pct"] > 50:
            warnings.append(f"Стовпець «{c['name']}» порожній на {c['missing_pct']}%")
        if c["unique"] == 1:
            warnings.append(f"Стовпець «{c['name']}» має одне значення")
        if c["unique"] == n and n > 20 and c["kind"] in ("number", "category"):
            warnings.append(f"Стовпець «{c['name']}» схожий на ідентифікатор (усі значення різні)")
    if dup:
        warnings.append(f"Повних дублікатів рядків {dup}")
    return {
        "rows": n, "cols": m, "kinds": kinds, "duplicates": dup,
        "missing_cells": total_missing,
        "missing_pct": round(100 * total_missing / (n * m), 2) if n * m else 0,
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "columns": cols, "correlation": corr, "warnings": warnings[:30],
    }


def suggest_target(df: pd.DataFrame, profile: dict) -> dict:
    """Пропонує цільовий стовпець і тип задачі."""
    names = [c["name"] for c in profile["columns"]]
    keys = ["target", "label", "class", "y", "outcome", "result", "мітка", "клас", "ціль"]
    cand = None
    for k in keys:
        for nme in names:
            if nme.lower() == k or nme.lower().endswith("_" + k) or nme.lower().startswith(k + "_"):
                cand = nme
                break
        if cand:
            break
    if cand is None:
        for c in reversed(profile["columns"]):
            if c["kind"] in ("bool",) or (c["kind"] in ("category", "number") and 2 <= c["unique"] <= 10):
                cand = c["name"]
                break
    task = None
    if cand:
        task = infer_task(df[cand])
    return {"target": cand, "task": task}


def infer_task(s: pd.Series) -> str:
    k = col_kind(s)
    if k == "number" and s.nunique() > 15:
        return "regression"
    return "classification"
