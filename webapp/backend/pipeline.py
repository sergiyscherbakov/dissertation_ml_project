"""Конвеєр обробки таблиці з покроковим журналом.

Етапи навчання з учителем
 read      Розпізнавання і читання
 audit     Аудит якості даних
 clean     Очищення (дублікати, ідентифікатори, витік цілі, пропуски)
 encode    Кодування ознак і масштабування
 ees       Розрахунок показника EES
 split     Розбиття вибірки 70/15/15
 graph     Побудова гетерогенного графу (вузли, типи ребер, сусіди)
 baseline  Базові моделі (логістична регресія, випадковий ліс, XGBoost)
 gnn       Навчання тришарової графової моделі HGT
 layers    Аналіз шарів (ваги зв'язків, увага, роздільність представлень)
 evaluate  Оцінювання на тестовій вибірці
 summary   Підсумок і таблиця результатів для кожного запису

Без цільового стовпця виконується розвідувальний аналіз
(EES, PCA, KMeans).
"""
from __future__ import annotations

import math
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import ees as ees_mod
from profiling import col_kind, jsonable

PROJECT = Path(__file__).resolve().parent.parent.parent

STAGES = [
    ("read", "Розпізнавання і читання"),
    ("audit", "Аудит якості даних"),
    ("clean", "Очищення"),
    ("encode", "Кодування ознак і масштабування"),
    ("ees", "Розрахунок показника EES"),
    ("split", "Розбиття вибірки"),
    ("graph", "Побудова гетерогенного графу"),
    ("baseline", "Навчання базових моделей"),
    ("gnn", "Навчання тришарової моделі HGT"),
    ("layers", "Аналіз шарів і ваг зв'язків"),
    ("evaluate", "Оцінювання на тестовій вибірці"),
    ("summary", "Підсумок"),
]

UNSUP_STAGES = [
    ("read", "Розпізнавання і читання"),
    ("audit", "Аудит якості даних"),
    ("clean", "Очищення"),
    ("encode", "Кодування ознак і масштабування"),
    ("ees", "Розрахунок показника EES"),
    ("reduce", "Зниження розмірності PCA"),
    ("cluster", "Кластеризація KMeans"),
    ("summary", "Підсумок"),
]

GNN_MAX_ROWS = 20000
LIVE_KEYS = ("audit", "clean", "encode", "ees", "split", "graph", "baselines", "live_layers")


class Run:
    def __init__(self, run_id: str, part, config: dict):
        self.id = run_id
        self.part = part
        self.config = config
        self.target = config.get("target") or None
        stages = STAGES if self.target else UNSUP_STAGES
        self.stages = [{"id": s, "title": t, "status": "pending", "started": None, "finished": None,
                        "details": {}} for s, t in stages]
        self.logs: list[dict] = []
        self.epochs: list[dict] = []
        self.result: dict[str, Any] = {}
        self.records: pd.DataFrame | None = None
        self.status = "queued"
        self.error: str | None = None
        self.created = time.time()
        self.cancel = False
        self._lock = threading.Lock()

    def log(self, msg: str, level: str = "info"):
        with self._lock:
            self.logs.append({"t": round(time.time() - self.created, 2), "level": level, "msg": msg})

    def stage(self, sid: str):
        return _StageCtx(self, sid)

    def snapshot(self, since_log: int = 0, since_epoch: int = 0) -> dict:
        with self._lock:
            final = self.status in ("done", "error", "cancelled")
            return {"id": self.id, "status": self.status, "error": self.error, "target": self.target,
                    "task": self.config.get("task"), "part": self.part.name,
                    "stages": self.stages, "logs": self.logs[since_log:], "log_total": len(self.logs),
                    "epochs": self.epochs[since_epoch:], "epoch_total": len(self.epochs),
                    "result": self.result if final else {k: v for k, v in self.result.items() if k in LIVE_KEYS},
                    "elapsed": round(time.time() - self.created, 1)}


class _Cancelled(Exception):
    pass


class _StageCtx:
    def __init__(self, run: Run, sid: str):
        self.run = run
        self.st = next(s for s in run.stages if s["id"] == sid)

    def __enter__(self):
        if self.run.cancel:
            raise _Cancelled()
        self.st["status"] = "running"
        self.st["started"] = round(time.time() - self.run.created, 2)
        self.run.log(f"Етап «{self.st['title']}» розпочато", "stage")
        return self.st["details"]

    def __exit__(self, et, ev, tb):
        self.st["finished"] = round(time.time() - self.run.created, 2)
        if et is None:
            self.st["status"] = "done"
            self.run.log(f"Етап «{self.st['title']}» завершено за {self.st['finished'] - self.st['started']:.2f} с", "success")
        elif et is _Cancelled:
            self.st["status"] = "cancelled"
        else:
            self.st["status"] = "error"
            self.run.log(f"Помилка на етапі «{self.st['title']}» ({ev})", "error")
        return False


def execute(run: Run):
    run.status = "running"
    try:
        import torch
        torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
        if run.target:
            _supervised(run)
        else:
            _unsupervised(run)
        run.status = "done"
        run.log("Конвеєр завершено", "success")
    except _Cancelled:
        run.status = "cancelled"
        run.log("Конвеєр зупинено користувачем", "warning")
        for s in run.stages:
            if s["status"] in ("pending", "running"):
                s["status"] = "cancelled"
    except Exception as e:
        run.status = "error"
        run.error = f"{type(e).__name__}: {e}"
        run.log(traceback.format_exc(limit=4), "error")
        for s in run.stages:
            if s["status"] == "pending":
                s["status"] = "skipped"


def _is_id_name(c: str) -> bool:
    lc = c.lower()
    return lc == "id" or lc.endswith("_id") or lc.endswith("id") and len(lc) > 2 and lc[-3] in "_-" or lc in ("index", "uuid")


# ─────────────────────────── спільна частина ───────────────────────────

def _common_prefix(run: Run):
    part = run.part
    df = part.df.copy()
    exclude = set(run.config.get("exclude") or [])
    with run.stage("read") as d:
        d.update({"source": part.source, "format": part.fmt, "rows": int(len(df)), "cols": int(df.shape[1]),
                  "table": part.name})
        run.log(f"Файл «{part.source}», формат {part.fmt}, таблиця «{part.name}»")
        run.log(f"Прочитано рядків {len(df)}, стовпців {df.shape[1]}")

    with run.stage("audit") as d:
        kinds = {c: col_kind(df[c]) for c in df.columns}
        miss = df.isna().mean()
        dups = int(df.astype(str).duplicated().sum())
        kc: dict[str, int] = {}
        for v in kinds.values():
            kc[v] = kc.get(v, 0) + 1
        d.update({"kinds": kc, "missing_cols": int((miss > 0).sum()), "duplicates": dups,
                  "missing_pct": round(float(miss.mean() * 100), 2),
                  "columns": [{"name": c, "kind": kinds[c], "missing_pct": round(float(miss[c] * 100), 2),
                               "unique": int(df[c].astype(str).nunique())} for c in df.columns][:200]})
        run.log(f"Типи стовпців {kc}")
        run.log(f"Стовпців з пропусками {d['missing_cols']}, частка пропусків {d['missing_pct']}%, дублікатів {dups}")
        run.result["audit"] = d

    with run.stage("clean") as d:
        dropped, entity_cols = [], []
        before = len(df)
        df = df.loc[~df.astype(str).duplicated()].reset_index(drop=True)
        if run.target:
            df = df[df[run.target].notna()].reset_index(drop=True)
        tnum = pd.to_numeric(df[run.target], errors="coerce") if run.target else None
        for c in list(df.columns):
            if c == run.target:
                continue
            k = kinds[c]
            nun = df[c].astype(str).nunique(dropna=True)
            reason = None
            if c in exclude:
                reason = "вилучено користувачем"
            elif k in ("empty", "nested"):
                reason = "порожній або вкладений"
            elif miss[c] > 0.6:
                reason = f"пропусків {miss[c] * 100:.0f}%"
            elif nun <= 1:
                reason = "одне значення"
            elif _is_id_name(c):
                if 2 <= nun < 0.9 * len(df):
                    entity_cols.append(c)
                    reason = "ключ сутності, стає типом вузлів графу"
                else:
                    reason = "ідентифікатор рядка"
            elif k == "category" and nun == len(df) and len(df) > 20:
                reason = "ідентифікатор (усі значення різні)"
            elif k == "text":
                reason = "довгий вільний текст"
            elif tnum is not None and tnum.notna().mean() > 0.9 and k in ("number", "bool") and tnum.nunique() > 1:
                try:
                    xv = df[c].astype(float).fillna(0)
                    r = abs(float(np.corrcoef(xv, tnum.fillna(tnum.mean()))[0, 1]))
                    if r >= 0.9:
                        reason = f"витік цілі (кореляція з ціллю {r:.2f})"
                    elif tnum.nunique() == 2:
                        from sklearn.metrics import roc_auc_score
                        auc = float(roc_auc_score(tnum.fillna(tnum.mode()[0]) == tnum.max(), xv))
                        auc = max(auc, 1 - auc)
                        if auc >= 0.97:
                            reason = f"витік цілі (стовпець сам розділяє класи, AUC {auc:.3f})"
                except Exception:
                    pass
            if reason:
                dropped.append({"column": c, "reason": reason})
        entities = df[entity_cols].astype(str).copy() if entity_cols else pd.DataFrame(index=df.index)
        df = df.drop(columns=[x["column"] for x in dropped])
        imputed = []
        for c in df.columns:
            if c == run.target or not df[c].isna().any():
                continue
            k = col_kind(df[c])
            cnt = int(df[c].isna().sum())
            if k == "number":
                df[c] = df[c].fillna(df[c].median())
                imputed.append({"column": c, "method": "медіана", "count": cnt})
            elif k == "datetime":
                df[c] = df[c].fillna(df[c].min())
                imputed.append({"column": c, "method": "найменша дата", "count": cnt})
            else:
                mode = df[c].mode(dropna=True)
                df[c] = df[c].fillna(mode.iloc[0] if len(mode) else "невідомо")
                imputed.append({"column": c, "method": "найчастіше значення", "count": cnt})
        d.update({"rows_before": before, "rows_after": int(len(df)), "dropped": dropped, "imputed": imputed,
                  "entities": entity_cols, "kept": int(df.shape[1] - (1 if run.target else 0))})
        for x in dropped:
            run.log(f"Стовпець «{x['column']}» вилучено з ознак ({x['reason']})", "warning")
        for x in imputed:
            run.log(f"Заповнено {x['count']} пропусків у «{x['column']}» ({x['method']})")
        run.log(f"Рядків після очищення {len(df)} з {before}, ознак лишилось {d['kept']}")
        run.result["clean"] = d

    with run.stage("encode") as d:
        feats = [c for c in df.columns if c != run.target]
        num, cat, enc_info = [], [], []
        X_parts = []
        graph_cols = []
        for c in feats:
            k = col_kind(df[c])
            if k == "datetime":
                ts = pd.to_datetime(df[c], errors="coerce")
                X_parts.append(pd.DataFrame({f"{c}__year": ts.dt.year, f"{c}__month": ts.dt.month,
                                             f"{c}__dow": ts.dt.dayofweek}).fillna(0))
                enc_info.append({"column": c, "kind": k, "method": "рік, місяць, день тижня", "out": 3})
            elif k in ("number", "bool"):
                X_parts.append(df[[c]].astype(float))
                num.append(c)
                enc_info.append({"column": c, "kind": k, "method": "стандартизація z", "out": 1})
                if k == "bool" or df[c].nunique() <= 12:
                    graph_cols.append(c)
            else:
                nun = df[c].nunique()
                if nun <= 30:
                    oh = pd.get_dummies(df[c].astype(str), prefix=c, dtype=float)
                    X_parts.append(oh)
                    enc_info.append({"column": c, "kind": k, "method": "унітарне кодування", "out": int(oh.shape[1])})
                else:
                    freq = df[c].astype(str).map(df[c].astype(str).value_counts(normalize=True))
                    X_parts.append(pd.DataFrame({f"{c}__freq": freq.astype(float)}))
                    enc_info.append({"column": c, "kind": k, "method": "частотне кодування", "out": 1})
                cat.append(c)
                graph_cols.append(c)
        if not X_parts:
            raise ValueError("Після очищення не лишилось ознак для аналізу")
        X = pd.concat(X_parts, axis=1).replace([np.inf, -np.inf], np.nan).fillna(0)
        mu, sd = X.mean(), X.std().replace(0, 1)
        Xs = ((X - mu) / sd).astype(np.float32)
        d.update({"numeric": len(num), "categorical": len(cat), "features_in": len(feats),
                  "features_out": int(X.shape[1]), "methods": enc_info[:80],
                  "preview": {"columns": list(Xs.columns[:12]),
                              "rows": Xs.iloc[:5, :12].round(3).values.tolist()}})
        run.log(f"Ознак на вході {len(feats)}, після кодування {X.shape[1]} (числових {len(num)}, категорійних {len(cat)})")
        run.result["encode"] = d

    with run.stage("ees") as d:
        det = ees_mod.detect(df.join(entities) if len(entities.columns) else df, run.config.get("ees_map"))
        r = ees_mod.compute(df, ees_mod.load_cfg(PROJECT), det)
        ees_vals = None
        if r.get("available", True) and "result" in r:
            res = r["result"]
            ees_vals = r["values"]
            for mp in res["mapping"]:
                if mp["column"]:
                    run.log(f"EES роль «{mp['label']}» ← стовпець «{mp['column']}»")
            run.log(f"Навичок для синергії стеків {len(res['skills'])}, стеки backend {res['stacks']['backend']}, "
                    f"ML {res['stacks']['ml']}, blockchain {res['stacks']['blockchain']}")
            run.log(f"EES середнє {res['stats']['ees']['mean']:.3f}, мінімум {res['stats']['ees']['min']:.3f}, "
                    f"максимум {res['stats']['ees']['max']:.3f} (років комерційного еквівалента)", "success")
            if res.get("existing_corr") is not None:
                run.log(f"Кореляція з наявним стовпцем EES {res['existing_corr']:.4f}")
            if run.config.get("ees_feature", True):
                z = (ees_vals["ees"] - ees_vals["ees"].mean()) / (ees_vals["ees"].std() or 1)
                Xs["EES"] = z.astype(np.float32).values
                res["as_feature"] = True
                run.log("EES додано до ознак моделей")
            d.update(res)
        else:
            d.update({"available": False, "reason": r.get("reason")})
            run.log(r.get("reason", "EES не розраховано"), "warning")
        run.result["ees"] = d
    return df, Xs, list(Xs.columns), graph_cols, entities, ees_vals


# ─────────────────────────── без учителя ───────────────────────────

def _unsupervised(run: Run):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    df, Xs, fnames, _, entities, ees_vals = _common_prefix(run)
    X = Xs.values
    with run.stage("reduce") as d:
        nc = min(10, X.shape[1], len(X))
        pca = PCA(n_components=nc, random_state=42).fit(X)
        Z = pca.transform(X)
        ev = pca.explained_variance_ratio_.tolist()
        d.update({"components": nc, "explained": [round(v, 4) for v in ev], "explained_2d": round(sum(ev[:2]), 4)})
        run.log(f"Перші дві компоненти пояснюють {sum(ev[:2]) * 100:.1f}% дисперсії")
        loadings = sorted(zip(fnames, pca.components_[0]), key=lambda t: -abs(t[1]))[:12]
        d["top_loadings"] = [{"feature": f, "weight": round(float(w), 4)} for f, w in loadings]
    with run.stage("cluster") as d:
        idx = np.random.RandomState(0).choice(len(X), min(len(X), 4000), replace=False)
        scores, best_k, best_s = [], 2, -1.0
        for k in range(2, min(9, len(X))):
            if run.cancel:
                raise _Cancelled()
            km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(X[idx])
            s = float(silhouette_score(X[idx], km.labels_)) if len(set(km.labels_)) > 1 else -1
            scores.append({"k": k, "silhouette": round(s, 4), "inertia": round(float(km.inertia_), 2)})
            run.log(f"KMeans k={k}, силует {s:.4f}")
            if s > best_s:
                best_k, best_s = k, s
        labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X).labels_
        d.update({"best_k": best_k, "silhouette": round(best_s, 4), "scores": scores,
                  "sizes": np.bincount(labels).tolist()})
        run.log(f"Обрано кластерів {best_k}, силует {best_s:.4f}", "success")
        pts = np.random.RandomState(1).choice(len(X), min(len(X), 1500), replace=False)
        run.result["projection"] = [{"x": round(float(Z[i, 0]), 4), "y": round(float(Z[i, 1]) if Z.shape[1] > 1 else 0, 4),
                                     "c": int(labels[i])} for i in pts]
        num_cols = [c for c in df.columns if col_kind(df[c]) == "number"][:8]
        prof = []
        for k in range(best_k):
            sub = df[labels == k]
            row = {"cluster": k, "size": int(len(sub)), **{c: round(float(sub[c].mean()), 3) for c in num_cols}}
            if ees_vals is not None:
                row["EES"] = round(float(ees_vals["ees"][labels == k].mean()), 3)
            prof.append(row)
        run.result["cluster_profile"] = {"columns": num_cols + (["EES"] if ees_vals is not None else []), "rows": prof}
    with run.stage("summary") as d:
        rec = pd.DataFrame({"row": np.arange(len(df)), "cluster": labels})
        for c in entities.columns:
            rec[c] = entities[c].values
        if ees_vals is not None:
            rec["EES"] = ees_vals["ees"].round(4).values
        run.records = rec
        run.result.update({"mode": "unsupervised", "reduce": run.stages[5]["details"], "cluster": run.stages[6]["details"],
                           "records": _records_payload(rec)})
        d["text"] = f"Дані розділено на {best_k} кластерів, силует {best_s:.4f}"


def _records_payload(rec: pd.DataFrame, n: int = 300) -> dict:
    head = rec.head(n)
    return {"columns": list(head.columns), "rows": [[jsonable(v) for v in r] for r in head.itertuples(index=False, name=None)],
            "total": int(len(rec))}


# ─────────────────────────── з учителем ───────────────────────────

def _supervised(run: Run):
    from sklearn.model_selection import train_test_split

    task = run.config.get("task") or "classification"
    df, Xs, fnames, graph_cols, entities, ees_vals = _common_prefix(run)
    y_raw = df[run.target]
    classes = None
    keep = np.ones(len(df), dtype=bool)
    if task == "classification":
        y_str = y_raw.astype(str)
        vc = y_str.value_counts()
        if len(vc) > 50:
            raise ValueError(f"Цільовий стовпець має {len(vc)} різних значень. Для класифікації потрібно не більше 50, оберіть регресію")
        rare = vc[vc < 3].index
        if len(rare):
            keep = ~y_str.isin(rare).values
            run.log(f"Вилучено рядків рідкісних класів {int((~keep).sum())}", "warning")
        y_str = y_str[keep]
        classes = sorted(y_str.unique().tolist(), key=lambda v: (len(v), v))
        y = y_str.map({c: i for i, c in enumerate(classes)}).values.astype(int)
    else:
        y = pd.to_numeric(y_raw, errors="coerce").values.astype(float)
        keep = ~np.isnan(y)
        y = y[keep]
    df, Xs, entities = df[keep].reset_index(drop=True), Xs[keep].reset_index(drop=True), entities[keep].reset_index(drop=True)
    if ees_vals is not None:
        ees_vals = ees_vals[keep].reset_index(drop=True)
    if len(df) > GNN_MAX_ROWS:
        sel = np.sort(np.random.RandomState(42).choice(len(df), GNN_MAX_ROWS, replace=False))
        run.log(f"Таблиця має {len(df)} рядків, для навчання взято випадкову підвибірку {GNN_MAX_ROWS}", "warning")
        df, Xs, entities, y = df.iloc[sel].reset_index(drop=True), Xs.iloc[sel].reset_index(drop=True), entities.iloc[sel].reset_index(drop=True), y[sel]
        if ees_vals is not None:
            ees_vals = ees_vals.iloc[sel].reset_index(drop=True)
    X = Xs.values
    idx = np.arange(len(X))

    with run.stage("split") as d:
        strat = y if task == "classification" else None
        tr, te = train_test_split(idx, test_size=0.15, random_state=42, stratify=strat)
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, random_state=42,
                                  stratify=y[tr] if task == "classification" else None)
        d.update({"train": len(tr), "val": len(va), "test": len(te), "task": task, "classes": classes,
                  "stratified": task == "classification"})
        if task == "classification":
            d["class_counts"] = [{"class": classes[i], "count": int((y == i).sum())} for i in range(len(classes))]
            run.log(f"Класифікація, класів {len(classes)}, розподіл " + ", ".join(f"{c['class']} {c['count']}" for c in d["class_counts"]))
        else:
            d["target_stats"] = {"mean": float(np.mean(y)), "std": float(np.std(y)), "min": float(np.min(y)), "max": float(np.max(y))}
            run.log(f"Регресія, середнє цілі {np.mean(y):.4f}, СКВ {np.std(y):.4f}")
        run.log(f"Навчальна {len(tr)}, валідаційна {len(va)}, тестова {len(te)} записів (70/15/15)")
        run.result["split"] = d

    with run.stage("graph") as d:
        g = _build_graph(run, df, X, graph_cols, entities)
        d.update(g["stats"])
        run.result["graph"] = g["stats"]

    with run.stage("baseline") as d:
        baselines = _baselines(run, X, y, tr, va, te, task, classes, fnames)
        d["models"] = [{"name": b["name"], **b["test"]} for b in baselines]
        run.result["baselines"] = d["models"]

    with run.stage("gnn") as d:
        gnn = _train_gnn(run, g, X, y, tr, va, te, task, classes)
        d.update({k: v for k, v in gnn.items() if k not in ("proba", "pred", "model", "all_pred", "all_proba")})

    with run.stage("layers") as d:
        la = _analyze_layers(run, g, gnn, X, y, tr, te, task, classes, fnames)
        d.update({"layers": len(la["layers"])})
        run.result["layers"] = la

    with run.stage("evaluate") as d:
        ev = _evaluate_all(run, baselines, gnn, y, te, task, classes, ees_vals)
        d.update({"best": ev["best"], "metric": ev["metric"]})
        run.result.update(ev)

    with run.stage("summary") as d:
        rec = pd.DataFrame({"row": idx})
        for c in entities.columns:
            rec[c] = entities[c].values
        rec["вибірка"] = np.where(np.isin(idx, te), "тест", np.where(np.isin(idx, va), "валідація", "навчання"))
        if ees_vals is not None:
            rec["EES"] = ees_vals["ees"].round(4).values
        if task == "classification":
            rec["факт"] = [classes[i] for i in y]
            rec["прогноз HGT"] = [classes[i] for i in gnn["all_pred"]]
            if gnn["all_proba"] is not None:
                if len(classes) == 2:
                    rec[f"ймовірність «{classes[1]}»"] = np.round(gnn["all_proba"][:, 1], 4)
                else:
                    rec["впевненість"] = np.round(gnn["all_proba"].max(1), 4)
        else:
            rec["факт"] = np.round(y, 4)
            rec["прогноз HGT"] = np.round(gnn["all_pred"], 4)
        rec = rec.sort_values(["вибірка", "row"], key=lambda s: s.map({"тест": 0, "валідація": 1, "навчання": 2}) if s.name == "вибірка" else s)
        run.records = rec
        run.result.update({"mode": "supervised", "task": task, "classes": classes, "gnn_history": run.epochs,
                           "gnn": d.setdefault("gnn", {k: v for k, v in gnn.items() if k in ("params", "best_epoch", "epochs_run", "best_val", "test", "hidden", "heads", "layers")}),
                           "records": _records_payload(rec)})
        d["text"] = f"Найкраща модель {ev['best']} ({_metric_label(ev['metric'])} {ev['best_value']:.4f} на тестовій вибірці)"
        if ees_vals is not None:
            d["text"] += f", середній EES {float(ees_vals['ees'].mean()):.3f}"
        run.log(d["text"], "success")


def _metric_label(k):
    return {"auc_roc": "AUC-ROC", "f1": "F1", "r2": "R²", "accuracy": "Accuracy"}.get(k, k)


def _metrics(task, y_true, pred, proba=None, n_classes=2):
    from sklearn import metrics as M
    if task == "regression":
        return {"rmse": float(np.sqrt(M.mean_squared_error(y_true, pred))), "mae": float(M.mean_absolute_error(y_true, pred)),
                "r2": float(M.r2_score(y_true, pred))}
    avg = "binary" if n_classes == 2 else "macro"
    out = {"accuracy": float(M.accuracy_score(y_true, pred)),
           "f1": float(M.f1_score(y_true, pred, average=avg, zero_division=0)),
           "precision": float(M.precision_score(y_true, pred, average=avg, zero_division=0)),
           "recall": float(M.recall_score(y_true, pred, average=avg, zero_division=0))}
    if proba is not None:
        try:
            out["auc_roc"] = float(M.roc_auc_score(y_true, proba[:, 1]) if n_classes == 2 else
                                   M.roc_auc_score(y_true, proba, multi_class="ovr", labels=list(range(n_classes))))
        except ValueError:
            pass
    return out


def _baselines(run, X, y, tr, va, te, task, classes, fnames):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    n_classes = len(classes) if classes else 0
    models = []
    if task == "classification":
        models.append(("Логістична регресія", LogisticRegression(max_iter=2000)))
        models.append(("Випадковий ліс", RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=42)))
        try:
            from xgboost import XGBClassifier
            models.append(("XGBoost", XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                                    colsample_bytree=0.8, random_state=42, n_jobs=1, eval_metric="logloss")))
        except ImportError:
            pass
    else:
        models.append(("Гребенева регресія", Ridge(alpha=1.0)))
        models.append(("Випадковий ліс", RandomForestRegressor(n_estimators=200, n_jobs=1, random_state=42)))
        try:
            from xgboost import XGBRegressor
            models.append(("XGBoost", XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                                   colsample_bytree=0.8, random_state=42, n_jobs=1)))
        except ImportError:
            pass
    out = []
    for name, m in models:
        if run.cancel:
            raise _Cancelled()
        t0 = time.time()
        run.log(f"Навчання моделі «{name}» на {len(tr)} записах")
        m.fit(X[tr], y[tr])
        res = {"name": name, "time": round(time.time() - t0, 2)}
        for split, ids in (("val", va), ("test", te)):
            pred = m.predict(X[ids])
            proba = m.predict_proba(X[ids]) if task == "classification" else None
            res[split] = _metrics(task, y[ids], pred, proba, n_classes)
            if split == "test":
                res["pred"], res["proba"] = pred, proba
        res["test"]["time"] = res["time"]
        imp = getattr(m, "feature_importances_", None)
        if imp is None and hasattr(m, "coef_"):
            imp = np.abs(np.atleast_2d(m.coef_)).mean(0)
        if imp is not None:
            order = np.argsort(-imp)[:20]
            res["importance"] = [{"feature": fnames[i], "value": float(imp[i])} for i in order]
        key = "auc_roc" if "auc_roc" in res["test"] else ("f1" if task == "classification" else "r2")
        run.log(f"«{name}» {_metric_label(key)} на тесті {res['test'][key]:.4f}, час {res['time']} с", "success")
        out.append(res)
    return out


# ─────────────────────────── граф ───────────────────────────

def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))[:28]


def _build_graph(run, df, X, graph_cols, entities):
    """Гетерогенний граф.

    record      вузол на кожен рядок таблиці (ознаки після кодування)
    e_<ключ>    вузли сутностей з ключових стовпців (наприклад candidate_id, vacancy_id)
    v_<стовпець> вузли значень категорійних стовпців
    Ребра  record → has → вузол значення / сутності і зворотні rev_has,
           record → similar → record (k найближчих сусідів за ознаками).
    """
    import torch
    from sklearn.neighbors import NearestNeighbors
    from torch_geometric.data import HeteroData

    n = len(X)
    data = HeteroData()
    data["record"].x = torch.tensor(X, dtype=torch.float32)
    node_types = [{"type": "record", "label": "Запис", "source": "рядки таблиці", "count": n, "features": int(X.shape[1]), "group": "record"}]
    edge_types = []
    names: dict[str, list[str]] = {}

    def add_type(nt, codes, uniq, label, group, source):
        data[nt].x = torch.eye(len(uniq), dtype=torch.float32) if len(uniq) <= 48 else torch.randn(len(uniq), 24) * 0.1
        src = torch.arange(n)
        dst = torch.tensor(codes, dtype=torch.long)
        data["record", "has", nt].edge_index = torch.stack([src, dst])
        data[nt, "rev_has", "record"].edge_index = torch.stack([dst, src])
        names[nt] = [str(u)[:40] for u in uniq]
        node_types.append({"type": nt, "label": label, "source": source, "count": int(len(uniq)),
                           "features": int(data[nt].x.shape[1]), "group": group})
        edge_types.append({"key": f"record__has__{nt}", "src": "record", "rel": "has", "dst": nt, "count": n})
        edge_types.append({"key": f"{nt}__rev_has__record", "src": nt, "rel": "rev_has", "dst": "record", "count": n})
        run.log(f"Тип вузлів «{nt}» ({label}), вузлів {len(uniq)}, ребер {n} у кожному напрямку")

    for c in list(entities.columns)[:4]:
        codes, uniq = pd.factorize(entities[c])
        add_type("e_" + _safe(c), codes, uniq, f"Сутність {c}", "entity", c)
    pref = sorted(graph_cols, key=lambda c: (0 if col_kind(df[c]) == "category" else 1, df[c].nunique()))
    for c in pref[:max(0, int(run.config.get("value_types", 3)))]:
        codes, uniq = pd.factorize(df[c].astype(str))
        add_type("v_" + _safe(c), codes, uniq, f"Значення {c}", "value", c)

    k = min(int(run.config.get("knn", 6)), max(1, n - 1))
    run.log(f"Пошук {k} найближчих сусідів для {n} записів у просторі {X.shape[1]} ознак")
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, ind = nn.kneighbors(X)
    src = np.repeat(np.arange(n), k)
    dst = ind[:, 1:].reshape(-1)
    # повідомлення йде від сусіда до запису
    data["record", "similar", "record"].edge_index = torch.tensor(np.stack([dst, src]), dtype=torch.long)
    edge_types.append({"key": "record__similar__record", "src": "record", "rel": "similar", "dst": "record", "count": int(len(src))})
    total_edges = sum(e["count"] for e in edge_types)
    deg = {nt["type"]: round(sum(e["count"] for e in edge_types if e["dst"] == nt["type"]) / max(nt["count"], 1), 2) for nt in node_types}
    for nt in node_types:
        nt["avg_in_degree"] = deg[nt["type"]]
    stats = {"node_types": node_types, "edge_types": edge_types, "total_nodes": int(sum(t["count"] for t in node_types)),
             "total_edges": int(total_edges), "knn": k, "mean_knn_dist": round(float(dist[:, 1:].mean()), 4)}
    run.log(f"Граф побудовано, вузлів {stats['total_nodes']}, ребер {total_edges}, типів вузлів {len(node_types)}, "
            f"типів ребер {len(edge_types)}", "success")
    return {"data": data, "stats": stats, "names": names}


# ─────────────────────────── модель HGT ───────────────────────────

def _make_model(data, in_rec, hidden, heads, n_layers, out_dim):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import HGTConv

    class CapHGT(HGTConv):
        capture = False
        last_alpha = None

        def message(self, k_j, q_i, v_j, edge_attr, index, ptr, size_i):
            alpha = (q_i * k_j).sum(dim=-1) * edge_attr
            alpha = alpha / math.sqrt(q_i.size(-1))
            from torch_geometric.utils import softmax
            alpha = softmax(alpha, index, ptr, size_i)
            if self.capture:
                self.last_alpha = alpha.detach()
            out = v_j * alpha.view(-1, self.heads, 1)
            return out.view(-1, self.out_channels)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleDict({nt: nn.Linear(data[nt].x.shape[1], hidden) for nt in data.node_types})
            self.convs = nn.ModuleList([CapHGT(hidden, hidden, data.metadata(), heads=heads) for _ in range(n_layers)])
            self.head = nn.Sequential(nn.Linear(hidden + in_rec, hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, out_dim))
            self.keep_layers = False
            self.layer_out = []

        def forward(self, xd, ei):
            h = {k: torch.relu(self.proj[k](v)) for k, v in xd.items()}
            if self.keep_layers:
                self.layer_out = [h["record"].detach()]
            for conv in self.convs:
                h2 = conv(h, ei)
                h = {k: nn.functional.dropout(torch.relu(h2[k]) if h2.get(k) is not None else h[k], 0.3, self.training) for k in h}
                if self.keep_layers:
                    self.layer_out.append(h["record"].detach())
            return self.head(torch.cat([h["record"], xd["record"]], 1))

    return Net()


def _attention_share(model, ei, n_rec):
    """Частка уваги, яку записи отримують від кожного типу ребер, для кожного шару."""
    import torch
    shares = []
    keys = list(ei.keys())
    for conv in model.convs:
        a = conv.last_alpha
        if a is None:
            shares.append({})
            continue
        am = a.mean(1)
        off, row = 0, {}
        for et in keys:
            m = ei[et].shape[1]
            if et[2] == "record":
                row["__".join(et)] = float(am[off:off + m].sum()) / n_rec
            off += m
        shares.append(row)
    return shares


def _train_gnn(run, g, X, y, tr, va, te, task, classes):
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    data = g["data"]
    n_classes = len(classes) if classes else 0
    out_dim = (1 if n_classes == 2 else n_classes) if task == "classification" else 1
    hidden = int(run.config.get("hidden", 32))
    heads = int(run.config.get("heads", 4))
    n_layers = int(run.config.get("layers", 3))
    epochs = int(run.config.get("epochs", 40))
    model = _make_model(data, X.shape[1], hidden, heads, n_layers, out_dim)
    nparams = sum(p.numel() for p in model.parameters())
    run.log(f"Модель HGT, шарів {n_layers}, прихований розмір {hidden}, голів уваги {heads}, параметрів {nparams}")
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
    xd, ei = data.x_dict, data.edge_index_dict
    n_rec = len(X)
    yt = torch.tensor(y, dtype=torch.float32 if (task == "regression" or out_dim == 1) else torch.long)
    if task == "regression":
        ymu, ysd = float(yt[tr].mean()), float(yt[tr].std()) or 1.0
        loss_fn, target = nn.MSELoss(), (yt - ymu) / ysd
    elif out_dim == 1:
        loss_fn, target = nn.BCEWithLogitsLoss(), yt
        ymu = ysd = 0
    else:
        loss_fn, target = nn.CrossEntropyLoss(), yt
        ymu = ysd = 0
    trt, vat = torch.tensor(tr), torch.tensor(va)

    def predict(logits):
        if task == "regression":
            return logits.squeeze(-1).numpy() * ysd + ymu, None
        if out_dim == 1:
            p = torch.sigmoid(logits.squeeze(-1)).numpy()
            return (p > 0.5).astype(int), np.stack([1 - p, p], 1)
        p = torch.softmax(logits, 1).numpy()
        return p.argmax(1), p

    def sel(out, ids):
        return out[ids].squeeze(-1) if out_dim == 1 else out[ids]

    best, best_state, best_ep, patience = -np.inf, None, 0, 0
    key = None
    for ep in range(1, epochs + 1):
        if run.cancel:
            raise _Cancelled()
        t0 = time.time()
        model.train()
        for c in model.convs:
            c.capture = False
        opt.zero_grad()
        out = model(xd, ei)
        loss = loss_fn(sel(out, trt), target[trt])
        loss.backward()
        gnorm = float(sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5)
        opt.step()
        model.eval()
        for c in model.convs:
            c.capture = True
        with torch.no_grad():
            out = model(xd, ei)
            vloss = float(loss_fn(sel(out, vat), target[vat]))
            ptr, prtr = predict(out[trt])
            pva, prva = predict(out[vat])
        mtr = _metrics(task, y[tr], ptr, prtr, n_classes)
        mva = _metrics(task, y[va], pva, prva, n_classes)
        key = key or ("r2" if task == "regression" else ("auc_roc" if "auc_roc" in mva else "f1"))
        shares = _attention_share(model, ei, n_rec)
        prior = [{"__".join(et.split("__")): float(p.mean()) for et, p in conv.p_rel.items()} for conv in model.convs]
        rec = {"epoch": ep, "train_loss": round(float(loss), 5), "val_loss": round(vloss, 5),
               "train_metric": round(mtr[key], 5), "val_metric": round(mva[key], 5), "metric": key,
               "grad_norm": round(gnorm, 4), "time": round(time.time() - t0, 3),
               "share": [{k: round(v, 4) for k, v in s.items()} for s in shares],
               "prior": [{k: round(v, 4) for k, v in p.items()} for p in prior]}
        run.epochs.append(rec)
        run.result["live_layers"] = {"share": rec["share"], "prior": rec["prior"], "epoch": ep}
        if ep == 1 or ep % 5 == 0:
            run.log(f"Епоха {ep}/{epochs}, втрати {float(loss):.4f} / {vloss:.4f}, {_metric_label(key)} {mtr[key]:.4f} / {mva[key]:.4f}")
        if mva[key] > best:
            best, best_ep, patience = mva[key], ep, 0
            best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 15:
                run.log(f"Раннє зупинення на епосі {ep}, найкраща епоха {best_ep}", "warning")
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = model(xd, ei)
    all_pred, all_proba = predict(out)
    pte = all_pred[te]
    prte = all_proba[te] if all_proba is not None else None
    test = _metrics(task, y[te], pte, prte, n_classes)
    run.log(f"HGT найкраща епоха {best_ep}, {_metric_label(key)} на валідації {best:.4f}, на тесті {test[key]:.4f}", "success")
    return {"name": "Графова модель HGT", "params": int(nparams), "best_epoch": best_ep, "epochs_run": len(run.epochs),
            "best_val": float(best), "test": test, "pred": pte, "proba": prte, "model": model,
            "all_pred": all_pred, "all_proba": all_proba, "hidden": hidden, "heads": heads, "layers": n_layers,
            "out_dim": out_dim, "ymu": ymu, "ysd": ysd}


def _analyze_layers(run, g, gnn, X, y, tr, te, task, classes, fnames):
    """Що відбувається на кожному шарі. Ваги зв'язків (апріорні p_rel), розподіл уваги
    за типами ребер, ворота пропуску, проєкція представлень записів і їх лінійна роздільність,
    внесок ознак (градієнт), приклади підграфів з вагами уваги кожного ребра."""
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge

    model, data = gnn["model"], g["data"]
    xd, ei = data.x_dict, data.edge_index_dict
    keys = list(ei.keys())
    n_rec = len(X)
    model.eval()
    model.keep_layers = True
    for c in model.convs:
        c.capture = True
    with torch.no_grad():
        model(xd, ei)
    reps = model.layer_out
    model.keep_layers = False
    pts = np.random.RandomState(3).choice(n_rec, min(n_rec, 700), replace=False)
    color = y if task == "classification" else y
    layers = []
    for li, H in enumerate(reps):
        Hn = H.numpy()
        info: dict[str, Any] = {"index": li, "title": "Вхідна проєкція" if li == 0 else f"Шар HGT {li}",
                                "dim": int(Hn.shape[1]), "norm": round(float(np.linalg.norm(Hn, axis=1).mean()), 4),
                                "active": round(float((Hn > 0).mean()), 4)}
        try:
            Z = PCA(n_components=2, random_state=0).fit_transform(Hn[pts])
            info["projection"] = [{"x": round(float(Z[i, 0]), 4), "y": round(float(Z[i, 1]), 4),
                                   "c": jsonable(color[p])} for i, p in enumerate(pts)]
        except Exception:
            info["projection"] = []
        sub_tr = tr[:4000]
        if task == "classification":
            probe = LogisticRegression(max_iter=500).fit(Hn[sub_tr], y[sub_tr])
            info["probe"] = round(float(probe.score(Hn[te], y[te])), 4)
            info["probe_label"] = "Точність лінійного зонда"
        else:
            probe = Ridge().fit(Hn[sub_tr], y[sub_tr])
            info["probe"] = round(float(probe.score(Hn[te], y[te])), 4)
            info["probe_label"] = "R² лінійного зонда"
        if li > 0:
            conv = model.convs[li - 1]
            info["prior"] = [{"edge": et, "value": round(float(p.mean()), 4), "heads": [round(float(v), 4) for v in p.view(-1)]}
                             for et, p in conv.p_rel.items()]
            info["skip"] = [{"node": nt, "value": round(float(torch.sigmoid(p).item()), 4)} for nt, p in conv.skip.items()]
            a = conv.last_alpha.mean(1).numpy()
            off, stats = 0, []
            for et in keys:
                m = ei[et].shape[1]
                seg = a[off:off + m]
                if len(seg):
                    hist, edges = np.histogram(seg, bins=12, range=(0, max(float(seg.max()), 1e-6)))
                    stats.append({"edge": "__".join(et), "dst": et[2], "mean": round(float(seg.mean()), 5),
                                  "max": round(float(seg.max()), 5), "std": round(float(seg.std()), 5),
                                  "share": round(float(seg.sum()) / max(data[et[2]].num_nodes, 1), 4),
                                  "hist": [{"x": round(float((edges[i] + edges[i + 1]) / 2), 4), "count": int(c)} for i, c in enumerate(hist)]})
                off += m
            info["attention"] = stats
        layers.append(info)
        run.log(f"{info['title']}, {info['probe_label'].lower()} {info['probe']:.4f}, середня норма {info['norm']:.3f}")

    # внесок ознак через градієнт
    xr = xd["record"].clone().requires_grad_(True)
    xd2 = dict(xd)
    xd2["record"] = xr
    out = model(xd2, ei)
    target_out = out[torch.tensor(te)]
    target_out.sum().backward() if target_out.dim() == 1 or target_out.shape[1] == 1 else target_out.max(1).values.sum().backward()
    grad = xr.grad.abs()[torch.tensor(te)].mean(0).numpy()
    order = np.argsort(-grad)[:20]
    saliency = [{"feature": fnames[i], "value": round(float(grad[i]), 6)} for i in order]
    W = model.proj["record"].weight.detach().abs().mean(0).numpy()
    order2 = np.argsort(-W)[:20]
    proj_w = [{"feature": fnames[i], "value": round(float(W[i]), 6)} for i in order2]
    run.log("Найбільший внесок ознак за градієнтом " + ", ".join(f"{s['feature']}" for s in saliency[:5]))

    # приклади підграфів навколо тестових записів
    with torch.no_grad():
        for c in model.convs:
            c.capture = True
        model(xd, ei)
    alphas = [c.last_alpha.mean(1).numpy() for c in model.convs]
    offsets, off = {}, 0
    for et in keys:
        offsets[et] = off
        off += ei[et].shape[1]
    examples = []
    pred = gnn["all_pred"]
    proba = gnn["all_proba"]
    for rid in te[:6]:
        nodes = [{"id": f"record:{rid}", "type": "record", "label": f"Запис {rid}", "center": True}]
        edges = []
        for et in keys:
            if et[2] != "record":
                continue
            eidx = ei[et].numpy()
            pos = np.where(eidx[1] == rid)[0]
            for p in pos:
                s = int(eidx[0, p])
                nid = f"{et[0]}:{s}"
                if et[0] == "record":
                    lab = f"Запис {s}"
                else:
                    nm = g["names"].get(et[0], [])
                    col = next((t["source"] for t in g["stats"]["node_types"] if t["type"] == et[0]), et[0])
                    lab = f"{col} = {nm[s] if s < len(nm) else s}"
                if not any(n_["id"] == nid for n_ in nodes):
                    nodes.append({"id": nid, "type": et[0], "label": lab})
                edges.append({"source": nid, "target": f"record:{rid}", "rel": et[1], "edge": "__".join(et),
                              "w": [round(float(al[offsets[et] + p]), 5) for al in alphas]})
        if task == "classification":
            info = {"true": classes[int(y[rid])], "pred": classes[int(pred[rid])]}
            if proba is not None:
                info["proba"] = round(float(proba[rid].max()), 4)
        else:
            info = {"true": round(float(y[rid]), 4), "pred": round(float(pred[rid]), 4)}
        examples.append({"record": int(rid), "nodes": nodes, "edges": edges, **info,
                         "features": [{"feature": fnames[i], "value": round(float(X[rid, i]), 3)} for i in np.argsort(-np.abs(X[rid]))[:8]]})

    hist_prior = [{"epoch": e["epoch"], **{f"L{li + 1}·{k}": v for li, p in enumerate(e["prior"]) for k, v in p.items()}} for e in run.epochs]
    hist_share = [{"epoch": e["epoch"], **{f"L{li + 1}·{k}": v for li, p in enumerate(e["share"]) for k, v in p.items()}} for e in run.epochs]
    return {"layers": layers, "saliency": saliency, "proj_weights": proj_w, "examples": examples,
            "prior_history": hist_prior, "share_history": hist_share,
            "edge_keys": ["__".join(et) for et in keys], "n_layers": len(model.convs)}


def _evaluate_all(run, baselines, gnn, y, te, task, classes, ees_vals):
    from sklearn import metrics as M
    allm = baselines + [{"name": gnn["name"], "test": gnn["test"], "pred": gnn["pred"], "proba": gnn["proba"]}]
    metric = "r2" if task == "regression" else ("auc_roc" if all("auc_roc" in m["test"] for m in allm) else "f1")
    best = max(allm, key=lambda m: m["test"][metric])
    yt = y[te]
    out = {"metric": metric, "best": best["name"], "best_value": best["test"][metric],
           "comparison": [{"name": m["name"], **{k: jsonable(v) for k, v in m["test"].items()}} for m in allm],
           "importance": next((m.get("importance") for m in baselines if m["name"] in ("XGBoost", "Випадковий ліс") and m.get("importance")), None)}
    if task == "classification":
        nc = len(classes)
        out["confusion"] = {m["name"]: M.confusion_matrix(yt, m["pred"], labels=list(range(nc))).tolist() for m in allm}
        if nc == 2:
            rocs = {}
            for m in allm:
                if m["proba"] is None:
                    continue
                fpr, tpr, _ = M.roc_curve(yt, m["proba"][:, 1])
                step = max(1, len(fpr) // 80)
                rocs[m["name"]] = [{"fpr": round(float(a), 4), "tpr": round(float(b), 4)} for a, b in zip(fpr[::step], tpr[::step])] + [{"fpr": 1.0, "tpr": 1.0}]
            out["roc"] = rocs
        rep = M.classification_report(yt, best["pred"], labels=list(range(nc)), target_names=[str(c) for c in classes],
                                      output_dict=True, zero_division=0)
        out["report"] = [{"class": c, **{k: round(float(v), 4) for k, v in rep[str(c)].items()}} for c in classes]
        if ees_vals is not None:
            e = ees_vals["ees"].values
            out["ees_by_class"] = [{"class": classes[i], "mean": round(float(e[y == i].mean()), 4), "count": int((y == i).sum())}
                                   for i in range(nc) if (y == i).any()]
            run.log("Середній EES за класами " + ", ".join(f"{r['class']} {r['mean']:.3f}" for r in out["ees_by_class"]))
    else:
        pts = np.random.RandomState(0).choice(len(yt), min(len(yt), 600), replace=False)
        out["scatter"] = [{"y": float(yt[i]), "pred": float(best["pred"][i])} for i in pts]
        res = best["pred"] - yt
        counts, edges = np.histogram(res, bins=25)
        out["residuals"] = [{"x": round(float((edges[i] + edges[i + 1]) / 2), 4), "count": int(c)} for i, c in enumerate(counts)]
        if ees_vals is not None:
            e = ees_vals["ees"].values
            out["ees_target_corr"] = round(float(np.corrcoef(e, y)[0, 1]), 4) if np.std(e) > 0 else None
    for m in allm:
        run.log(f"Тест «{m['name']}» " + ", ".join(f"{_metric_label(k)} {v:.4f}" for k, v in m["test"].items() if k != "time"))
    run.log(f"Найкраща модель «{best['name']}» за {_metric_label(metric)}", "success")
    return out
