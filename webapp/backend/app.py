"""Бекенд вебінтерфейсу аналізу датасетів (FastAPI).

Запуск   python -m uvicorn app:app --port 8765   (з папки webapp/backend)
"""
from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pipeline
from profiling import infer_task, jsonable, profile_table, suggest_target
from readers import Part, read_any

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
STORAGE = ROOT / "storage"
STORAGE.mkdir(exist_ok=True)
DIST = ROOT.parent / "frontend" / "dist"
MAX_UPLOAD = 500 * 1024 * 1024

app = FastAPI(title="Аналіз датасетів", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DATASETS: dict[str, dict] = {}
RUNS: dict[str, pipeline.Run] = {}


def _part_summary(i: int, p: Part) -> dict:
    d = {"index": i, "name": p.name, "kind": p.kind, "source": p.source, "format": p.fmt, "note": p.note}
    if p.kind == "table" and p.df is not None:
        d.update({"rows": int(len(p.df)), "cols": int(p.df.shape[1])})
    if p.kind == "text":
        d["chars"] = len(p.text or "")
    if p.data is not None:
        d["bytes"] = len(p.data)
    return d


def _get_part(ds_id: str, idx: int) -> Part:
    ds = DATASETS.get(ds_id)
    if not ds:
        raise HTTPException(404, "Датасет не знайдено, завантажте файл ще раз")
    if not 0 <= idx < len(ds["parts"]):
        raise HTTPException(404, "Частину датасету не знайдено")
    return ds["parts"][idx]


@app.get("/api/health")
def health():
    return {"status": "ok", "datasets": len(DATASETS), "runs": len(RUNS)}


@app.post("/api/datasets")
async def upload(files: list[UploadFile] = File(...)):
    parts: list[Part] = []
    names, total = [], 0
    t0 = time.time()
    for f in files:
        raw = await f.read()
        total += len(raw)
        if total > MAX_UPLOAD:
            raise HTTPException(413, "Обсяг файлів перевищує 500 МБ")
        names.append(f.filename)
        (STORAGE / f"{uuid.uuid4().hex}_{Path(f.filename).name}").write_bytes(raw)
        parts += read_any(f.filename or "file", raw)
    if not parts:
        raise HTTPException(422, "У файлах не знайдено даних")
    return _register(parts, names, total, t0)


def _register(parts: list[Part], names: list[str], total: int, t0: float) -> dict:
    ds_id = uuid.uuid4().hex[:12]
    DATASETS[ds_id] = {"id": ds_id, "files": names, "size": total, "parts": parts, "profiles": {},
                       "created": time.time()}
    kinds: dict[str, int] = {}
    for p in parts:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    return {"id": ds_id, "files": names, "size": total, "read_time": round(time.time() - t0, 2),
            "kinds": kinds, "parts": [_part_summary(i, p) for i, p in enumerate(parts)]}


DEMO_DIR = PROJECT / "data" / "real"


@app.post("/api/datasets/demo")
def demo_dataset():
    """Датасет за замовчуванням: вакансії, резюме і пари з data/real."""
    t0 = time.time()
    parts: list[Part] = []
    names, total = [], 0
    for name in ("pairs.csv", "candidates.csv", "vacancies.csv"):
        f = DEMO_DIR / name
        if not f.exists():
            continue
        raw = f.read_bytes()
        total += len(raw)
        names.append(name)
        parts += read_any(name, raw)
    if not parts:
        raise HTTPException(404, "Датасет за замовчуванням не знайдено в data/real")
    return _register(parts, names, total, t0)


@app.get("/api/datasets/{ds_id}")
def dataset(ds_id: str):
    ds = DATASETS.get(ds_id)
    if not ds:
        raise HTTPException(404, "Датасет не знайдено")
    return {"id": ds_id, "files": ds["files"], "size": ds["size"],
            "parts": [_part_summary(i, p) for i, p in enumerate(ds["parts"])]}


@app.get("/api/datasets/{ds_id}/parts/{idx}")
def part_content(ds_id: str, idx: int):
    p = _get_part(ds_id, idx)
    out = _part_summary(idx, p)
    if p.kind == "table":
        prof = DATASETS[ds_id]["profiles"].get(idx)
        if prof is None:
            prof = profile_table(p.df)
            DATASETS[ds_id]["profiles"][idx] = prof
        out["profile"] = prof
        out["suggest"] = suggest_target(p.df, prof)
        out["meta"] = p.meta
    elif p.kind == "tree":
        out["tree"] = p.tree
    elif p.kind == "text":
        out["text"] = p.text
        out["meta"] = p.meta
    elif p.kind == "image":
        ext = p.fmt.lower().replace("jpg", "jpeg")
        mime = "image/svg+xml" if ext == "svg" else f"image/{ext}"
        out["image"] = f"data:{mime};base64,{base64.b64encode(p.data).decode()}"
    elif p.kind == "binary":
        b = p.data or b""
        out["hex"] = [{"offset": i, "hex": b[i:i + 16].hex(" "),
                       "ascii": "".join(chr(c) if 32 <= c < 127 else "." for c in b[i:i + 16])}
                      for i in range(0, min(len(b), 1024), 16)]
    return out


@app.get("/api/datasets/{ds_id}/parts/{idx}/rows")
def part_rows(ds_id: str, idx: int, offset: int = 0, limit: int = 50, sort: str | None = None,
              desc: bool = False, q: str | None = None):
    p = _get_part(ds_id, idx)
    if p.kind != "table":
        raise HTTPException(400, "Частина не є таблицею")
    df = p.df
    if q:
        mask = df.astype(str).apply(lambda s: s.str.contains(q, case=False, regex=False, na=False)).any(axis=1)
        df = df[mask]
    if sort and sort in df.columns:
        try:
            df = df.sort_values(sort, ascending=not desc, na_position="last")
        except TypeError:
            df = df.assign(_k=df[sort].astype(str)).sort_values("_k", ascending=not desc).drop(columns="_k")
    limit = max(1, min(limit, 500))
    page = df.iloc[offset:offset + limit]
    return {"total": int(len(df)), "offset": offset, "columns": [str(c) for c in df.columns],
            "rows": [[jsonable(v) for v in r] for r in page.itertuples(index=False, name=None)],
            "index": [int(i) if isinstance(i, (int,)) or str(i).isdigit() else str(i) for i in page.index]}


class RunConfig(BaseModel):
    dataset_id: str
    part: int
    target: str | None = None
    task: str | None = None
    epochs: int = 40
    hidden: int = 32
    heads: int = 4
    layers: int = 3
    knn: int = 6
    value_types: int = 3
    exclude: list[str] = []
    ees_map: dict[str, str | None] | None = None
    ees_feature: bool = True


@app.post("/api/runs")
def start_run(cfg: RunConfig):
    p = _get_part(cfg.dataset_id, cfg.part)
    if p.kind != "table" or p.df is None or p.df.empty:
        raise HTTPException(400, "Конвеєр запускається лише для непорожньої таблиці")
    if len(p.df) < 20:
        raise HTTPException(400, "Для конвеєра потрібно щонайменше 20 рядків")
    conf = cfg.model_dump()
    if cfg.target:
        if cfg.target not in p.df.columns:
            raise HTTPException(400, f"Стовпця «{cfg.target}» немає в таблиці")
        conf["task"] = cfg.task or infer_task(p.df[cfg.target])
    rid = uuid.uuid4().hex[:10]
    run = pipeline.Run(rid, p, conf)
    RUNS[rid] = run
    threading.Thread(target=pipeline.execute, args=(run,), daemon=True).start()
    return {"id": rid}


@app.get("/api/runs/{rid}")
def run_state(rid: str, since_log: int = 0, since_epoch: int = 0):
    run = RUNS.get(rid)
    if not run:
        raise HTTPException(404, "Запуск не знайдено")
    return json.loads(json.dumps(run.snapshot(since_log, since_epoch), default=jsonable))


@app.post("/api/runs/{rid}/cancel")
def run_cancel(rid: str):
    run = RUNS.get(rid)
    if not run:
        raise HTTPException(404, "Запуск не знайдено")
    run.cancel = True
    return {"ok": True}


@app.get("/api/runs/{rid}/export")
def run_export(rid: str):
    run = RUNS.get(rid)
    if not run or run.records is None:
        raise HTTPException(404, "Результатів для експорту ще немає")
    from fastapi.responses import Response
    csv = run.records.to_csv(index=False).encode("utf-8-sig")
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="results_{rid}.csv"'})


@app.get("/api/ees/roles")
def ees_roles():
    import ees as E
    return [{"role": r, "label": v[0]} for r, v in E.ROLES.items()]


# ───────────── результати дослідження дисертації ─────────────

VERSIONS = [
    ("v0", "Базова GAT", "Гомогенний GATConv", 0.5147, 0.688, 0.525, "1.47M"),
    ("v1", "Покращена GAT", "HeteroConv(GATConv)", 0.8193, 0.723, 0.749, None),
    ("v2", "Schema HGT", "HGTConv, 5 типів вузлів", 0.9181, 0.842, 0.835, "10.7M"),
    ("v3", "Повна схема", "HGTConv, 10 типів, 52/52 таблиць", 0.9093, 0.836, 0.831, "23.3M"),
    ("v4", "Без country і language", "HGTConv, 8 типів вузлів", 0.8951, 0.819, 0.816, "18.5M"),
    ("v5", "Протидія перенавчанню", "Маскування ознак, згладжування міток", 0.8999, 0.826, 0.821, "11.2M"),
    ("v6", "Збільшення ємності", "hidden=384, техніки v5", 0.9126, 0.842, 0.838, "22.6M"),
    ("v7", "Гібридний класифікатор", "Сирі ознаки в класифікаторі", 0.9156, 0.842, 0.835, "22.9M"),
    ("v8", "Жорстка регуляризація", "dropout=0.50, feat_mask=0.25", 0.9217, 0.855, 0.849, "22.9M"),
    ("v9", "Компактна (фінальна)", "hidden=128, heads=4", 0.9262, 0.860, 0.855, "2.87M"),
]


def _load(name: str):
    f = PROJECT / "results" / name
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/api/research")
def research():
    v9 = _load("schema_gnn_v9_epochs.json") or {}
    abl = _load("ablation_summary.json") or {}
    ms = _load("schema_gnn_v9_multiseed.json") or {}
    classic = []
    for fname, label in (("logreg_results.json", "Логістична регресія"), ("random_forest_results.json", "Випадковий ліс"),
                         ("xgboost_classical_results.json", "XGBoost")):
        d = _load(fname)
        if d and "test_metrics" in d:
            classic.append({"name": label, **d["test_metrics"]})
    return {
        "versions": [{"id": v, "name": n, "arch": a, "auc_roc": auc, "f1": f1, "accuracy": acc, "params": pr}
                     for v, n, a, auc, f1, acc, pr in VERSIONS],
        "v9": {"best_epoch": v9.get("best_epoch"), "best_val_auc": v9.get("best_val_auc"),
               "gap": v9.get("overfitting_gap_at_best"), "hyperparams": v9.get("hyperparams"),
               "test": v9.get("test_results"),
               "epochs": [{"epoch": e["epoch"], "train_auc": e["train"]["auc_roc"], "val_auc": e["val"]["auc_roc"],
                           "train_loss": e["train"]["loss"], "val_loss": e["val"]["loss"]} for e in v9.get("epochs", [])]},
        "ablation": [{"config": c.get("config_name"), "auc_roc": c.get("auc_roc"), "f1": c.get("f1"),
                      "gap": c.get("overfitting_gap")} for c in abl.get("configs", [])],
        "multiseed": ms,
        "classic": classic,
    }


# ───────────── статичний фронтенд ─────────────

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
