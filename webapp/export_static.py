"""Підготовка онлайн-версії без сервера обробки.

Скрипт звертається до локального бекенду (webapp/backend, uvicorn на 127.0.0.1:8765),
завантажує датасет, проганяє конвеєр з моделлю останньої версії і складає всі відповіді
API в статичні JSON, які читає фронтенд, зібраний з VITE_STATIC=1.

    python webapp/export_static.py <каталог датасету з csv і about.json> <каталог виходу data/>
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

API = "http://127.0.0.1:8765/api"
CONFIG = {"target": "match_label", "task": "classification", "epochs": 40, "hidden": 32, "heads": 4, "layers": 3,
          "knn": 6, "value_types": 3, "exclude": [], "ees_feature": True, "ees_map": None}
ORDER = ["pairs.csv", "candidates.csv", "vacancies.csv"]


def call(path: str, data: bytes | None = None, ctype: str | None = None, timeout: int = 600):
    req = urllib.request.Request(API + path, data=data, method="POST" if data is not None else "GET")
    if ctype:
        req.add_header("Content-Type", ctype)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def multipart(name: str, payload: bytes) -> tuple[bytes, str]:
    b = "----datasetboundary7f3a"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{name}\"\r\n"
            f"Content-Type: application/zip\r\n\r\n").encode() + payload + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def dump(out: Path, name: str, obj):
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main(src: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in ORDER:
            z.write(src / n, n)
    body, ct = multipart("jobs_dataset.zip", buf.getvalue())
    ds = call("/datasets", body, ct)
    print("датасет", ds["id"], [(p["index"], p["name"], p.get("rows")) for p in ds["parts"]])
    dump(out, "dataset.json", ds)
    pairs_idx = None
    for p in ds["parts"]:
        dump(out, f"part-{p['index']}.json", call(f"/datasets/{ds['id']}/parts/{p['index']}"))
        if p["kind"] == "table":
            rows = call(f"/datasets/{ds['id']}/parts/{p['index']}/rows?offset=0&limit=500")
            while len(rows["rows"]) < rows["total"]:
                nxt = call(f"/datasets/{ds['id']}/parts/{p['index']}/rows?offset={len(rows['rows'])}&limit=500")
                if not nxt["rows"]:
                    break
                rows["rows"] += nxt["rows"]
                rows["index"] += nxt["index"]
            rows["offset"] = 0
            rows["rows"] = [[round(v, 4) if isinstance(v, float) else v for v in r] for r in rows["rows"]]
            dump(out, f"rows-{p['index']}.json", rows)
            if p["name"].endswith("pairs.csv") or p["name"] == "pairs":
                pairs_idx = p["index"]
    if pairs_idx is None:
        pairs_idx = next(p["index"] for p in ds["parts"] if p["kind"] == "table")
    dump(out, "ees_roles.json", call("/ees/roles"))
    dump(out, "research.json", call("/research"))
    cfg = {**CONFIG, "dataset_id": ds["id"], "part": pairs_idx}
    dump(out, "config.json", cfg)
    rid = call("/runs", json.dumps(cfg).encode(), "application/json")["id"]
    t0 = time.time()
    while True:
        s = call(f"/runs/{rid}?since_log=0&since_epoch=0")
        print(f"\r{time.time() - t0:7.0f} с  {s['status']}  епох {s['epoch_total']}  " +
              next((x["title"] for x in s["stages"] if x["status"] == "running"), ""), end="", flush=True)
        if s["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(5)
    print()
    if s["status"] != "done":
        raise SystemExit(f"конвеєр завершився зі станом {s['status']}: {s.get('error')}")
    s["id"] = "static"
    dump(out, "run.json", s)
    about = src / "about.json"
    if about.exists():
        (out / "about.json").write_text(about.read_text(encoding="utf-8"), encoding="utf-8")
    print("готово", sorted(f.name for f in out.iterdir()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
