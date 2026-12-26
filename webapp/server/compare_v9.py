"""Порівняння навчання v9 на локальному ПК і на сервері.

    python webapp/server/compare_v9.py <result.json>   ->  webapp/server/v9_compare.md, webapp/server/v9_server_train.json
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if res["state"] != "done" or res.get("failed"):
    sys.exit(f"прогін не завершено: {res['state']} {res.get('error', '')} {res.get('failed', '')}")

one = HERE / "v9_server_train_1thread.json"
if one.exists():
    res["runs"]["cuda_42_t1"] = json.loads(one.read_text(encoding="utf-8"))["runs"]["cuda_42"]
loc = json.loads((HERE.parent / "v9_train.json").read_text(encoding="utf-8"))
log = (HERE.parent / "train_v9_200.log").read_text(encoding="utf-8")
sec = {int(m[1]): float(m[2]) for m in re.finditer(r"^\| (\d+) \|.*\| ([\d.]+) \|\s*$", log, re.M)}
runs = {"local": {"info": {"threads": 2}, "epochs": [{**e, "sec": sec[e["epoch"]]} for e in loc["epochs"]], "end": loc}}
for k, v in res["runs"].items():
    runs[k] = {"info": v[0], "epochs": [x for x in v if "epoch" in x], "end": v[-1]}
    assert v[-1].get("done") and len(runs[k]["epochs"]) == 200, k
names = {"local": "ПК, CPU, seed 42", "cuda_42_t1": "Сервер, GPU L40, seed 42, 1 потік CPU", "cuda_42": "Сервер, GPU L40, seed 42, 96 потоків CPU", "cpu_42": "Сервер, CPU, seed 42",
         "cuda_43": "Сервер, GPU, seed 43", "cuda_44": "Сервер, GPU, seed 44"}
order = [k for k in names if k in runs]
base = loc["seconds"]
o = ["# Навчання Schema GNN v9, 200 епох, ПК і сервер", "", "| Запуск | Потоків CPU | Загальний час, с | Середній час епохи, с | Прискорення | Найкраща епоха | Val AUC |",
     "|---|---|---|---|---|---|---|"]
for k in order:
    r = runs[k]; s = r["end"]["seconds"]
    o.append(f"| {names[k]} | {r['info']['threads']} | {s} | {sum(e['sec'] for e in r['epochs']) / 200:.2f} | {base / s:.1f} | {r['end']['best_epoch']} | {r['end']['best_val_auc']:.4f} |")
o += ["", "| Тестова метрика | " + " | ".join(names[k] for k in order) + " |", "|---" * (len(order) + 1) + "|"]
for m in ("accuracy", "f1", "precision", "recall", "auc_roc", "loss"):
    o.append(f"| {m} | " + " | ".join(f"{runs[k]['end']['test'][m]:.4f}" for k in order) + " |")
bench = HERE / "v9_server_bench.json"
if bench.exists():
    pc = sum(sec.values()) / 200
    o += ["", "## Окремий замір швидкості на сервері, по одній конфігурації, без першої епохи", "", "| Пристрій | Потоків CPU | Середній час епохи, с | Швидше за ПК, разів |", "|---|---|---|---|"]
    for b in json.loads(bench.read_text(encoding="utf-8")):
        s = sum(b["sec"][1:]) / len(b["sec"][1:])
        o.append(f"| {'GPU L40' if b['device'] == 'cuda' else 'CPU'} | {b['threads']} | {s:.2f} | {pc / s:.1f} |")
summary = "\n".join(o)
o += ["", "## Кожна епоха, seed 42", "", "| Епоха | ПК AUC train | ПК AUC val | ПК, с | GPU (1 потік) AUC train | GPU (1 потік) AUC val | GPU (1 потік), с | GPU (96 потоків) AUC train | GPU (96 потоків) AUC val | GPU (96 потоків), с | CPU сервера AUC train | CPU сервера AUC val | CPU сервера, с |", "|---" * 13 + "|"]
for t in zip(*(runs[k]["epochs"] for k in ("local", "cuda_42_t1", "cuda_42", "cpu_42"))):
    o.append(f"| {t[0]['epoch']} | " + " | ".join(f"{e['train_auc']:.4f} | {e['val_auc']:.4f} | {e['sec']:.2f}" for e in t) + " |")
(HERE / "v9_compare.md").write_text("\n".join(o) + "\n", encoding="utf-8")
(HERE / "v9_server_train.json").write_text(json.dumps({**res, "runs": {k: v for k, v in res["runs"].items() if k != "cuda_42_t1"}}, ensure_ascii=False), encoding="utf-8")
print(summary)
print({k: v for k, v in res.items() if k != "runs"}, {k: r["info"] for k, r in runs.items()}, {k: r["end"].get("gpu_mem_mb") for k, r in runs.items()})
