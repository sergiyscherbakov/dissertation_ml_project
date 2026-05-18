"""
Multi-seed evaluation for Schema GNN v9.
Runs training with 5 seeds and reports mean ± std for AUC, F1, Accuracy.
"""
import subprocess, json, sys, statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
SEEDS        = [42, 7, 123, 256, 999]
SCRIPT       = PROJECT_ROOT / "scripts" / "train_gat_hetero_v9.py"

results = []

for i, seed in enumerate(SEEDS):
    print(f"\n{'='*60}")
    print(f"  RUN {i+1}/{len(SEEDS)}  —  seed={seed}")
    print(f"{'='*60}")
    sys.stdout.flush()

    env_patch = f"""
import builtins as _b
_orig_main = None

import scripts.train_gat_hetero_v9 as _m
"""

    # Patch seed by passing as env var; script reads sys.argv[1] if present
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(seed)],
        capture_output=False,
        text=True
    )

    out_file = RESULTS_DIR / "schema_gnn_v9_test_results.json"
    if not out_file.exists():
        print(f"  ERROR: result file not found after seed={seed}")
        continue

    with open(out_file) as f:
        r = json.load(f)

    entry = {
        "seed":     seed,
        "auc_roc":  r["auc_roc"],
        "f1":       r["f1"],
        "accuracy": r["accuracy"],
    }
    results.append(entry)
    print(f"\n  seed={seed}  AUC={entry['auc_roc']:.4f}  F1={entry['f1']:.4f}  Acc={entry['accuracy']:.4f}")
    sys.stdout.flush()

    # Save per-seed result
    per_seed_file = RESULTS_DIR / f"schema_gnn_v9_seed{seed}_results.json"
    per_seed_file.write_text(json.dumps(r, indent=2))

print(f"\n{'='*60}")
print("  MULTI-SEED SUMMARY")
print(f"{'='*60}")

if len(results) < 2:
    print("Not enough runs to compute statistics.")
    sys.exit(1)

aucs = [r["auc_roc"]  for r in results]
f1s  = [r["f1"]       for r in results]
accs = [r["accuracy"] for r in results]

summary = {
    "seeds": SEEDS,
    "runs":  results,
    "auc_roc": {
        "mean": statistics.mean(aucs),
        "std":  statistics.stdev(aucs),
        "min":  min(aucs),
        "max":  max(aucs),
    },
    "f1": {
        "mean": statistics.mean(f1s),
        "std":  statistics.stdev(f1s),
        "min":  min(f1s),
        "max":  max(f1s),
    },
    "accuracy": {
        "mean": statistics.mean(accs),
        "std":  statistics.stdev(accs),
        "min":  min(accs),
        "max":  max(accs),
    },
}

out = RESULTS_DIR / "schema_gnn_v9_multiseed.json"
out.write_text(json.dumps(summary, indent=2))

print(f"\n  AUC-ROC : {summary['auc_roc']['mean']:.4f} ± {summary['auc_roc']['std']:.4f}")
print(f"  F1      : {summary['f1']['mean']:.4f} ± {summary['f1']['std']:.4f}")
print(f"  Accuracy: {summary['accuracy']['mean']:.4f} ± {summary['accuracy']['std']:.4f}")
print(f"\n  Saved → {out}")
