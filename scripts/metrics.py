# -*- coding: utf-8 -*-
"""分类指标与 JSONL 产物公共库。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import METRICS_CSV
import csv
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from dataset import CLASSES, IDX_TO_CLASS

METRICS_COLUMNS = [
    "model", "cond", "seed", "macro_f1", "acc", "per_class_f1",
    "n_test", "train_time_s", "vram_peak_gb", "notes",
]

def compute_metrics(y_true, y_pred):
    """macro-F1、accuracy、逐类 F1（附 n）。返回 dict。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1_per = f1_score(y_true, y_pred, labels=list(range(6)), average=None, zero_division=0)
    counts = [int((y_true == i).sum()) for i in range(6)]
    return {
        "macro_f1": float(np.mean(f1_per)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": [float(x) for x in f1_per],
        "per_class_n": counts,
    }

def per_class_f1_str(per_class_f1, per_class_n):
    """六类 F1 字符串（含各类 n；分号分隔避免逗号，CSV 无需引号转义歧义）。"""
    parts = [
        f"{IDX_TO_CLASS[i]}:{per_class_f1[i]:.4f}(n={per_class_n[i]})"
        for i in range(6)
    ]
    return ";".join(parts)

def write_pred_jsonl(path, records):
    """逐样本预测 JSONL：文件名、真值、预测、六类概率。写前断言行数=样本数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            probs = [round(float(p), 6) for p in rec["probs"]]
            assert abs(sum(probs) - 1.0) < 1e-3, f"概率未归一：{rec['relpath']}"
            f.write(json.dumps({
                "relpath": rec["relpath"],
                "split": rec.get("split", "test"),
                "y_true": int(rec["y_true"]),
                "y_true_name": IDX_TO_CLASS[int(rec["y_true"])],
                "y_pred": int(rec["y_pred"]),
                "y_pred_name": IDX_TO_CLASS[int(rec["y_pred"])],
                "probs": probs,
            }, ensure_ascii=False) + "\n")
    n_lines = sum(1 for _ in open(path, encoding="utf-8"))
    assert n_lines == len(records), f"{path}: {n_lines} 行 != {len(records)}"
    return n_lines

def append_metrics_row(model, cond, seed, macro_f1, acc, per_class_f1, per_class_n,
                       n_test, train_time_s, vram_peak_gb, notes=""):
    """追加一行到 metrics.csv（无则先写表头）。无空字段校验。"""
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    is_new = not METRICS_CSV.exists()
    row = {
        "model": model, "cond": cond, "seed": seed,
        "macro_f1": f"{macro_f1:.4f}", "acc": f"{acc:.4f}",
        "per_class_f1": per_class_f1_str(per_class_f1, per_class_n),
        "n_test": n_test, "train_time_s": f"{train_time_s:.1f}",
        "vram_peak_gb": f"{vram_peak_gb:.2f}", "notes": notes,
    }
    for k, v in row.items():
        assert str(v).strip() != "", f"metrics 行存在空字段：{k}"
    with open(METRICS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row

def read_metrics_csv():
    with open(METRICS_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))
