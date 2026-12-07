#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 4 评测指标与统计分析工具。
子命令：summarize / calibration / significance / confusion / boundary / stratified / efficiency
兼容三类 jsonl：Phase 1（probs 为 list 或 dict）、M2-T1（字母键）、M2-T2（数字键，真值 join CSV）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import ANALYSIS_DIR, CSV_PATH, METRICS_CSV, RAW_DIR, REPO_ROOT
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = REPO_ROOT
RAW = RAW_DIR
OUT = ANALYSIS_DIR
DATA_CSV = CSV_PATH
CLASSES = ["01_门神武将", "02_童子娃娃", "03_仕女美人", "04_文官神像", "05_戏曲故事", "06_瑞兽其他"]
LETTERS = "abcdef"
SCORE = pd.read_csv(DATA_CSV, encoding="utf-8-sig").set_index("新文件名")["视觉质量1-5"].astype(int).to_dict()

def truth_score(relpath):
    return SCORE[Path(relpath).name]

def load_rows(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    name = path.name
    is_t2 = "_t2_" in name
    out = []
    for r in rows:
        if is_t2:
            p = r.get("probs", {})
            vec = [float(p.get(str(d), 0.0)) for d in range(6)]
            s = sum(vec) or 1.0
            out.append({"relpath": r["relpath"], "y_true": truth_score(r["relpath"]),
                        "y_pred": int(r.get("y_pred", max(1, min(5, int(np.argmax(vec)))))),
                        "probs": [v / s for v in vec], "t2": True, "raw": r})
        else:
            p = r["probs"]
            vec = ([float(p[k]) for k in LETTERS] if isinstance(p, dict) and "a" in p
                   else ([float(p[c]) for c in CLASSES] if isinstance(p, dict) and CLASSES[0] in p
                         else [float(x) for x in p]))
            out.append({"relpath": r["relpath"], "y_true": int(r["y_true"]),
                        "y_pred": int(r["y_pred"] if "y_pred" in r else np.argmax(vec)),
                        "probs": vec, "t2": False, "raw": r})
    return out

def iter_pred_files(*, val=False):
    for p in sorted(RAW.glob("pred_*.jsonl")):
        if not val and p.stem.endswith("_val"):
            continue
        yield p

def ece_brier(rows):
    P = np.array([r["probs"] for r in rows])
    y = np.array([r["y_true"] for r in rows])
    yhat = np.array([r["y_pred"] for r in rows])
    conf = P.max(1)
    k = P.shape[1]
    if k == 6 and set(np.unique(y)) <= set(range(6)) and not rows[0]["t2"]:
        correct = (yhat == y).astype(float)
        onehot = np.eye(k)[np.clip(y, 0, k - 1)]
        brier = float(np.mean(((P - onehot) ** 2).sum(1)))
    else:  # T2 或非标准标签：ECE 按 |pred-true|<=0 计正确
        correct = (np.abs(yhat - y) == 0).astype(float)
        brier = float(np.mean([(r["y_pred"] - r["y_true"]) ** 2 for r in rows]))
    e = 0.0
    edges = np.linspace(0, 1, 16)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return round(float(e), 4), round(brier, 4)

def macro_f1_acc(rows):
    y = [r["y_true"] for r in rows]
    p = [r["y_pred"] for r in rows]
    return f1_score(y, p, average="macro"), accuracy_score(y, p)

def cmd_summarize():
    lines = ["| 文件 | 任务 | macro-F1/MAE | acc | ECE | Brier | n |", "|---|---|---|---|---|---|---|"]
    table = []
    for p in iter_pred_files():
        rows = load_rows(p)
        t2 = rows[0]["t2"]
        e, b = ece_brier(rows)
        if t2:
            mae = float(np.mean([abs(r["y_pred"] - r["y_true"]) for r in rows]))
            m1, m2 = f"{mae:.4f}", "-"
        else:
            m1, m2 = (f"{x:.4f}" for x in macro_f1_acc(rows))
        table.append({"file": p.name, "t2": t2, "metric": m1, "acc": m2, "ece": e, "brier": b, "n": len(rows)})
        lines.append(f"| {p.name} | {'T2' if t2 else 'T1'} | {m1} | {m2} | {e} | {b} | {len(rows)} |")
    pd.DataFrame(table).to_csv(OUT / "summary_table.csv", index=False)
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

def cmd_calibration():
    recs = []
    for p in iter_pred_files():
        rows = load_rows(p)
        e, b = ece_brier(rows)
        recs.append({"file": p.name, "ece15": e, "brier": b})
    pd.DataFrame(recs).to_csv(OUT / "calibration.csv", index=False)
    print(pd.DataFrame(recs).to_string(index=False))

def _pair(rows_a, rows_b, metric):
    """bootstrap(10k, seed=0) 两条件指标差 CI；metric: 'f1' or 'mae'"""
    assert [r["relpath"] for r in rows_a] == [r["relpath"] for r in rows_b]
    n = len(rows_a)
    idx = np.arange(n)
    diffs = []
    rng = np.random.default_rng(0)
    for _ in range(10000):
        s = rng.choice(idx, n, replace=True)
        A = [rows_a[i] for i in s]
        B = [rows_b[i] for i in s]
        if metric == "f1":
            va = f1_score([r["y_true"] for r in A], [r["y_pred"] for r in A], average="macro", zero_division=0)
            vb = f1_score([r["y_true"] for r in B], [r["y_pred"] for r in B], average="macro", zero_division=0)
            diffs.append(va - vb)
        else:
            va = np.mean([abs(r["y_pred"] - r["y_true"]) for r in A])
            vb = np.mean([abs(r["y_pred"] - r["y_true"]) for r in B])
            diffs.append(vb - va)  # MAE 越小越好，取 B−A 使正数=B 更差
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

def mcnemar(rows_a, rows_b):
    from scipy.stats import binomtest
    a_ok = np.array([r["y_pred"] == r["y_true"] for r in rows_a])
    b_ok = np.array([r["y_pred"] == r["y_true"] for r in rows_b])
    n01 = int(((~a_ok) & b_ok).sum())
    n10 = int((a_ok & (~b_ok)).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue * 1.0
    return n01, n10, round(float(p), 5)

def cmd_significance(pairs):
    recs = []
    for a, b in pairs:
        fa = next(iter_pred_files()) if False else None
        pa = RAW / a
        pb = RAW / b
        if not (pa.exists() and pb.exists()):
            print(f"[skip] {a} 或 {b} 不存在"); continue
        A, B = load_rows(pa), load_rows(pb)
        metric = "mae" if A[0]["t2"] else "f1"
        lo, hi = _pair(A, B, metric)
        n01, n10, p = mcnemar(A, B)
        recs.append({"a": a, "b": b, "metric": metric, "boot_lo": round(lo, 4), "boot_hi": round(hi, 4),
                     "mcnemar_n01": n01, "mcnemar_n10": n10, "p": p})
        print(recs[-1])
    pd.DataFrame(recs).to_csv(OUT / "significance.csv", index=False)

def cmd_confusion():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in iter_pred_files():
        rows = load_rows(p)
        if rows[0]["t2"]:
            continue
        labels = sorted({r["y_true"] for r in rows} | {r["y_pred"] for r in rows})
        cm = confusion_matrix([r["y_true"] for r in rows], [r["y_pred"] for r in rows], labels=labels)
        pd.DataFrame(cm, index=[CLASSES[i] if i < 6 else i for i in labels],
                     columns=[CLASSES[i] if i < 6 else i for i in labels]).to_csv(OUT / f"confusion_{p.stem}.csv")
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        short = [c.split("_", 1)[1] for c in CLASSES]
        ax.set_xticklabels([short[i] if i < 6 else str(i) for i in labels], rotation=45, ha="right")
        ax.set_yticklabels([short[i] if i < 6 else str(i) for i in labels])
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im); ax.set_xlabel("pred"); ax.set_ylabel("true"); ax.set_title(p.stem)
        fig.tight_layout(); fig.savefig(OUT / f"confusion_{p.stem}.png", dpi=200); plt.close(fig)
    print("混淆矩阵已输出 analysis/confusion_*")

BOUNDARY = ["IMG20260430115712", "IMG20260430152339", "IMG20260430153050", "IMG20260430144355"]

def cmd_boundary():
    recs = []
    for p in sorted(RAW.glob("pred_*.jsonl")):  # 含 val（边界样本多在 val），t2 无类别语义跳过
        if "_t2_" in p.name:
            continue
        for r in load_rows(p):
            if any(k in r["relpath"] for k in BOUNDARY):
                recs.append({"file": p.name, "relpath": r["relpath"],
                             "true": CLASSES[r["y_true"]], "pred": CLASSES[r["y_pred"]],
                             "p_true": round(r["probs"][r["y_true"]], 3),
                             "p_pred": round(r["probs"][r["y_pred"]], 3)})
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "boundary_cases.csv", index=False)
    print(df.to_string(index=False) if len(df) else "无边界样本记录")

def cmd_stratified():
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig").set_index("新文件名")
    recs = []
    for p in iter_pred_files():
        if "_art_" in p.name:
            continue
        rows = load_rows(p)
        if rows[0]["t2"]:
            continue
        for tag, sel in [("defect", lambda n: df.loc[n, "缺陷扣分"] > 0),
                         ("no_defect", lambda n: df.loc[n, "缺陷扣分"] == 0),
                         ("q_low", lambda n: df.loc[n, "视觉质量1-5"] <= 3),
                         ("q_high", lambda n: df.loc[n, "视觉质量1-5"] >= 4)]:
            sub = [r for r in rows if Path(r["relpath"]).name in df.index and sel(Path(r["relpath"]).name)]
            if not sub:
                continue
            f1, acc = macro_f1_acc(sub)
            recs.append({"file": p.name, "stratum": tag, "n": len(sub),
                         "macro_f1": round(f1, 4), "acc": round(acc, 4)})
    pd.DataFrame(recs).to_csv(OUT / "stratified.csv", index=False)
    print(pd.DataFrame(recs).to_string(index=False))

def cmd_efficiency():
    m = pd.read_csv(METRICS_CSV)
    cols = [c for c in ["model", "cond", "task", "latency_mean_s", "latency_sd_s", "vram_peak_gb", "train_time_s"] if c in m.columns]
    m[cols].to_csv(OUT / "efficiency.csv", index=False)
    print(m[cols].to_string(index=False))

def cmd_tempscale():
    """val 拟合温度 T（最小化 NLL），test 上报告 ECE 前/后。T1 与 T2（数字分布）统一按 6 类 NLL。"""
    from scipy.optimize import minimize_scalar
    recs = []
    for p in sorted(RAW.glob("pred_*.jsonl")):
        if p.stem.endswith("_val") or "_t2_" in p.name or "seed4" in p.name or "seed43" in p.name:
            continue
        val_path = p.with_name(p.stem + "_val.jsonl")
        if not val_path.exists():
            continue
        A = load_rows(p)
        V = load_rows(val_path)
        for tag, rows in (("raw", A),):
            pass

        def nll(T, rows):
            s = 0.0
            for r in rows:
                logits = np.log(np.clip(np.array(r["probs"]), 1e-12, 1)) / T
            # 逐行计算（先循环外层构 logit）
            total = 0.0
            for r in rows:
                lg = np.log(np.clip(np.array(r["probs"]), 1e-12, 1)) / T
                lg = lg - lg.max()
                p_ = np.exp(lg); p_ /= p_.sum()
                total -= np.log(max(p_[r["y_true"]] if r["y_true"] < len(p_) else p_[-1], 1e-12))
            return total

        res = minimize_scalar(lambda T: nll(T, V), bounds=(0.05, 10), method="bounded")
        T = float(res.x)

        def ece_of(rows):
            conf = [max(r["probs"]) for r in rows]
            corr = [1 if r["y_pred"] == r["y_true"] else 0 for r in rows]
            e = 0.0
            edges = np.linspace(0, 1, 16)
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (np.array(conf) > lo) & (np.array(conf) <= hi) if lo > 0 else (np.array(conf) >= lo) & (np.array(conf) <= hi)
                if m.sum():
                    e += m.mean() * abs(np.array(conf)[m].mean() - np.array(corr)[m].mean())
            return round(float(e), 4)

        e_before = ece_of(A)
        for r in A:  # 应用 T 后的置信度重算 ECE（用缩放后分布的 max）
            lg = np.log(np.clip(np.array(r["probs"]), 1e-12, 1)) / T
            lg = lg - lg.max()
            q = np.exp(lg); q /= q.sum()
            r["probs"] = list(q)
        e_after = ece_of(A)
        recs.append({"file": p.name, "T": round(T, 3), "ece_before": e_before, "ece_after": e_after})
        print(recs[-1])
    pd.DataFrame(recs).to_csv(OUT / "tempscale.csv", index=False)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summarize"
    if cmd == "summarize":
        cmd_summarize()
    elif cmd == "calibration":
        cmd_calibration()
    elif cmd == "significance":
        pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(2, len(sys.argv), 2)]
        cmd_significance(pairs)
    elif cmd == "confusion":
        cmd_confusion()
    elif cmd == "boundary":
        cmd_boundary()
    elif cmd == "stratified":
        cmd_stratified()
    elif cmd == "efficiency":
        cmd_efficiency()
    elif cmd == "tempscale":
        cmd_tempscale()
    else:
        print("用法: analysis.py [summarize|calibration|significance f1 f2 ...|confusion|boundary|stratified|efficiency|tempscale]")
