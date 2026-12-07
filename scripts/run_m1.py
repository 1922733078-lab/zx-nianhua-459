#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 3: M1 = JEV-27B-VL GGUF Q4_K_M（llama-cpp-python）全网格评测。
网格与产物 schema 与 run_m2 完全一致（pred_m1_*），analysis.py 无需改动。
读出：首 token top-20 logprobs 中字母/数字变体概率（类内求和、跨类归一）；
      读出失败时回退到回答文本解析并计格式违规。
OOM/上下文预案：S/RS 档图像压 1024px（与 M2 保持一致）；n_ctx=16384。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, CSV_PATH, FEWSHOT_MANIFEST, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT,
)
import base64
import io
import json
import math
import time

import numpy as np
from PIL import Image

from dataset import CLASSES, EN_CLASS_NAMES, get_split, load_image_pil

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

MODEL_PATH = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
MMPROJ_PATH = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")

LETTERS = "abcdef"
N_CTX = 16384

T1_QUESTION = (
    "Which category does this print belong to? "
    + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
    + " Answer with the letter."
)
T2_QUESTION = (
    "Rate the photographic quality of this print on a 1-5 scale. "
    "Answer with a single digit."
)

def read(name):
    return (PROMPTS / name).read_text(encoding="utf-8").strip()

RULES_T1 = read("criteria_six_classes.txt") + "\n\n" + read("criteria_boundary_rules.txt")
RULES_T2 = read("criteria_quality_scale.txt")

T1_SYS = ("You are a six-class classification module. "
          "Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else.")
T2_SYS = ("You are a photograph quality rating module. "
          "Reply with exactly one digit (1-5) and nothing else.")

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def load_fewshot():
    manifest = json.loads(FEWSHOT_MANIFEST.read_text(encoding="utf-8"))
    import pandas as pd
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")
    t1_shots = [{"path": it["绝对路径"],
                 "caption": f"({LETTERS[CLASSES.index(it['类别'])]}) {EN_CLASS_NAMES[it['类别']]}"}
                for it in manifest["examples"]]
    seen, t2_shots = set(), []
    for it in manifest["examples"]:
        if it["类别"] in seen:
            continue
        seen.add(it["类别"])
        t2_shots.append({"path": it["绝对路径"],
                         "caption": f"Quality: {int(df.loc[it['新文件名'], '视觉质量1-5'])}/5"})
    return {"t1": t1_shots, "t2": t2_shots}

def build_messages(task, cond, target_url, shot_urls, fewshot):
    content = []
    if task == "t1":
        if cond in ("R", "RS"):
            content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES_T1 + "\n"})
        if cond in ("S", "RS"):
            content.append({"type": "text", "text": "Examples:"})
            for url, s in zip(shot_urls, fewshot["t1"]):
                content.append({"type": "image_url", "image_url": {"url": url}})
                content.append({"type": "text", "text": s["caption"]})
            content.append({"type": "text", "text": "Now the target print:"})
        content.append({"type": "image_url", "image_url": {"url": target_url}})
        content.append({"type": "text", "text": T1_QUESTION})
        return [{"role": "system", "content": T1_SYS}, {"role": "user", "content": content}]
    if cond in ("R", "RS"):
        content.append({"type": "text", "text": "Quality rating criteria:\n" + RULES_T2 + "\n"})
    if cond in ("S", "RS"):
        content.append({"type": "text", "text": "Examples:"})
        for url, s in zip(shot_urls, fewshot["t2"]):
            content.append({"type": "image_url", "image_url": {"url": url}})
            content.append({"type": "text", "text": s["caption"]})
        content.append({"type": "text", "text": "Now the target print:"})
    content.append({"type": "image_url", "image_url": {"url": target_url}})
    content.append({"type": "text", "text": T2_QUESTION})
    return [{"role": "system", "content": T2_SYS}, {"role": "user", "content": content}]

def readout_probs(out, kind):
    """从首 token top-20 logprobs 提取 6 类概率；失败返回 (None, answer_text)。"""
    choice0 = out["choices"][0]
    text = (choice0["message"]["content"] or "").strip()
    lp = choice0.get("logprobs") or {}
    content_lp = lp.get("content") or []
    if not content_lp:
        return None, text
    top = content_lp[0].get("top_logprobs") or []
    if not top:
        return None, text
    keys = LETTERS if kind == "t1" else [str(d) for d in range(6)]
    acc = {k: 0.0 for k in keys}
    for t in top:
        tok = t["token"].strip()
        p = math.exp(float(t["logprob"]))
        if kind == "t1" and len(tok) == 1 and tok in acc:
            acc[tok] += p
        elif kind == "t2" and tok in acc and len(tok) == 1:
            acc[tok] += p
        elif kind == "t1" and len(tok) >= 2 and tok[0] == "(" and tok[1] in acc:
            acc[tok[1]] += p
    s = sum(acc.values())
    if s <= 0:
        return None, text
    return [acc[k] / s for k in keys], text

def ece(conf, correct, bins=15):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)

def append_metrics(rows):
    import csv
    EXT = ["task", "ece", "brier", "mae", "pearson_r", "qwk", "latency_mean_s", "latency_sd_s"]
    existing, header = [], None
    if METRICS_CSV.exists():
        with open(METRICS_CSV, newline="", encoding="utf-8") as f:
            r = csv.reader(f); header = next(r); existing = [x for x in r]
    if header is None:
        header = ["model", "cond", "seed", "macro_f1", "acc", "per_class_f1", "n_test",
                  "train_time_s", "vram_peak_gb", "notes"]
    for col in EXT:
        if col not in header:
            header.append(col)
    existing = [x + [""] * (len(header) - len(x)) for x in existing]
    with open(METRICS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(existing)
        w.writerows([x + [""] * (len(header) - len(x)) for x in rows])

def main():
    import subprocess
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048, f"GPU 被占用 {used} MiB，需等 Phase 2 释放"

    import llama_cpp
    t0 = time.time()
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=MMPROJ_PATH, verbose=False)
    llm = llama_cpp.Llama(model_path=MODEL_PATH, n_gpu_layers=-1, n_ctx=N_CTX, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)
    print(f"[load] {time.time()-t0:.1f}s", flush=True)

    fewshot = load_fewshot()
    # 预生成示例 data URL（1024px，S/RS 口径）
    shot_urls_t1 = [data_url(cap(load_image_pil(s["path"]), 1024)) for s in fewshot["t1"]]
    shot_urls_t2 = [data_url(cap(load_image_pil(s["path"]), 1024)) for s in fewshot["t2"]]
    print(f"[prep] shots ready: t1={len(shot_urls_t1)} t2={len(shot_urls_t2)}", flush=True)

    metrics_rows = []
    for task in ("t1", "t2"):
        for cond in ("N", "R", "S", "RS"):
            for split, suffix in (("test", ""), ("val", "_val")):
                out_path = RAW / f"pred_m1_{task}_{cond}{suffix}.jsonl"
                recs = get_split(split)
                if out_path.exists() and sum(1 for _ in open(out_path)) == len(recs):
                    print(f"[skip] {out_path.name}", flush=True); continue
                n_violation = 0
                with open(out_path, "w", encoding="utf-8") as fout:
                    for k, rec in enumerate(recs):
                        side = 1024 if cond in ("S", "RS") else 1344
                        turl = data_url(cap(load_image_pil(rec["path"]), side))
                        surls = shot_urls_t1 if task == "t1" else shot_urls_t2
                        if cond in ("N", "R"):
                            surls = []
                        msgs = build_messages(task, cond, turl, surls, fewshot)
                        kw = dict(messages=msgs, max_tokens=8, temperature=0.0,
                                  logprobs=True, top_logprobs=20, enable_thinking=False)
                        t1 = time.time()
                        try:
                            out = handler(llama=llm, **kw)
                        except Exception:
                            kw.pop("logprobs"); kw.pop("top_logprobs")
                            out = handler(llama=llm, **kw)
                        lat = time.time() - t1
                        ps, text = readout_probs(out, task)
                        if ps is None:  # 回退：解析回答文本
                            n_violation += 1
                            ch = text.strip().lower()
                            if task == "t1":
                                idx = ch.find("(")
                                c = ch[idx + 1] if 0 <= idx < len(ch) - 1 else (ch[:1] or "x")
                                j = LETTERS.find(c)
                                ps = [1.0 if i == j else 0.0 for i in range(6)] if j >= 0 else [1 / 6] * 6
                            else:
                                d = next((int(c) for c in ch if c.isdigit() and 0 <= int(c) <= 5), 3)
                                ps = [1.0 if i == d else 0.0 for i in range(6)]
                        row = {"relpath": rec["relpath"], "split": split,
                               "y_true": rec["label"], "y_true_name": rec["class_name"],
                               "n_prompt_images": 1 + len(surls), "latency_s": round(lat, 3),
                               "answer_text": text[:20]}
                        if task == "t1":
                            row["probs"] = {LETTERS[i]: round(ps[i], 6) for i in range(6)}
                            row["y_pred"] = int(np.argmax(ps)); row["y_pred_name"] = CLASSES[int(np.argmax(ps))]
                        else:
                            row["probs"] = {str(d): round(ps[d], 6) for d in range(6)}
                            d = int(np.argmax(ps)); exp = sum(i * ps[i] for i in range(6))
                            row["digit_raw"] = d; row["digit_exp"] = round(exp, 4)
                            row["y_pred"] = max(1, min(5, d))
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n"); fout.flush()
                        if (k + 1) % 10 == 0 or k + 1 == len(recs):
                            print(f"[{task}/{cond}/{split}] {k+1}/{len(recs)} lat {lat:.2f}s", flush=True)
                # 指标
                rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
                lats = [r["latency_s"] for r in rows]
                mrow = ["m1", f"{task}_{cond}{suffix}", "1", "", "", "", str(len(rows)), "", "",
                        ("val 非独立" if split == "val" else "standard") + (f";格式回退{n_violation}" if n_violation else "")]
                ext = {"task": task, "latency_mean_s": round(float(np.mean(lats)), 3),
                       "latency_sd_s": round(float(np.std(lats)), 3)}
                if task == "t1":
                    from sklearn.metrics import accuracy_score, f1_score
                    y = [r["y_true"] for r in rows]; p = [r["y_pred"] for r in rows]
                    probs = [[r["probs"][LETTERS[i]] for i in range(6)] for r in rows]
                    conf = [max(x) for x in probs]; corr = [1 if a == b else 0 for a, b in zip(y, p)]
                    onehot = np.eye(6)[np.clip(y, 0, 5)]
                    mrow[3] = f"{f1_score(y, p, average='macro'):.4f}"
                    mrow[4] = f"{accuracy_score(y, p):.4f}"
                    mrow[5] = ";".join(f"{c}:{f1_score([1 if t==i else 0 for t in y],[1 if q==i else 0 for q in p],zero_division=0):.4f}(n={sum(1 for t in y if t==i)})" for i, c in enumerate(CLASSES))
                    ext.update(ece=round(ece(conf, corr), 4),
                               brier=round(float(np.mean(((np.array(probs) - onehot) ** 2).sum(1))), 4))
                else:
                    import pandas as pd
                    from sklearn.metrics import cohen_kappa_score
                    dfq = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")["视觉质量1-5"].astype(int)
                    yt = [int(dfq[Path(r["relpath"]).name]) for r in rows]
                    yp = [r["y_pred"] for r in rows]
                    ye = [max(1, min(5, round(r["digit_exp"]))) for r in rows]
                    probs = [[r["probs"][str(d)] for d in range(6)] for r in rows]
                    corr = [1 if a == b else 0 for a, b in zip(yt, yp)]
                    r_ = float(np.corrcoef(yt, yp)[0, 1]) if len(set(yt)) > 1 and len(set(yp)) > 1 else float("nan")
                    kap = float(cohen_kappa_score(yt, yp, weights="quadratic")) if len(set(yt)) > 1 and len(set(yp)) > 1 else float("nan")
                    mrow[3] = f"{np.mean([abs(a-b) for a,b in zip(yt,yp)]):.4f}"
                    mrow[5] = f"exp_round_MAE={np.mean([abs(a-b) for a,b in zip(yt,ye)]):.4f}"
                    ext.update(ece=round(ece([max(x) for x in probs], corr), 4),
                               mae=round(float(np.mean([abs(a - b) for a, b in zip(yt, yp)])), 4),
                               pearson_r=round(r_, 4) if not math.isnan(r_) else "",
                               qwk=round(kap, 4) if not math.isnan(kap) else "")
                while len(mrow) < 10:
                    mrow.append("")
                metrics_rows.append(mrow[:10] + [ext.get("task", ""), ext.get("ece", ""), ext.get("brier", ""),
                                                 ext.get("mae", ""), ext.get("pearson_r", ""), ext.get("qwk", ""),
                                                 ext.get("latency_mean_s", ""), ext.get("latency_sd_s", "")])
                print(f"[metrics] {task}/{cond}/{split} -> {mrow[3]}", flush=True)

    append_metrics(metrics_rows)
    print("[DONE] M1 全网格完成", flush=True)

if __name__ == "__main__":
    main()
