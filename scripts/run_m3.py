#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M3 = Qwen3-VL-30B-A3B-Instruct（GGUF Q4_K_M，同规模通用 VLM 基线，消混杂对照）。
网格（超集）：T1 × {N,R,S,RS,Rdef,Rbr} + T2 × {N,R,S,RS,S2,RS2}，各 × test/val = 24 文件。
栈与读出与 M1 完全一致（llama.cpp + 首 token top-20 logprobs），仅换权重路径。
运行须带 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, CSV_PATH, DATA_DIR, FEWSHOT_MANIFEST, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT,
)
import base64
import io
import json
import math
import subprocess
import time

import numpy as np
import pandas as pd
from PIL import Image

from dataset import CLASSES, EN_CLASS_NAMES, get_split, load_image_pil

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

GGUF = str(MODELS_DIR / "M3" / "Qwen3VL-30B-A3B-Q4_K_M.gguf")
MMPROJ = str(MODELS_DIR / "M3" / "mmproj-Q8_0.gguf")
LETTERS = "abcdef"

def read(name):
    return (PROMPTS / name).read_text(encoding="utf-8").strip()

RULES_T1 = read("criteria_six_classes.txt") + "\n\n" + read("criteria_boundary_rules.txt")
DEFS = read("criteria_six_classes.txt")
BRULES = read("criteria_boundary_rules.txt")
RULES_T2 = read("criteria_quality_scale.txt")

T1_QUESTION = ("Which category does this print belong to? "
               + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
               + " Answer with the letter.")
T2_QUESTION = ("Rate the photographic quality of this print on a 1-5 scale. "
               "Answer with a single digit.")
T1_SYS = ("You are a six-class classification module. "
          "Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else.")
T2_SYS = "You are a photograph quality rating module. Reply with exactly one digit (1-5) and nothing else."

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def durl(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def load_fewshot():
    manifest = json.loads(FEWSHOT_MANIFEST.read_text(encoding="utf-8"))
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")
    t1 = [{"path": it["绝对路径"],
           "cap": f"({LETTERS[CLASSES.index(it['类别'])]}) {EN_CLASS_NAMES[it['类别']]}"}
          for it in manifest["examples"]]
    seen, t2 = set(), []
    for it in manifest["examples"]:
        if it["类别"] in seen:
            continue
        seen.add(it["类别"])
        t2.append({"path": it["绝对路径"], "cap": f"Quality: {int(df.loc[it['新文件名'], '视觉质量1-5'])}/5"})
    # 量程分层（与 run_t2strat.stratified_shoots 相同规则）
    d = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    tr = d[(d["原始划分"] == "train") & (d["视觉质量1-5"].isin([3, 4, 5]))].copy()
    tr["_f"] = tr["新文件名"].str.slice(0, 3).astype(int)
    t2s = []
    for q in (3, 4, 5):
        g = tr[tr["视觉质量1-5"] == q].sort_values(["缺陷扣分", "_f"]).iloc[0]
        t2s.append({"path": str(DATA_DIR / g["类别"] / g["新文件名"]), "cap": f"Quality: {q}/5"})
    return t1, t2, t2s

def build_messages(task, cond, turl, surls, caps, sys_txt):
    content = []
    if task == "t1":
        if cond == "R" or cond == "RS":
            content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES_T1 + "\n"})
        elif cond == "Rdef":
            content.append({"type": "text", "text": "Expert category definitions:\n" + DEFS + "\n"})
        elif cond == "Rbr":
            content.append({"type": "text", "text": "Expert annotation rules:\n" + BRULES + "\n"})
        if cond in ("S", "RS"):
            content.append({"type": "text", "text": "Examples:"})
            for u, cp in zip(surls, caps):
                content.append({"type": "image_url", "image_url": {"url": u}})
                content.append({"type": "text", "text": cp})
            content.append({"type": "text", "text": "Now the target print:"})
        content.append({"type": "image_url", "image_url": {"url": turl}})
        content.append({"type": "text", "text": T1_QUESTION})
        return [{"role": "system", "content": sys_txt}, {"role": "user", "content": content}]
    if cond in ("R", "RS", "RS2"):
        content.append({"type": "text", "text": "Quality rating criteria:\n" + RULES_T2 + "\n"})
    if cond in ("S", "RS"):
        content.append({"type": "text", "text": "Examples:"})
        for u, cp in zip(surls, caps):
            content.append({"type": "image_url", "image_url": {"url": u}})
            content.append({"type": "text", "text": cp})
        content.append({"type": "text", "text": "Now the target print:"})
    if cond in ("S2", "RS2"):
        content.append({"type": "text", "text": "Examples:"})
        for u, cp in zip(surls, caps):
            content.append({"type": "image_url", "image_url": {"url": u}})
            content.append({"type": "text", "text": cp})
        content.append({"type": "text", "text": "Now the target print:"})
    content.append({"type": "image_url", "image_url": {"url": turl}})
    content.append({"type": "text", "text": T2_QUESTION})
    return [{"role": "system", "content": sys_txt}, {"role": "user", "content": content}]

def readout(out, kind):
    choice0 = out["choices"][0]
    text = (choice0["message"]["content"] or "").strip()
    lp = (choice0.get("logprobs") or {}).get("content") or []
    if not lp:
        return None, text
    top = lp[0].get("top_logprobs") or []
    keys = LETTERS if kind == "t1" else [str(d) for d in range(6)]
    acc = {k: 0.0 for k in keys}
    for t in top:
        tok = t["token"].strip()
        p = math.exp(float(t["logprob"]))
        if kind == "t1":
            if len(tok) == 1 and tok in acc:
                acc[tok] += p
            elif len(tok) >= 2 and tok[0] == "(" and tok[1] in acc:
                acc[tok[1]] += p
        elif tok in acc and len(tok) == 1:
            acc[tok] += p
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
    for p in (GGUF, MMPROJ):
        assert Path(p).exists(), f"权重缺失：{p}"
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048, f"GPU 被占用 {used} MiB"

    import threading
    RUN_START = time.strftime("%F %T")
    vram_peak = [0]

    def poll():
        import subprocess as sp
        while not STOP[0]:
            try:
                mb = int(sp.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5).stdout.strip())
                vram_peak[0] = max(vram_peak[0], mb)
            except Exception:
                pass
            time.sleep(2)
    STOP = [False]
    threading.Thread(target=poll, daemon=True).start()

    import llama_cpp
    t0 = time.time()
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=MMPROJ, verbose=False)
    llm = llama_cpp.Llama(model_path=GGUF, n_gpu_layers=-1, n_ctx=24576, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)
    print(f"[load] {time.time()-t0:.1f}s", flush=True)

    t1_shots, t2_shots, t2s_shots = load_fewshot()
    urls = lambda shots, side: [durl(cap(load_image_pil(s["path"]), side)) for s in shots]
    SU = {"t1_S": urls(t1_shots, 1024), "t2_S": urls(t2_shots, 1024), "t2_S2": urls(t2s_shots, 1024)}
    print("[prep] shots ready", flush=True)

    metrics_rows = []
    for task in ("t1", "t2"):
        conds = ("N", "R", "S", "RS", "Rdef", "Rbr") if task == "t1" else ("N", "R", "S", "RS", "S2", "RS2")
        for cond in conds:
            for split, suffix in (("test", ""), ("val", "_val")):
                out_path = RAW / f"pred_m3_{task}_{cond}{suffix}.jsonl"
                recs = get_split(split)
                if out_path.exists() and sum(1 for _ in open(out_path)) == len(recs):
                    print(f"[skip] {out_path.name}", flush=True); continue
                with open(out_path, "w", encoding="utf-8") as fout:
                    for k, rec in enumerate(recs):
                        side = 1024 if cond in ("S", "RS", "S2", "RS2") else 1344
                        turl = durl(cap(load_image_pil(rec["path"]), side))
                        if task == "t1":
                            surls = SU["t1_S"] if cond in ("S", "RS") else []
                            caps = [s["cap"] for s in t1_shots]
                            msgs = build_messages("t1", cond, turl, surls, caps, T1_SYS)
                        else:
                            key = "t2_S" if cond in ("S", "RS") else ("t2_S2" if cond in ("S2", "RS2") else None)
                            shots = {"t2_S": t2_shots, "t2_S2": t2s_shots}[key] if key else []
                            surls = SU[key] if key else []
                            msgs = build_messages("t2", cond, turl, surls, [s["cap"] for s in shots], T2_SYS)
                        t1_ = time.time()
                        try:
                            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                                          logprobs=True, top_logprobs=20, enable_thinking=False)
                        except Exception:
                            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                                          enable_thinking=False)
                        lat = time.time() - t1_
                        ps, text = readout(out, task)
                        if ps is None:
                            ch = text.lower()
                            if task == "t1":
                                j = LETTERS.find(ch[:1])
                                ps = [1.0 if i == j else 0.0 for i in range(6)] if j >= 0 else [1/6]*6
                            else:
                                d = next((int(c) for c in ch if c.isdigit() and int(c) <= 5), 3)
                                ps = [1.0 if i == d else 0.0 for i in range(6)]
                        row = {"relpath": rec["relpath"], "split": split, "y_true": rec["label"],
                               "y_true_name": rec["class_name"], "n_prompt_images": 1 + len(surls),
                               "latency_s": round(lat, 3), "answer_text": text[:20]}
                        if task == "t1":
                            row["probs"] = {LETTERS[i]: round(ps[i], 6) for i in range(6)}
                            row["y_pred"] = int(np.argmax(ps))
                        else:
                            row["probs"] = {str(d): round(ps[d], 6) for d in range(6)}
                            d = int(np.argmax(ps)); exp = sum(i * ps[i] for i in range(6))
                            row["digit_raw"] = d; row["digit_exp"] = round(exp, 4)
                            row["y_pred"] = max(1, min(5, d))
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n"); fout.flush()
                        if (k + 1) % 10 == 0 or k + 1 == len(recs):
                            print(f"[m3/{task}/{cond}/{split}] {k+1}/{len(recs)}", flush=True)
                # ---- metrics ----
                from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
                rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
                lats = [r["latency_s"] for r in rows]
                note = ("val 非独立" if split == "val" else "standard") + ";M3 同规模基线"
                mrow = ["m3", f"{task}_{cond}{suffix}", "1", "", "", "", str(len(rows)), "",
                        f"{vram_peak[0]/1024:.1f}", note]
                ext = {"task": task, "latency_mean_s": round(float(np.mean(lats)), 3),
                       "latency_sd_s": round(float(np.std(lats)), 3)}
                if task == "t1":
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
                print(f"[metrics] m3 {task}/{cond}{suffix} -> {mrow[3]}", flush=True)

    append_metrics(metrics_rows)
    STOP[0] = True
    print(f"[DONE] M3 全网格完成 | 开始 {RUN_START} 结束 {time.strftime('%F %T')} | 显存峰值 {vram_peak[0]} MiB", flush=True)

if __name__ == "__main__":
    main()
