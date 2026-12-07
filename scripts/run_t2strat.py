#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T2 量程分层示例对照：t2_{S2,RS2} × {test,val} × {m1,m2}。
示例选择（确定性）：train 内按 视觉质量=3/4/5 各取 1 张（组内按 质量相同→缺陷扣分升序→新文件名升序）。
用法：python3 run_t2strat.py m2   或   python3 run_t2strat.py m1
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, CSV_PATH, DATA_DIR, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT,
)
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

M2_DIR = str(MODELS_DIR / "M2")
M1_GGUF = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
M1_MM = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")
LETTERS = "abcdef"
RULES_T2 = (PROMPTS / "criteria_quality_scale.txt").read_text(encoding="utf-8").strip()
T2_QUESTION = ("Rate the photographic quality of this print on a 1-5 scale. "
               "Answer with a single digit.")
T2_SYS = ("You are a photograph quality rating module. "
          "Reply with exactly one digit (1-5) and nothing else.")

def stratified_shots():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    tr = df[(df["原始划分"] == "train") & (df["视觉质量1-5"].isin([3, 4, 5]))].copy()
    tr["_f"] = tr["新文件名"].str.slice(0, 3).astype(int)
    shots = []
    for q in (3, 4, 5):
        g = tr[tr["视觉质量1-5"] == q].sort_values(["缺陷扣分", "_f"])
        row = g.iloc[0]
        shots.append({"新文件名": row["新文件名"], "类别": row["类别"], "质量": q})
    return shots

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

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

def metrics_block(model, cond, suffix, split, out_path):
    from sklearn.metrics import cohen_kappa_score
    rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
    lats = [r["latency_s"] for r in rows]
    dfq = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")["视觉质量1-5"].astype(int)
    yt = [int(dfq[Path(r["relpath"]).name]) for r in rows]
    yp = [r["y_pred"] for r in rows]
    ye = [max(1, min(5, round(r["digit_exp"]))) for r in rows]
    probs = [[r["probs"][str(d)] for d in range(6)] for r in rows]
    corr = [1 if a == b else 0 for a, b in zip(yt, yp)]
    r_ = float(np.corrcoef(yt, yp)[0, 1]) if len(set(yt)) > 1 and len(set(yp)) > 1 else float("nan")
    kap = float(cohen_kappa_score(yt, yp, weights="quadratic")) if len(set(yt)) > 1 and len(set(yp)) > 1 else float("nan")
    mrow = [model, f"t2_{cond}{suffix}", "1",
            f"{np.mean([abs(a-b) for a,b in zip(yt,yp)]):.4f}", "", 
            f"exp_round_MAE={np.mean([abs(a-b) for a,b in zip(yt,ye)]):.4f}",
            str(len(rows)), "", "",
            ("val 非独立" if split == "val" else "standard") + ";量程分层示例"]
    ext = {"task": "t2", "latency_mean_s": round(float(np.mean(lats)), 3),
           "latency_sd_s": round(float(np.std(lats)), 3),
           "ece": round(ece([max(x) for x in probs], corr), 4),
           "mae": round(float(np.mean([abs(a - b) for a, b in zip(yt, yp)])), 4),
           "pearson_r": round(r_, 4) if not math.isnan(r_) else "",
           "qwk": round(kap, 4) if not math.isnan(kap) else ""}
    while len(mrow) < 10:
        mrow.append("")
    return mrow[:10] + [ext.get("task", ""), ext.get("ece", ""), "", ext.get("mae", ""),
                        ext.get("pearson_r", ""), ext.get("qwk", ""),
                        ext.get("latency_mean_s", ""), ext.get("latency_sd_s", "")]

def run_m2(shots):
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    free, total = torch.cuda.mem_get_info()
    assert (total - free) / 1024**2 < 2048, "GPU 被占用"
    model = Qwen3VLForConditionalGeneration.from_pretrained(M2_DIR, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(M2_DIR)
    shot_imgs = [cap(load_image_pil(DATA_DIR / s["类别"] / s["新文件名"]), 1024) for s in shots]
    shot_caps = [f"Quality: {s['质量']}/5" for s in shots]

    def digit_probs(rec, with_rules):
        img = cap(load_image_pil(rec["path"]), 1024)
        content = []
        if with_rules:
            content.append({"type": "text", "text": "Quality rating criteria:\n" + RULES_T2 + "\n"})
        content.append({"type": "text", "text": "Examples:"})
        for im, cp in zip(shot_imgs, shot_caps):
            content.append({"type": "image", "image": im}); content.append({"type": "text", "text": cp})
        content.append({"type": "text", "text": "Now the target print:"})
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": T2_QUESTION})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=shot_imgs + [img], return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        ids = [processor.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(6)]
        total_lp = torch.logsumexp(torch.stack([logp[i] for i in ids]), dim=0)
        ps = [float(torch.exp(logp[i] - total_lp)) for i in ids]
        return ps

    for cond, with_rules in (("S2", False), ("RS2", True)):
        for split, suffix in (("test", ""), ("val", "_val")):
            out_path = RAW / f"pred_m2_t2_{cond}{suffix}.jsonl"
            recs = get_split(split)
            with open(out_path, "w", encoding="utf-8") as f:
                for k, rec in enumerate(recs):
                    t = time.time(); ps = digit_probs(rec, with_rules); lat = time.time() - t
                    d = int(np.argmax(ps)); exp = sum(i * ps[i] for i in range(6))
                    f.write(json.dumps({"relpath": rec["relpath"], "split": split,
                                        "y_true": rec["label"], "y_true_name": rec["class_name"],
                                        "n_prompt_images": 4, "latency_s": round(lat, 3),
                                        "probs": {str(i): round(ps[i], 6) for i in range(6)},
                                        "digit_raw": d, "digit_exp": round(exp, 4),
                                        "y_pred": max(1, min(5, d))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(recs):
                        print(f"[m2/{cond}/{split}] {k+1}/{len(recs)}", flush=True)
            m = metrics_block("m2", cond, suffix, split, out_path)
            append_metrics([m])
            print(f"[metrics] m2 t2_{cond}{suffix} MAE={m[3]}", flush=True)

def run_m1(shots):
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048, f"GPU 被占用 {used} MiB"
    import base64, io
    import llama_cpp
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=M1_MM, verbose=False)
    llm = llama_cpp.Llama(model_path=M1_GGUF, n_gpu_layers=-1, n_ctx=16384, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)

    def durl(img):
        buf = io.BytesIO(); img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    shot_urls = [durl(cap(load_image_pil(DATA_DIR / s["类别"] / s["新文件名"]), 1024)) for s in shots]
    shot_caps = [f"Quality: {s['质量']}/5" for s in shots]

    def digit_probs(rec, with_rules):
        img = cap(load_image_pil(rec["path"]), 1024)
        content = []
        if with_rules:
            content.append({"type": "text", "text": "Quality rating criteria:\n" + RULES_T2 + "\n"})
        content.append({"type": "text", "text": "Examples:"})
        for u, cp in zip(shot_urls, shot_caps):
            content.append({"type": "image_url", "image_url": {"url": u}})
            content.append({"type": "text", "text": cp})
        content.append({"type": "text", "text": "Now the target print:"})
        content.append({"type": "image_url", "image_url": {"url": durl(img)}})
        content.append({"type": "text", "text": T2_QUESTION})
        msgs = [{"role": "system", "content": T2_SYS}, {"role": "user", "content": content}]
        out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                      logprobs=True, top_logprobs=20, enable_thinking=False)
        text = (out["choices"][0]["message"]["content"] or "").strip()
        lp = (out["choices"][0].get("logprobs") or {}).get("content") or []
        acc = {str(d): 0.0 for d in range(6)}
        if lp:
            for t in lp[0].get("top_logprobs") or []:
                tok = t["token"].strip()
                if tok in acc and len(tok) == 1:
                    acc[tok] += math.exp(float(t["logprob"]))
        s = sum(acc.values())
        if s <= 0:
            d = next((int(c) for c in text if c.isdigit() and int(c) <= 5), 3)
            return [1.0 if i == d else 0.0 for i in range(6)]
        return [acc[str(d)] / s for d in range(6)]

    for cond, with_rules in (("S2", False), ("RS2", True)):
        for split, suffix in (("test", ""), ("val", "_val")):
            out_path = RAW / f"pred_m1_t2_{cond}{suffix}.jsonl"
            recs = get_split(split)
            with open(out_path, "w", encoding="utf-8") as f:
                for k, rec in enumerate(recs):
                    t = time.time(); ps = digit_probs(rec, with_rules); lat = time.time() - t
                    d = int(np.argmax(ps)); exp = sum(i * ps[i] for i in range(6))
                    f.write(json.dumps({"relpath": rec["relpath"], "split": split,
                                        "y_true": rec["label"], "y_true_name": rec["class_name"],
                                        "n_prompt_images": 4, "latency_s": round(lat, 3),
                                        "probs": {str(i): round(ps[i], 6) for i in range(6)},
                                        "digit_raw": d, "digit_exp": round(exp, 4),
                                        "y_pred": max(1, min(5, d))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(recs):
                        print(f"[m1/{cond}/{split}] {k+1}/{len(recs)}", flush=True)
            m = metrics_block("m1", cond, suffix, split, out_path)
            append_metrics([m])
            print(f"[metrics] m1 t2_{cond}{suffix} MAE={m[3]}", flush=True)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "m2"
    shots = stratified_shots()
    print("[shots] 量程分层示例:", json.dumps(shots, ensure_ascii=False), flush=True)
    (run_m1 if which == "m1" else run_m2)(shots)
    print("[DONE]", flush=True)
