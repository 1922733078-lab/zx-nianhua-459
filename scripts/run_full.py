#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全语料评测：T1 的 N/R 条件不使用任何训练信息 → 在全部 458 张上无泄漏评测。
产物：pred_{m1,m2,m3}_t1_{N,R}_full.jsonl（6 文件）。用法：run_full.py m1|m2|m3
（m1/m3 需 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CRITERIA_DIR, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT
import base64
import io
import json
import math
import subprocess
import threading
import time

import numpy as np
from PIL import Image

from dataset import CLASSES, EN_CLASS_NAMES, load_manifest, load_image_pil

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

LETTERS = "abcdef"
RULES = ((PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip() + "\n\n"
         + (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip())
Q = ("Which category does this print belong to? "
     + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
     + " Answer with the letter.")
SYS_T = ("You are a six-class classification module. "
         "Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else.")

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def durl(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def letters_from_top(top, text):
    acc = {L: 0.0 for L in LETTERS}
    for t in top or []:
        tok = t["token"].strip()
        p = math.exp(float(t["logprob"]))
        if len(tok) == 1 and tok in acc:
            acc[tok] += p
        elif len(tok) >= 2 and tok[0] == "(" and tok[1] in acc:
            acc[tok[1]] += p
    s = sum(acc.values())
    if s <= 0:
        j = LETTERS.find(text.lower()[:1])
        return [1.0 if i == j else 0.0 for i in range(6)]
    return [acc[L] / s for L in LETTERS]

class Peak:
    def __init__(self):
        self.v = 0
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop:
            try:
                self.v = max(self.v, int(subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout.strip()))
            except Exception:
                pass
            time.sleep(2)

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

def fin(model, engine, peak):
    from sklearn.metrics import accuracy_score, f1_score
    recs = load_manifest()
    for cond in ("N", "R"):
        out_path = RAW / f"pred_{model}_t1_{cond}_full.jsonl"
        for attempt in (1, 2):  # 写后校验，坏则重写（防文件系统 NULL 填充故障）
            with open(out_path, "w", encoding="utf-8") as f:
                for k, rec in enumerate(recs):
                    ps, lat = engine(rec, cond)
                    f.write(json.dumps({"relpath": rec["relpath"], "split": rec["split"],
                                        "y_true": rec["label"], "y_true_name": rec["class_name"],
                                        "latency_s": round(lat, 3),
                                        "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                        "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 25 == 0 or k + 1 == len(recs):
                        print(f"[{model}/{cond}_full] {k+1}/{len(recs)}", flush=True)
                import os
                f.flush(); os.fsync(f.fileno())
            try:
                chk = [json.loads(l) for l in open(out_path, encoding="utf-8")]
                assert len(chk) == len(recs) and chk[0]["relpath"] == recs[0]["relpath"]
                print(f"[verify] {out_path.name} OK ({len(chk)} 行)", flush=True)
                break
            except Exception as e:
                print(f"[verify] 第 {attempt} 次损坏（{type(e).__name__}），重写", flush=True)
        rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
        y = [r["y_true"] for r in rows]; p = [r["y_pred"] for r in rows]
        probs = [[r["probs"][LETTERS[i]] for i in range(6)] for r in rows]
        conf = [max(x) for x in probs]; corr = [1 if a == b else 0 for a, b in zip(y, p)]
        onehot = np.eye(6)[np.clip(y, 0, 5)]
        e = 0.0
        edges = np.linspace(0, 1, 16)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (np.array(conf) > lo) & (np.array(conf) <= hi) if lo > 0 else (np.array(conf) >= lo) & (np.array(conf) <= hi)
            if m.sum():
                e += m.mean() * abs(np.array(conf)[m].mean() - np.array(corr)[m].mean())
        lats = [r["latency_s"] for r in rows]
        per = ";".join(f"{c}:{f1_score([1 if t==i else 0 for t in y],[1 if q==i else 0 for q in p],zero_division=0):.4f}(n={sum(1 for t in y if t==i)})" for i, c in enumerate(CLASSES))
        mrow = [model, f"t1_{cond}_full", "1", f"{f1_score(y, p, average='macro'):.4f}",
                f"{accuracy_score(y, p):.4f}", per, str(len(rows)), "", f"{peak.v/1024:.1f}",
                "全语料 458（含 train；N/R 无泄漏）"]
        mrow += ["t1", round(float(e), 4),
                 round(float(np.mean(((np.array(probs) - onehot) ** 2).sum(1))), 4), "", "", "",
                 round(float(np.mean(lats)), 3), round(float(np.std(lats)), 3)]
        append_metrics([mrow])
        print(f"[metrics] {model} t1_{cond}_full macroF1={mrow[3]} acc={mrow[4]}", flush=True)

def llama_engine(gguf, mmproj):
    import llama_cpp
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=mmproj, verbose=False)
    llm = llama_cpp.Llama(model_path=gguf, n_gpu_layers=-1, n_ctx=8192, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)

    def engine(rec, cond):
        img = cap(load_image_pil(rec["path"]), 1344)
        content = []
        if cond == "R":
            content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES + "\n"})
        content.append({"type": "image_url", "image_url": {"url": durl(img)}})
        content.append({"type": "text", "text": Q})
        msgs = [{"role": "system", "content": SYS_T}, {"role": "user", "content": content}]
        t0 = time.time()
        try:
            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                          logprobs=True, top_logprobs=20, enable_thinking=False)
        except Exception:
            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0, enable_thinking=False)
        lat = time.time() - t0
        text = (out["choices"][0]["message"]["content"] or "").strip()
        lp = (out["choices"][0].get("logprobs") or {}).get("content") or []
        top = lp[0].get("top_logprobs") if lp else None
        return letters_from_top(top, text), lat
    return engine

def hf_engine(model_dir):
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(model_dir)
    tok = processor.tokenizer
    letter_ids = [{tok.encode(s, add_special_tokens=False)[0] for s in (f"({L}", L)} for L in LETTERS]
    all_ids = sorted({i for g in letter_ids for i in g})

    def engine(rec, cond):
        img = cap(load_image_pil(rec["path"]), 1344)
        content = []
        if cond == "R":
            content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES + "\n"})
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": Q})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
        t0 = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
        lat = time.time() - t0
        logp = torch.log_softmax(logits, dim=-1)
        tot = torch.logsumexp(torch.stack([logp[i] for i in all_ids]), dim=0)
        ps = [float(torch.exp(torch.logsumexp(torch.stack([logp[i] for i in g]), dim=0) - tot)) for g in letter_ids]
        z = sum(ps)
        return [x / z for x in ps], lat
    return engine

if __name__ == "__main__":
    which = sys.argv[1]
    peak = Peak()
    if which == "m2":
        fin("m2", hf_engine(str(MODELS_DIR / "M2")), peak)
    elif which == "m1":
        fin("m1", llama_engine(str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf"),
                               str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")), peak)
    else:
        fin("m3", llama_engine(str(MODELS_DIR / "M3" / "Qwen3VL-30B-A3B-Q4_K_M.gguf"),
                               str(MODELS_DIR / "M3" / "mmproj-Q8_0.gguf")), peak)
    peak.stop = True
    print(f"[DONE] full-corpus {which} | VRAM peak {peak.v} MiB | {time.strftime('%F %T')}", flush=True)
