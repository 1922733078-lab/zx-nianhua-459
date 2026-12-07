#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二语料泛化实验（WikiArt 10 风格基准）：N/R/S × {m1, m2}。
10 类字母读出 a–j；S 档每类 2 张示例（bench_manifest 的 exemplar）。
用法：run_artbench.py m1|m2（m1 需 LD_PRELOAD 系统 libstdc++）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT, WIKIART_DIR, WIKIART_MANIFEST,
)
import base64
import io
import json
import math
import subprocess
import threading
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

BENCH = WIKIART_DIR / "bench"
LETTERS = "abcdefghij"
STYLES = {3: "Art_Nouveau", 4: "Baroque", 7: "Cubism", 9: "Expressionism", 12: "Impressionism",
          20: "Post_Impressionism", 21: "Realism", 24: "Symbolism", 23: "Romanticism", 17: "Northern_Renaissance"}
ID2IDX = {sid: i for i, sid in enumerate(STYLES)}
NAMES = list(STYLES.values())

DEFS = (PROMPTS / "criteria_art_styles.txt").read_text(encoding="utf-8").strip()
OPRULES = (PROMPTS / "criteria_art_operational.txt").read_text(encoding="utf-8").strip()
BRULES = (PROMPTS / "criteria_art_boundary.txt").read_text(encoding="utf-8").strip()
Q = ("Which art style does this artwork belong to? "
     + " ".join(f"({LETTERS[i]}) {n.replace('_', ' ')}" for i, n in enumerate(NAMES))
     + " Answer with the letter.")
SYS_T = ("You are a ten-class art-style classification module. "
         "Reply with exactly one lowercase letter (a-j) and nothing else.")

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def durl(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def load_bench():
    m = pd.read_csv(WIKIART_MANIFEST)
    ev = m[m["role"] == "eval"].reset_index(drop=True)
    ex = m[m["role"] == "exemplar"].reset_index(drop=True)
    return ev, ex

class Peak:
    def __init__(self):
        self.v = 0; self.stop = False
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

def probs_from_top(top, text):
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
        return [1.0 if i == j else 0.0 for i in range(10)]
    return [acc[L] / s for L in LETTERS]

def run(model, engine, peak):
    from sklearn.metrics import accuracy_score, f1_score
    ev, ex = load_bench()
    shots = [(r["relpath"], NAMES[ID2IDX[int(r["style_id"])]]) for _, r in ex.iterrows()]
    for cond in ("N", "R", "S", "Rop"):
        out_path = RAW / f"pred_{model}_art_{cond}.jsonl"
        if out_path.exists() and sum(1 for _ in open(out_path)) == len(ev):
            print(f"[skip] {out_path.name}", flush=True)
            continue
        for attempt in (1, 2):
            with open(out_path, "w", encoding="utf-8") as f:
                for k, r in ev.iterrows():
                    ps, lat = engine(str(BENCH / r["relpath"]), cond, shots)
                    f.write(json.dumps({"relpath": r["relpath"], "split": "art_test",
                                        "y_true": ID2IDX[int(r["style_id"])],
                                        "y_true_name": r["style_name"],
                                        "latency_s": round(lat, 3),
                                        "probs": {LETTERS[i]: round(ps[i], 6) for i in range(10)},
                                        "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 25 == 0 or k + 1 == len(ev):
                        print(f"[{model}/art_{cond}] {k+1}/{len(ev)}", flush=True)
                import os
                f.flush(); os.fsync(f.fileno())
            try:
                chk = [json.loads(l) for l in open(out_path, encoding="utf-8")]
                assert len(chk) == len(ev)
                break
            except Exception:
                print(f"[verify] {out_path.name} 第 {attempt} 次损坏，重写", flush=True)
        rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
        y = [r["y_true"] for r in rows]; p = [r["y_pred"] for r in rows]
        per = ";".join(f"{n}:{f1_score([1 if t==i else 0 for t in y],[1 if q==i else 0 for q in p],zero_division=0):.3f}(n={sum(1 for t in y if t==i)})" for i, n in enumerate(NAMES))
        mrow = [model, f"art_{cond}", "1", f"{f1_score(y, p, average='macro'):.4f}",
                f"{accuracy_score(y, p):.4f}", per, str(len(rows)), "", f"{peak.v/1024:.1f}",
                "第二语料 WikiArt 10 风格"]
        mrow += ["art", "", "", "", "", "",
                 round(float(np.mean([r["latency_s"] for r in rows])), 3),
                 round(float(np.std([r["latency_s"] for r in rows])), 3)]
        append_metrics([mrow])
        print(f"[metrics] {model} art_{cond} macroF1={mrow[3]} acc={mrow[4]}", flush=True)

def m1_engine():
    import llama_cpp
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(
        clip_model_path=str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf"), verbose=False)
    llm = llama_cpp.Llama(model_path=str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf"),
                          n_gpu_layers=-1, n_ctx=24576, n_threads=8, flash_attn=True,
                          verbose=False, chat_handler=handler, logits_all=True)
    shot_urls = None

    def engine(path, cond, shots):
        nonlocal shot_urls
        img = cap(Image.open(path).convert("RGB"), 1344 if cond == "N" or cond == "R" or cond == "Rop" else 1024)
        content = []
        if cond == "R":
            content.append({"type": "text", "text": "Expert style definitions and rules:\n" + DEFS + "\n\n" + BRULES + "\n"})
        elif cond == "Rop":
            content.append({"type": "text", "text": "Expert classification operating procedure:\n" + OPRULES + "\n"})
        if cond == "S":
            if shot_urls is None:
                shot_urls = [(durl(cap(Image.open(str(BENCH / p)).convert("RGB"), 1024)), NAMES[ID2IDX[int(pd.read_csv(WIKIART_MANIFEST).set_index('relpath').loc[p,'style_id'])]]) for p, _ in shots]
            content.append({"type": "text", "text": "Examples:"})
            for u, nm in shot_urls:
                content.append({"type": "image_url", "image_url": {"url": u}})
                content.append({"type": "text", "text": nm.replace("_", " ")})
            content.append({"type": "text", "text": "Now the target artwork:"})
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
        return probs_from_top(lp[0].get("top_logprobs") if lp else None, text), lat
    return engine

def m2_engine():
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODELS_DIR / "M2"), dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(str(MODELS_DIR / "M2"))
    tok = processor.tokenizer
    letter_ids = [{tok.encode(s, add_special_tokens=False)[0] for s in (f"({L}", L)} for L in LETTERS]
    all_ids = sorted({i for g in letter_ids for i in g})
    shot_imgs = None

    def engine(path, cond, shots):
        nonlocal shot_imgs
        img = cap(Image.open(path).convert("RGB"), 1344 if cond == "N" or cond == "R" or cond == "Rop" else 768)
        content = []
        if cond == "R":
            content.append({"type": "text", "text": "Expert style definitions and rules:\n" + DEFS + "\n\n" + BRULES + "\n"})
        elif cond == "Rop":
            content.append({"type": "text", "text": "Expert classification operating procedure:\n" + OPRULES + "\n"})
        images = []
        if cond == "S":
            if shot_imgs is None:
                shot_imgs = [(cap(Image.open(str(BENCH / p)).convert("RGB"), 768), nm) for p, nm in shots]
            content.append({"type": "text", "text": "Examples:"})
            for im, nm in shot_imgs:
                images.append(im)
                content.append({"type": "image", "image": im})
                content.append({"type": "text", "text": nm.replace("_", " ")})
            content.append({"type": "text", "text": "Now the target artwork:"})
        images.append(img)
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": Q})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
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
    run(which, m1_engine() if which == "m1" else m2_engine(), peak)
    peak.stop = True
    print(f"[DONE] artbench {which} | VRAM {peak.v} MiB | {time.strftime('%F %T')}", flush=True)
