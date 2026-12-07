#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""消融对照实验：
A) rdecomp：T1 规则拆解——Rdef（仅六类定义）/ Rbr（仅边界规则），对照已有 R（定义+规则）；
B) kshot：T1 少样本剂量——K1（每类1张）/ K4（每类4张），对照已有 S（每类2张=12图）。
用法：python3 run_abl.py m2 | python3 run_abl.py m1（m1 需 LD_PRELOAD 系统 libstdc++）
口径：rdecomp 跑 test+val；kshot 仅 test（剂量曲线）；K1 示例 1024px、K4 示例 896px（上下文预算）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, CSV_PATH, DATA_DIR, EXCLUSIONS_PATH, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT,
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

M2_DIR = str(MODELS_DIR / "M2")
M1_GGUF = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
M1_MM = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")
LETTERS = "abcdef"
T1_QUESTION = ("Which category does this print belong to? "
               + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
               + " Answer with the letter.")

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def kshot_examples(k):
    """§4.4 确定性排序扩展：train 内每类按（质量降序，扣分升序，新文件名升序）取前 k 张。"""
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    excl = {e["path"] for e in json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))["excluded_from_train"]}
    out = []
    for c in CLASSES:
        g = df[(df["类别"] == c) & (df["原始划分"] == "train")].copy()
        g["_f"] = g["新文件名"].str.slice(0, 3).astype(int)
        g = g.sort_values(["视觉质量1-5", "缺陷扣分", "_f"], ascending=[False, True, True])
        for _, r in g.head(k).iterrows():
            if f"{c}/{r['新文件名']}" in excl:
                continue
            out.append({"类别": c, "新文件名": r["新文件名"]})
    return out

def build_messages(cond, target_img_or_url, shots=None):
    """返回 (system, user_content_builder) —— 由各引擎适配。规则文本按条件拆。"""
    defs = (PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip()
    brs = (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip()
    sys_txt = ("You are a six-class classification module. "
               "Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else.")
    texts = []
    if cond == "Rdef":
        texts.append("Expert category definitions:\n" + defs + "\n")
    elif cond == "Rbr":
        texts.append("Expert annotation rules:\n" + brs + "\n")
    return sys_txt, texts, defs, brs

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

def t1_metrics(model, cond, suffix, out_path, note):
    from sklearn.metrics import accuracy_score, f1_score
    rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
    y = [r["y_true"] for r in rows]; p = [r["y_pred"] for r in rows]
    probs = [[r["probs"][LETTERS[i]] for i in range(6)] for r in rows]
    conf = [max(x) for x in probs]
    corr = [1 if a == b else 0 for a, b in zip(y, p)]
    onehot = np.eye(6)[np.clip(y, 0, 5)]
    e = 0.0
    edges = np.linspace(0, 1, 16)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (np.array(conf) > lo) & (np.array(conf) <= hi) if lo > 0 else (np.array(conf) >= lo) & (np.array(conf) <= hi)
        if m.sum():
            e += m.mean() * abs(np.array(conf)[m].mean() - np.array(corr)[m].mean())
    per = ";".join(f"{c}:{f1_score([1 if t==i else 0 for t in y],[1 if q==i else 0 for q in p],zero_division=0):.4f}(n={sum(1 for t in y if t==i)})" for i, c in enumerate(CLASSES))
    lats = [r["latency_s"] for r in rows]
    mrow = [model, f"t1_{cond}{suffix}", "1", f"{f1_score(y, p, average='macro'):.4f}",
            f"{accuracy_score(y, p):.4f}", per, str(len(rows)), "", "", note]
    mrow += ["t1", round(float(e), 4),
             round(float(np.mean(((np.array(probs) - onehot) ** 2).sum(1))), 4),
             "", "", "", round(float(np.mean(lats)), 3), round(float(np.std(lats)), 3)]
    append_metrics([mrow])
    print(f"[metrics] {model} t1_{cond}{suffix} -> {mrow[3]}", flush=True)

def run_m2():
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    free, total = torch.cuda.mem_get_info()
    assert (total - free) / 1024**2 < 2048, "GPU 被占用"
    model = Qwen3VLForConditionalGeneration.from_pretrained(M2_DIR, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(M2_DIR)
    tok = processor.tokenizer
    letter_ids = []
    for L in LETTERS:
        letter_ids.append({tok.encode(s, add_special_tokens=False)[0] for s in (f"({L}", L)})
    all_ids = sorted({i for s in letter_ids for i in s})

    def classify(rec, prefix_texts, shot_items, shot_side):
        img = cap(load_image_pil(rec["path"]), 1024 if shot_items else 1344)
        content = [{"type": "text", "text": t} for t in prefix_texts]
        images = []
        if shot_items:
            content.append({"type": "text", "text": "Examples:"})
            for s in shot_items:
                im = cap(load_image_pil(DATA_DIR / s["类别"] / s["新文件名"]), shot_side)
                images.append(im)
                content.append({"type": "image", "image": im})
                content.append({"type": "text", "text": f"({LETTERS[CLASSES.index(s['类别'])]}) {EN_CLASS_NAMES[s['类别']]}"})
            content.append({"type": "text", "text": "Now the target print:"})
        images.append(img)
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": T1_QUESTION})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        tot = torch.logsumexp(torch.stack([logp[i] for i in all_ids]), dim=0)
        ps = [float(torch.exp(torch.logsumexp(torch.stack([logp[i] for i in g]), dim=0) - tot)) for g in letter_ids]
        z = sum(ps)
        return [x / z for x in ps]

    defs = (PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip()
    brs = (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip()
    jobs = [("Rdef", ["Expert category definitions:\n" + defs + "\n"], None, 1024, ["test", "val"]),
            ("Rbr", ["Expert annotation rules:\n" + brs + "\n"], None, 1024, ["test", "val"]),
            ("K1", [], kshot_examples(1), 896, ["test"]),
            ("K2", [], kshot_examples(2), 896, ["test"]),
            ("K4", [], kshot_examples(4), 896, ["test"])]
    for cond, prefix, shots, side, splits in jobs:
        for split in splits:
            suffix = "" if split == "test" else "_val"
            out_path = RAW / f"pred_m2_t1_{cond}{suffix}.jsonl"
            recs = get_split(split)
            if out_path.exists() and sum(1 for _ in open(out_path)) == len(recs):
                print(f"[skip] {out_path.name}", flush=True); continue
            with open(out_path, "w", encoding="utf-8") as f:
                for k, rec in enumerate(recs):
                    t = time.time(); ps = classify(rec, prefix, shots, side); lat = time.time() - t
                    f.write(json.dumps({"relpath": rec["relpath"], "split": split, "y_true": rec["label"],
                                        "y_true_name": rec["class_name"], "n_prompt_images": 1 + (len(shots) if shots else 0),
                                        "latency_s": round(lat, 3),
                                        "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                        "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(recs):
                        print(f"[m2/{cond}/{split}] {k+1}/{len(recs)}", flush=True)
            t1_metrics("m2", cond, suffix, out_path, "standard;消融补跑")
    print("[DONE] m2 ablations", flush=True)

def run_m1():
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048, f"GPU 被占用 {used} MiB"
    import llama_cpp
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=M1_MM, verbose=False)
    llm = llama_cpp.Llama(model_path=M1_GGUF, n_gpu_layers=-1, n_ctx=24576, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)

    def durl(img):
        buf = io.BytesIO(); img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def classify(rec, prefix_texts, shot_items, shot_side):
        img = cap(load_image_pil(rec["path"]), 1024 if shot_items else 1344)
        content = [{"type": "text", "text": t} for t in prefix_texts]
        if shot_items:
            content.append({"type": "text", "text": "Examples:"})
            for s in shot_items:
                content.append({"type": "image_url", "image_url": {"url": durl(cap(load_image_pil(DATA_DIR / s["类别"] / s["新文件名"]), shot_side))}})
                content.append({"type": "text", "text": f"({LETTERS[CLASSES.index(s['类别'])]}) {EN_CLASS_NAMES[s['类别']]}"})
            content.append({"type": "text", "text": "Now the target print:"})
        content.append({"type": "image_url", "image_url": {"url": durl(img)}})
        content.append({"type": "text", "text": T1_QUESTION})
        msgs = [{"role": "system", "content": "You are a six-class classification module. Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else."},
                {"role": "user", "content": content}]
        try:
            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                          logprobs=True, top_logprobs=20, enable_thinking=False)
        except Exception:
            out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0, enable_thinking=False)
        text = (out["choices"][0]["message"]["content"] or "").strip().lower()
        lp = (out["choices"][0].get("logprobs") or {}).get("content") or []
        acc = {L: 0.0 for L in LETTERS}
        if lp:
            for t in lp[0].get("top_logprobs") or []:
                tok = t["token"].strip()
                if len(tok) == 1 and tok in acc:
                    acc[tok] += math.exp(float(t["logprob"]))
                elif len(tok) >= 2 and tok[0] == "(" and tok[1] in acc:
                    acc[tok[1]] += math.exp(float(t["logprob"]))
        s = sum(acc.values())
        if s <= 0:
            i = text.find("(")
            c = text[i + 1] if 0 <= i < len(text) - 1 else text[:1]
            j = LETTERS.find(c)
            return [1.0 if i2 == j else 0.0 for i2 in range(6)]
        return [acc[L] / s for L in LETTERS]

    defs = (PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip()
    brs = (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip()
    jobs = [("Rdef", ["Expert category definitions:\n" + defs + "\n"], None, 1024, ["test", "val"]),
            ("Rbr", ["Expert annotation rules:\n" + brs + "\n"], None, 1024, ["test", "val"]),
            ("K1", [], kshot_examples(1), 896, ["test"]),
            ("K2", [], kshot_examples(2), 896, ["test"]),
            ("K4", [], kshot_examples(4), 896, ["test"])]
    for cond, prefix, shots, side, splits in jobs:
        for split in splits:
            suffix = "" if split == "test" else "_val"
            out_path = RAW / f"pred_m1_t1_{cond}{suffix}.jsonl"
            recs = get_split(split)
            if out_path.exists() and sum(1 for _ in open(out_path)) == len(recs):
                print(f"[skip] {out_path.name}", flush=True); continue
            with open(out_path, "w", encoding="utf-8") as f:
                for k, rec in enumerate(recs):
                    t = time.time(); ps = classify(rec, prefix, shots, side); lat = time.time() - t
                    f.write(json.dumps({"relpath": rec["relpath"], "split": split, "y_true": rec["label"],
                                        "y_true_name": rec["class_name"], "n_prompt_images": 1 + (len(shots) if shots else 0),
                                        "latency_s": round(lat, 3),
                                        "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                        "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                    f.flush()
                    if (k + 1) % 10 == 0 or k + 1 == len(recs):
                        print(f"[m1/{cond}/{split}] {k+1}/{len(recs)}", flush=True)
            t1_metrics("m1", cond, suffix, out_path, "standard;消融补跑")
    print("[DONE] m1 ablations", flush=True)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "m2"
    (run_m1 if which == "m1" else run_m2)()
