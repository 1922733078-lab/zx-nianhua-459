#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""敏感性对照实验：Prompt 格式变体（中文提问）与目标图分辨率两维。
条件（均 T1、仅 test）：
  N_cn / R_cn —— 中文类名提问（读出仍为字母 a-f）
  R_896 / R_1024 —— R 档目标图长边压到 896 / 1024（对照已有 R@1344）
模型：m1 / m2 由 argv 指定。产物 pred_{m}_t1_{cond}.jsonl（共 2 模型 × 4 条件）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CRITERIA_DIR, MODELS_DIR, RAW_DIR, REPO_ROOT
import base64
import io
import json
import math
import subprocess
import time

import numpy as np
from PIL import Image

from dataset import CLASSES, EN_CLASS_NAMES, get_split, load_image_pil

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

LETTERS = "abcdef"
M2_DIR = str(MODELS_DIR / "M2")
M1_GGUF = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
M1_MM = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")

CN_NAMES = ["门神武将", "童子娃娃", "仕女美人", "文官神像", "戏曲故事", "瑞兽其他"]
Q_EN = ("Which category does this print belong to? "
        + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
        + " Answer with the letter.")
Q_CN = ("这幅木版年画属于以下哪一类？ "
        + " ".join(f"({LETTERS[i]}){n}" for i, n in enumerate(CN_NAMES))
        + " 请只回答字母。")
RULES = ((PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip() + "\n\n"
         + (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip())
SYS_EN = ("You are a six-class classification module. "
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

def condition_spec(cond):
    """返回 (question, inject_rules, target_side)。"""
    if cond == "N_cn":
        return Q_CN, False, 1344
    if cond == "R_cn":
        return Q_CN, True, 1344
    if cond == "R_896":
        return Q_EN, True, 896
    if cond == "R_1024":
        return Q_EN, True, 1024
    raise ValueError(cond)

def letters_probs_from_toplogprobs(top, text):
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
        ch = text.lower()
        j = LETTERS.find(ch[:1])
        return [1.0 if i == j else 0.0 for i in range(6)]
    return [acc[L] / s for L in LETTERS]

def run_m1():
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048
    import llama_cpp
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=M1_MM, verbose=False)
    llm = llama_cpp.Llama(model_path=M1_GGUF, n_gpu_layers=-1, n_ctx=8192, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)
    for cond in ("N_cn", "R_cn", "R_896", "R_1024"):
        q, inj, side = condition_spec(cond)
        out_path = RAW / f"pred_m1_t1_{cond}.jsonl"
        recs = get_split("test")
        with open(out_path, "w", encoding="utf-8") as f:
            for k, rec in enumerate(recs):
                content = []
                if inj:
                    content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES + "\n"})
                content.append({"type": "image_url", "image_url": {"url": durl(cap(load_image_pil(rec["path"]), side))}})
                content.append({"type": "text", "text": q})
                msgs = [{"role": "system", "content": SYS_EN}, {"role": "user", "content": content}]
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
                ps = letters_probs_from_toplogprobs(top, text)
                f.write(json.dumps({"relpath": rec["relpath"], "split": "test", "y_true": rec["label"],
                                    "y_true_name": rec["class_name"], "latency_s": round(lat, 3),
                                    "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                    "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                f.flush()
                if (k + 1) % 15 == 0 or k + 1 == len(recs):
                    print(f"[m1/{cond}] {k+1}/{len(recs)}", flush=True)
        print(f"[done] {out_path.name}", flush=True)

def run_m2():
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    free, total = torch.cuda.mem_get_info()
    assert (total - free) / 1024**2 < 2048
    model = Qwen3VLForConditionalGeneration.from_pretrained(M2_DIR, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    processor = AutoProcessor.from_pretrained(M2_DIR)
    tok = processor.tokenizer
    letter_ids = [{tok.encode(s, add_special_tokens=False)[0] for s in (f"({L}", L)} for L in LETTERS]
    all_ids = sorted({i for g in letter_ids for i in g})
    for cond in ("N_cn", "R_cn", "R_896", "R_1024"):
        q, inj, side = condition_spec(cond)
        out_path = RAW / f"pred_m2_t1_{cond}.jsonl"
        recs = get_split("test")
        with open(out_path, "w", encoding="utf-8") as f:
            for k, rec in enumerate(recs):
                img = cap(load_image_pil(rec["path"]), side)
                content = []
                if inj:
                    content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES + "\n"})
                content.append({"type": "image", "image": img})
                content.append({"type": "text", "text": q})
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
                ps = [x / z for x in ps]
                f.write(json.dumps({"relpath": rec["relpath"], "split": "test", "y_true": rec["label"],
                                    "y_true_name": rec["class_name"], "latency_s": round(lat, 3),
                                    "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                    "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                f.flush()
                if (k + 1) % 15 == 0 or k + 1 == len(recs):
                    print(f"[m2/{cond}] {k+1}/{len(recs)}", flush=True)
        print(f"[done] {out_path.name}", flush=True)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "m2"
    (run_m1 if which == "m1" else run_m2)()
    print("[DONE] sens", flush=True)
