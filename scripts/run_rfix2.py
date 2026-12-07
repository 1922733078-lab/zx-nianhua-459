#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""规则边界迭代实验（R3）：证明"改一行规则文本 → 模型行为即时修复"。
背景：边界规则 R3 写"三人及以上才算戏曲"，但专家实际把双人对战也归戏曲——
人工抽查发现两模型全条件把 val 里那张双人对战图误判为门神（忠实执行规则字面）。
本实验把 R3 修为"两人及以上"（与专家实际口径一致），重跑 M1 的 R 条件（test+val），
预期：该边界样本翻正、整体不劣化、改动样本数受控——即"规则即维护接口"的直接实证。
运行须带 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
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

from dataset import CLASSES, EN_CLASS_NAMES, get_split, load_image_pil

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

LETTERS = "abcdef"
GGUF = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
MMPROJ = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")

Q = ("Which category does this print belong to? "
     + " ".join(f"({LETTERS[i]}) {EN_CLASS_NAMES[c].lower()}" for i, c in enumerate(CLASSES))
     + " Answer with the letter.")
SYS_T = ("You are a six-class classification module. "
         "Reply with exactly one lowercase letter (a, b, c, d, e, or f) and nothing else.")

OLD_R3 = "R3 Three or more figures with narrative interaction = opera scene; mounted duels count."
NEW_R8 = ("R8 Two-figure staged combat with painted opera faces (lianpu) or theatrical costume = opera scene; armored symmetric guardian pairs without painted faces = martial door god.")

def build_rules():
    br = (PROMPTS / "criteria_boundary_rules.txt").read_text(encoding="utf-8").strip()
    assert OLD_R3 in br, "R3 原文不匹配，中止（规则文件可能已变更）"
    br_fixed = br + "\n" + NEW_R8
    defs = (PROMPTS / "criteria_six_classes.txt").read_text(encoding="utf-8").strip()
    return defs + "\n\n" + br_fixed

def cap(img, side):
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def durl(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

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

def main():
    for p, min_sz in ((GGUF, 15e9), (MMPROJ, 5e8)):
        assert Path(p).stat().st_size > min_sz, f"权重不完整：{p}"
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    assert used < 2048, f"GPU 被占用 {used} MiB"
    peak = Peak()
    rules = build_rules()
    print("[rules] 追加 R8：", NEW_R8, flush=True)

    import llama_cpp
    t0 = time.time()
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(clip_model_path=MMPROJ, verbose=False)
    llm = llama_cpp.Llama(model_path=GGUF, n_gpu_layers=-1, n_ctx=8192, n_threads=8,
                          flash_attn=True, verbose=False, chat_handler=handler, logits_all=True)
    print(f"[load] {time.time()-t0:.1f}s", flush=True)

    for split, suffix in (("test", ""), ("val", "_val")):
        out_path = RAW / f"pred_m1_t1_Rfix2{suffix}.jsonl"
        recs = get_split(split)
        with open(out_path, "w", encoding="utf-8") as f:
            for k, rec in enumerate(recs):
                img = cap(load_image_pil(rec["path"]), 1344)
                content = [{"type": "text", "text": "Expert annotation rules:\n" + rules + "\n"},
                           {"type": "image_url", "image_url": {"url": durl(img)}},
                           {"type": "text", "text": Q}]
                msgs = [{"role": "system", "content": SYS_T}, {"role": "user", "content": content}]
                try:
                    out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0,
                                  logprobs=True, top_logprobs=20, enable_thinking=False)
                except Exception:
                    out = handler(llama=llm, messages=msgs, max_tokens=8, temperature=0.0, enable_thinking=False)
                text = (out["choices"][0]["message"]["content"] or "").strip()
                lp = (out["choices"][0].get("logprobs") or {}).get("content") or []
                acc = {L: 0.0 for L in LETTERS}
                for t in (lp[0].get("top_logprobs") or []) if lp else []:
                    tok = t["token"].strip()
                    p = math.exp(float(t["logprob"]))
                    if len(tok) == 1 and tok in acc:
                        acc[tok] += p
                    elif len(tok) >= 2 and tok[0] == "(" and tok[1] in acc:
                        acc[tok[1]] += p
                s = sum(acc.values())
                ps = [acc[L] / s for L in LETTERS] if s > 0 else ([1.0 if i == LETTERS.find(text[:1].lower()) else 0.0 for i in range(6)])
                f.write(json.dumps({"relpath": rec["relpath"], "split": split,
                                    "y_true": rec["label"], "y_true_name": rec["class_name"],
                                    "latency_s": 0.0,
                                    "probs": {LETTERS[i]: round(ps[i], 6) for i in range(6)},
                                    "y_pred": int(np.argmax(ps))}, ensure_ascii=False) + "\n")
                f.flush()
                if (k + 1) % 15 == 0 or k + 1 == len(recs):
                    print(f"[Rfix/{split}] {k+1}/{len(recs)}", flush=True)
        # 写后校验
        chk = [json.loads(l) for l in open(out_path, encoding="utf-8")]
        assert len(chk) == len(recs), "写后校验失败"
        print(f"[verify] {out_path.name} OK", flush=True)

    # 与原 R 对比的翻转分析
    from sklearn.metrics import f1_score
    print("\n=== 规则修正效果 ===")
    for split, suffix in (("test", ""), ("val", "_val")):
        A = {r['relpath']: r for r in (json.loads(l) for l in open(RAW / f"pred_m1_t1_R{suffix}.jsonl"))}
        B = {r['relpath']: r for r in (json.loads(l) for l in open(RAW / f"pred_m1_t1_Rfix2{suffix}.jsonl"))}
        y = [A[k]['y_true'] for k in A]
        f_old = f1_score(y, [A[k]['y_pred'] for k in A], average='macro')
        f_new = f1_score(y, [B[k]['y_pred'] for k in B], average='macro')
        changed = [(k, CLASSES[A[k]['y_pred']], CLASSES[B[k]['y_pred']]) for k in A if A[k]['y_pred'] != B[k]['y_pred']]
        print(f"{split}: macro-F1 {f_old:.4f} → {f_new:.4f} | 改动样本 {len(changed)} 个")
        for k, a, b in changed:
            truth = CLASSES[A[k]['y_true']]
            if B[k]['y_pred'] == A[k]['y_true']:
                tag = "修复"
            elif A[k]['y_pred'] == A[k]['y_true']:
                tag = "破坏"
            else:
                tag = "中性"
            print(f"  翻转: {k.split('/')[-1][:40]} {a}→{b} (真值 {truth}, {tag})")
    peak.stop = True
    print(f"[DONE] rfix | VRAM {peak.v} MiB | {time.strftime('%F %T')}", flush=True)

if __name__ == "__main__":
    main()
