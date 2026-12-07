#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2: M2 = Qwen3-VL-8B-Instruct 全网格评测。
条件网格：T1/T2 × {N,R,S,RS} × {test(主), val(辅助)}。
概率读出：首 token logits 在候选变体 token 上的概率质量和（类内求和、跨类归一）。
产物：results/raw/pred_m2_{t}_{cond}[_val].jsonl（逐样本追加、可断点续跑）+ metrics.csv 扩展追加。
标准化全网格评测流程。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import (
    CRITERIA_DIR, CSV_PATH, FEWSHOT_MANIFEST, METRICS_CSV, MODELS_DIR, RAW_DIR, REPO_ROOT,
)
import json
import math
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from dataset import (
    CLASSES,
    EN_CLASS_NAMES,
    get_split,
    load_image_pil,
)

ROOT = REPO_ROOT
PROMPTS = CRITERIA_DIR
RAW = RAW_DIR

MODEL_DIR = str(MODELS_DIR / "M2")

LETTERS = "abcdef"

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

def load_fewshot():
    manifest = json.loads(FEWSHOT_MANIFEST.read_text(encoding="utf-8"))
    import pandas as pd
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")
    t1_shots = []
    for item in manifest["examples"]:
        cls = item["类别"]
        t1_shots.append({
            "path": item["绝对路径"],
            "caption": f"({LETTERS[CLASSES.index(cls)]}) {EN_CLASS_NAMES[cls]}",
        })
    # T2 示例：每类取 manifest 中该类第一张，配 CSV 人工质量分
    seen = set()
    t2_shots = []
    for item in manifest["examples"]:
        cls = item["类别"]
        if cls in seen:
            continue
        seen.add(cls)
        q = int(df.loc[item["新文件名"], "视觉质量1-5"])
        t2_shots.append({"path": item["绝对路径"], "caption": f"Quality: {q}/5"})
    return t1_shots, t2_shots

def cap(img, side):
    """S/RS 档 OOM 显存控制：长边压到 side。"""
    w, h = img.size
    if max(w, h) > side:
        s = side / max(w, h)
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return img

def build_message(task, cond, target_img, fewshot, shot_side=1344):
    """返回 (messages, images)：images 为按出现顺序的 PIL 列表。"""
    images = []
    content = []

    def add_img(path, caption):
        images.append(cap(load_image_pil(path), shot_side))
        content.append({"type": "image", "image": images[-1]})
        content.append({"type": "text", "text": caption})

    if task == "t1":
        if cond in ("R", "RS"):
            content.append({"type": "text", "text": "Expert annotation rules:\n" + RULES_T1 + "\n"})
        if cond in ("S", "RS"):
            content.append({"type": "text", "text": "Examples:"})
            for s in fewshot["t1"]:
                add_img(s["path"], s["caption"])
            content.append({"type": "text", "text": "Now the target print:"})
        images.append(target_img)
        content.append({"type": "image", "image": images[-1]})
        content.append({"type": "text", "text": T1_QUESTION})
    else:
        if cond in ("R", "RS"):
            content.append({"type": "text", "text": "Quality rating criteria:\n" + RULES_T2 + "\n"})
        if cond in ("S", "RS"):
            content.append({"type": "text", "text": "Examples:"})
            for s in fewshot["t2"]:
                add_img(s["path"], s["caption"])
            content.append({"type": "text", "text": "Now the target print:"})
        images.append(target_img)
        content.append({"type": "image", "image": images[-1]})
        content.append({"type": "text", "text": T2_QUESTION})

    return [{"role": "user", "content": content}], images

class FirstTokenReadout:
    """首 token 概率读出。候选变体：T1 = '(a'/'a' 类；T2 = '0'~'5' 及带空格变体。"""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.cache = {}

    def variants(self, kind):
        if kind in self.cache:
            return self.cache[kind]
        groups = []
        def first_ids(s):
            """变体字符串的首 token；若首 token 是纯空白（如 " 4" 拆成 [' ','4']）则丢弃。"""
            enc = self.tok.encode(s, add_special_tokens=False)
            if enc and self.tok.decode([enc[0]]).strip():
                return enc[0]
            return None

        if kind == "t1":
            for letter in LETTERS:
                ids = set()
                for s in (f"({letter}", f"({letter.upper()}", letter, letter.upper()):
                    i = first_ids(s)
                    if i is not None:
                        ids.add(i)  # 只取首 token，避免 "(a" 的 "(" 与其他类共享
                groups.append(sorted(ids))
        else:
            for d in range(6):
                ids = set()
                for s in (str(d), " " + str(d)):
                    i = first_ids(s)
                    if i is not None:
                        ids.add(i)
                groups.append(sorted(ids))
        all_ids = sorted({i for g in groups for i in g})
        self.cache[kind] = (groups, all_ids)
        return self.cache[kind]

    @torch.no_grad()
    def probs(self, model, inputs, kind):
        out = model(**inputs)
        logits = out.logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        groups, all_ids = self.variants(kind)
        total = torch.logsumexp(torch.stack([logp[i] for i in all_ids]), dim=0)
        ps = []
        for g in groups:
            ps.append(torch.exp(torch.logsumexp(torch.stack([logp[i] for i in g]), dim=0) - total).item())
        z = sum(ps)
        return [p / z for p in ps] if z > 0 else [1.0 / len(ps)] * len(ps)

def ece(conf, correct, bins=15):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)

def brier_multiclass(prob_rows, y_true):
    P = np.asarray(prob_rows, dtype=float)
    Y = np.asarray(y_true)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(Y)), Y] = 1.0
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))

def append_metrics(rows):
    import csv
    EXT = ["task", "ece", "brier", "mae", "pearson_r", "qwk", "latency_mean_s", "latency_sd_s"]
    existing = []
    header = None
    if METRICS_CSV.exists():
        with open(METRICS_CSV, newline="", encoding="utf-8") as f:
            r = csv.reader(f)
            header = next(r)
            existing = [row for row in r]
    if header is None:
        header = ["model", "cond", "seed", "macro_f1", "acc", "per_class_f1", "n_test",
                  "train_time_s", "vram_peak_gb", "notes"]
    for col in EXT:
        if col not in header:
            header.append(col)
    pad = len(header)
    existing = [row + [""] * (pad - len(row)) for row in existing]
    with open(METRICS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(existing)
        w.writerows([row + [""] * (pad - len(row)) for row in rows])

def main():
    t_start = time.time()
    free, total = torch.cuda.mem_get_info()
    assert (total - free) / 1024**2 < 2048, "GPU 被占用 >2GB，违反独占假设"

    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    readout = FirstTokenReadout(processor.tokenizer)
    print(f"[load] {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated()/1024**2:.0f} MiB", flush=True)

    fewshot = dict(zip(("t1", "t2"), load_fewshot()))
    torch.cuda.reset_peak_memory_stats()

    metrics_rows = []
    for task in ("t1", "t2"):
        for cond in ("N", "R", "S", "RS"):
            for split, suffix in (("test", ""), ("val", "_val")):
                out_path = RAW / f"pred_m2_{task}_{cond}{suffix}.jsonl"
                if out_path.exists() and sum(1 for _ in open(out_path)) == len(get_split(split)):
                    print(f"[skip] {out_path.name} 已完成", flush=True)
                    continue
                recs = get_split(split)
                n_img_prompt = 12 if (cond in ("S", "RS") and task == "t1") else (6 if cond in ("S", "RS") else 1)
                with open(out_path, "w", encoding="utf-8") as fout:
                    shot_side = 1024 if cond in ("S", "RS") else 1344  # OOM 显存控制
                    target_side = 1024 if cond in ("S", "RS") else 1344
                    for k, rec in enumerate(recs):
                        img = cap(load_image_pil(rec["path"]), target_side)
                        messages, images = build_message(task, cond, img, fewshot, shot_side)
                        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
                        t1 = time.time()
                        ps = readout.probs(model, inputs, task)
                        lat = time.time() - t1
                        row = {
                            "relpath": rec["relpath"], "split": split,
                            "y_true": rec["label"], "y_true_name": rec["class_name"],
                            "n_prompt_images": len(images), "latency_s": round(lat, 3),
                        }
                        if task == "t1":
                            row["probs"] = {LETTERS[i]: round(ps[i], 6) for i in range(6)}
                            row["y_pred"] = int(np.argmax(ps))
                            row["y_pred_name"] = CLASSES[int(np.argmax(ps))]
                        else:
                            row["probs"] = {str(d): round(ps[d], 6) for d in range(6)}
                            d = int(np.argmax(ps))
                            exp = sum(i * ps[i] for i in range(6))
                            row["digit_raw"] = d
                            row["digit_exp"] = round(exp, 4)
                            row["y_pred"] = max(1, min(5, d))
                            row["clip_rate"] = 1 if (d == 0 or exp < 1) else 0
                            row["y_true_score"] = None  # 稍后由 CSV join（分析阶段统一），此处先存 digit
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        if (k + 1) % 10 == 0 or k + 1 == len(recs):
                            print(f"[{task}/{cond}/{split}] {k+1}/{len(recs)} 最新时延 {lat:.2f}s", flush=True)
                # ---- 指标（test 行为主） ----
                rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
                lats = [r["latency_s"] for r in rows]
                mrow = ["m2", f"{task}_{cond}{suffix}", "1", "", "", "", str(len(rows)), "",
                        "", ("val 非独立" if split == "val" else "standard")]
                ext = {"task": task, "latency_mean_s": round(float(np.mean(lats)), 3),
                       "latency_sd_s": round(float(np.std(lats)), 3)}
                if task == "t1":
                    y = [r["y_true"] for r in rows]
                    p = [r["y_pred"] for r in rows]
                    probs = [[r["probs"][LETTERS[i]] for i in range(6)] for r in rows]
                    conf = [max(pr) for pr in probs]
                    corr = [1 if a == b else 0 for a, b in zip(y, p)]
                    per = ";".join(
                        f"{c}:{f1_score([1 if t==i else 0 for t in y],[1 if q==i else 0 for q in p],zero_division=0):.4f}(n={sum(1 for t in y if t==i)})"
                        for i, c in enumerate(CLASSES))
                    mrow[3], mrow[4], mrow[5] = (
                        f"{f1_score(y, p, average='macro'):.4f}",
                        f"{accuracy_score(y, p):.4f}", per)
                    ext.update(ece=round(ece(conf, corr), 4),
                               brier=round(brier_multiclass(probs, y), 4))
                else:
                    import pandas as pd
                    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("新文件名")
                    def score_of(r):
                        return int(df.loc[Path(r["relpath"]).name, "视觉质量1-5"])
                    yt = [score_of(r) for r in rows]
                    yp = [r["y_pred"] for r in rows]
                    ye = [max(1, min(5, round(r["digit_exp"]))) for r in rows]
                    probs = [[r["probs"][str(d)] if str(d) in r["probs"] else 0 for d in range(6)] for r in rows]
                    conf = [max(pr) for pr in probs]
                    corr = [1 if abs(a - b) == 0 else 0 for a, b in zip(yt, yp)]
                    if len(set(yt)) > 1 and len(set(yp)) > 1:
                        r_pear = float(np.corrcoef(yt, yp)[0, 1])
                        kappa = float(cohen_kappa_score(yt, yp, weights="quadratic"))
                    else:
                        r_pear, kappa = float("nan"), float("nan")
                    mrow[3] = f"{np.mean([abs(a-b) for a,b in zip(yt,yp)]):.4f}"  # macro_f1 位置存 MAE
                    mrow[5] = f"exp_round_MAE={np.mean([abs(a-b) for a,b in zip(yt,ye)]):.4f}"
                    ext.update(ece=round(ece(conf, corr), 4),
                               mae=round(float(np.mean([abs(a - b) for a, b in zip(yt, yp)])), 4),
                               pearson_r=round(r_pear, 4) if not math.isnan(r_pear) else "",
                               qwk=round(kappa, 4) if not math.isnan(kappa) else "")
                while len(mrow) < 10:
                    mrow.append("")
                metrics_rows.append(mrow[:10] + [ext.get("task", ""), ext.get("ece", ""), ext.get("brier", ""),
                                                 ext.get("mae", ""), ext.get("pearson_r", ""), ext.get("qwk", ""),
                                                 ext.get("latency_mean_s", ""), ext.get("latency_sd_s", "")])
                print(f"[metrics] {task}/{cond}/{split} -> {mrow[3]}", flush=True)
                torch.cuda.empty_cache()

    append_metrics(metrics_rows)
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"[DONE] 总耗时 {(time.time()-t_start)/60:.1f} min, 显存峰值 {peak:.0f} MiB", flush=True)

if __name__ == "__main__":
    main()
