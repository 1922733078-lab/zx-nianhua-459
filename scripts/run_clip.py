# -*- coding: utf-8 -*-
"""M3 CLIP 基线：零样本（3 条件）+ 线性探针（3 种子）。

实现说明：
- 模型 open_clip ViT-L-14 + OpenAI 权重（timm/vit_large_patch14_clip_224.openai 经 HF_ENDPOINT=hf-mirror.com
  下载，缓存位于 $ZX_MODELS_DIR/M3/）。
- 图像预处理：dataset.load_image_pil（长边≤1344）→ open_clip 原生 preprocess（Resize224 双三次 + CenterCrop224 + 归一化）。
- 零样本条件：en = "a Chinese woodblock New Year print of {标准英文类名}"；cn = "中国木版年画：{中文类名}"；
  en_plain = 仅标准英文类名。softmax 概率逐样本落盘。推理单次（seed 42 记录）。
- 线性探针：冻结图像塔取特征（eval 预处理，无增广），Linear(768,6)；AdamW lr 1e-3（weight_decay 0.01），
  batch 64，max 100 epoch，val macro-F1 早停 patience 10，种子 42/43/44。
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import MODELS_DIR, RAW_DIR
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "M3" / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import shutil
import time

import numpy as np
import open_clip
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from dataset import (CLASSES, CN_CLASS_NAMES, EN_CLASS_NAMES, NianhuaDataset,
                     get_split, load_image_pil, self_check)
from metrics import (RAW_DIR, append_metrics_row, compute_metrics,
                     write_pred_jsonl)

MODEL_DIR = MODELS_DIR / "M3"
CKPT_LOCAL = MODEL_DIR / "ViT-L-14-openai.bin"
HF_REPO = "timm/vit_large_patch14_clip_224.openai"
HF_FILE = "open_clip_pytorch_model.bin"
DEVICE = "cuda"
ZERO_SHOT_SEED = 42
PROBE_SEEDS = [42, 43, 44]

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_clip_checkpoint():
    """CLIP OpenAI 权重经 hf-mirror 下载缓存到 models/M3（重试一次；失败回退 openai 直连）。"""
    if CKPT_LOCAL.exists():
        return str(CKPT_LOCAL)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
        shutil.copyfile(cached, CKPT_LOCAL)
        print(f"[ckpt] hf-mirror 下载成功 → {CKPT_LOCAL}")
    except Exception as e:  # 重试一次
        print(f"[ckpt] hf-mirror 第一次失败：{type(e).__name__}: {e}")
        try:
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, etag_timeout=60)
            shutil.copyfile(cached, CKPT_LOCAL)
            print(f"[ckpt] hf-mirror 重试成功 → {CKPT_LOCAL}")
        except Exception as e2:
            print(f"[ckpt] hf-mirror 重试仍失败：{type(e2).__name__}: {e2}")
            print("[ckpt] 回退 open_clip 直连 openai 权重 URL …")
            model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
            torch.save(model.state_dict(), CKPT_LOCAL)
            del model
    assert CKPT_LOCAL.exists() and CKPT_LOCAL.stat().st_size > 1e9, "CLIP 权重缺失或过小"
    return str(CKPT_LOCAL)

def load_clip():
    ckpt = ensure_clip_checkpoint()
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained=ckpt, device=DEVICE)
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()
    return model, preprocess, tokenizer

@torch.no_grad()
def image_features(model, split, preprocess, batch_size=32):
    """图像塔特征（L2 归一化）+ 记录。eval 预处理，无增广。"""
    ds = NianhuaDataset(split, transform=preprocess)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    feats, labels, relpaths = [], [], []
    for imgs, labs, rels in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            f = model.encode_image(imgs.to(DEVICE, non_blocking=True)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu())
        labels.extend(labs.tolist())
        relpaths.extend(rels)
    return torch.cat(feats), labels, relpaths

@torch.no_grad()
def text_features(model, tokenizer, prompts):
    toks = tokenizer(prompts).to(DEVICE)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        tf = model.encode_text(toks).float()
    return tf / tf.norm(dim=-1, keepdim=True)

def save_test_records(relpaths, y_true, probs, model_name, cond, seed, notes):
    """test 逐样本落盘 + metrics 行。"""
    y_pred = probs.argmax(axis=1)
    m = compute_metrics(y_true, y_pred)
    out = RAW_DIR / f"pred_{model_name}_{cond}_seed{seed}.jsonl"
    records = [{
        "relpath": relpaths[i], "split": "test",
        "y_true": y_true[i], "y_pred": int(y_pred[i]), "probs": probs[i],
    } for i in range(len(y_true))]
    n = write_pred_jsonl(out, records)
    assert n == 45, n
    row = append_metrics_row(model_name, cond, seed, m["macro_f1"], m["acc"],
                             m["per_class_f1"], m["per_class_n"], n_test=n,
                             train_time_s=notes.pop("_time_s", 0.0),
                             vram_peak_gb=notes.pop("_vram_gb", 0.0),
                             notes=str(notes) if notes else "")
    print(f"[{model_name}/{cond}/seed{seed}] macro-F1={m['macro_f1']:.4f} acc={m['acc']:.4f}")
    return m

def run_zeroshot(model, tokenizer, preprocess, cond):
    """零样本推理单次。计时口径：端到端（文本编码+图像塔+logits），吞吐=45/总时长。"""
    set_seed(ZERO_SHOT_SEED)
    torch.cuda.reset_peak_memory_stats()
    if cond == "zeroshot_en":
        prompts = [f"a Chinese woodblock New Year print of {EN_CLASS_NAMES[c]}" for c in CLASSES]
    elif cond == "zeroshot_cn":
        prompts = [f"中国木版年画：{CN_CLASS_NAMES[c]}" for c in CLASSES]
    elif cond == "zeroshot_en_plain":
        prompts = [EN_CLASS_NAMES[c] for c in CLASSES]
    else:
        raise ValueError(cond)
    print(f"[zeroshot:{cond}] prompts = {prompts}")
    t0 = time.time()
    tf = text_features(model, tokenizer, prompts)
    logit_scale = model.logit_scale.exp().item()

    feats, y_true, relpaths = image_features(model, "test", preprocess)
    logits = logit_scale * feats.to(DEVICE) @ tf.T
    probs = logits.softmax(dim=-1).cpu().numpy()
    dt = time.time() - t0
    return save_test_records(
        relpaths, y_true, probs, "clip", cond, ZERO_SHOT_SEED,
        {"_time_s": dt, "_vram_gb": torch.cuda.max_memory_reserved() / 2**30,
         "prompt_template": prompts[0], "logit_scale": round(logit_scale, 3),
         "latency_ms_per_img": round(dt * 1000 / len(y_true), 1),
         "throughput_img_s": round(len(y_true) / dt, 2), "timing": "end-to-end"})

def run_probe(model, preprocess):
    """线性探针：特征提取一次，3 种子训练。"""
    print("[probe] 提取冻结图像塔特征（train/val/test）…")
    t_feat = time.time()
    feats = {}
    for split in ("train", "val", "test"):
        feats[split] = image_features(model, split, preprocess)
    print(f"[probe] 特征提取完成，耗时 {time.time()-t_feat:.1f}s，维度 {feats['train'][0].shape}")

    for seed in PROBE_SEEDS:
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        Xtr, ytr, _ = feats["train"]
        Xva, yva, _ = feats["val"]
        Xte, yte, rte = feats["test"]
        g = torch.Generator().manual_seed(seed)
        head = nn.Linear(Xtr.shape[1], 6).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        best_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
        Xtr_d, ytr_t = Xtr.to(DEVICE), torch.tensor(ytr, device=DEVICE)
        for epoch in range(1, 101):
            head.train()
            perm = torch.randperm(len(Xtr_d), generator=g).to(DEVICE)
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                logits = head(Xtr_d[idx])
                loss = nn.functional.cross_entropy(logits, ytr_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                val_pred = head(Xva.to(DEVICE)).argmax(dim=-1).cpu().numpy()
            val_f1 = f1_score(yva, val_pred, labels=list(range(6)), average="macro", zero_division=0)
            if val_f1 > best_f1:
                best_f1, best_epoch, patience = val_f1, epoch, 0
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            else:
                patience += 1
                if patience >= 10:
                    break
        train_time = time.time() - t0
        head.load_state_dict(best_state)
        head.eval()
        with torch.no_grad():
            probs = head(Xte.to(DEVICE)).softmax(dim=-1).cpu().numpy()
        save_test_records(rte, yte, probs, "clip", "linear_probe", seed,
                          {"_time_s": train_time,
                           "_vram_gb": torch.cuda.max_memory_reserved() / 2**30,
                           "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
                           "early_stop": "val macro-F1 patience 10", "max_epoch": 100,
                           "optimizer": "AdamW lr1e-3 wd0.01 batch64",
                           "feat_extract_s_shared": round(time.time() - t_feat, 1)})

if __name__ == "__main__":
    self_check()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    model, preprocess, tokenizer = load_clip()
    if mode in ("all", "zeroshot"):
        for cond in ("zeroshot_en", "zeroshot_cn", "zeroshot_en_plain"):
            run_zeroshot(model, tokenizer, preprocess, cond)
    if mode in ("all", "probe"):
        run_probe(model, preprocess)
    print("[run_clip] 完成")
