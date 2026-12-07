#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扩展基线对照：SigLIP-B/16（零样本 EN 模板 + 线性探针×3种子）与 ViT-B/16（timm 微调×3种子）。
数据口径与 Phase 1 完全一致（test=45 主报，train 367 微调/探针训练）。
需 HF_ENDPOINT=https://hf-mirror.com。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import METRICS_CSV, MODELS_DIR, REPO_ROOT
import json
import time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import CLASSES, EN_CLASS_NAMES, NianhuaDataset, load_image_pil

ROOT = REPO_ROOT
DEV = "cuda"
TEMPLATE = "a Chinese woodblock New Year print of {}"
EN_NAMES = [EN_CLASS_NAMES[c] for c in CLASSES]

TF_TRAIN = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
TF_EVAL = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
# ViT-B（augreg 系）专用：加 0.5/0.5 归一化（与 Phase 1 ViT-S 同口径）
NORM = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
TF_VIT_TRAIN = transforms.Compose(TF_TRAIN.transforms + [NORM])
TF_VIT_EVAL = transforms.Compose(TF_EVAL.transforms + [NORM])

def siglip_norm(x):
    # SigLIP 归一化：mean=std=0.5
    return (x - 0.5) / 0.5

def append_metrics(rows):
    import csv
    from pathlib import Path
    p = METRICS_CSV
    EXT = ["task", "ece", "brier", "mae", "pearson_r", "qwk", "latency_mean_s", "latency_sd_s"]
    existing, header = [], None
    if p.exists():
        with open(p.open(), newline="", encoding="utf-8") as f:
            r = csv.reader(f); header = next(r); existing = [x for x in r]
    if header is None:
        header = ["model", "cond", "seed", "macro_f1", "acc", "per_class_f1", "n_test",
                  "train_time_s", "vram_peak_gb", "notes"]
    for col in EXT:
        if col not in header:
            header.append(col)
    existing = [x + [""] * (len(header) - len(x)) for x in existing]
    with open(p.open(), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(existing)
        w.writerows([x + [""] * (len(header) - len(x)) for x in rows])

def train_head(model, device, epochs, lr, tag, seeds=(42, 43, 44), patience=5):
    from sklearn.metrics import f1_score
    torch.manual_seed(0)
    feats = {}
    model.eval()
    with torch.no_grad():
        for split, tf in (("train", TF_TRAIN), ("val", TF_EVAL), ("test", TF_EVAL)):
            ds = NianhuaDataset(split, transform=tf)
            dl = DataLoader(ds, batch_size=32, num_workers=2)
            xs, ys = [], []
            for im, y, _ in dl:
                im = im.to(device)
                if "siglip" in tag:
                    im = siglip_norm(im)
                x = model.encode_image(im).cpu()
                xs.append(x); ys.append(y)
            feats[split] = (torch.cat(xs), torch.cat(ys))
    for seed in seeds:
        torch.manual_seed(seed)
        head = nn.Linear(feats["train"][0].shape[1], 6).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        Xtr, ytr = feats["train"][0].to(device), feats["train"][1].to(device)
        Xva, yva = feats["val"][0].to(device), feats["val"][1].to(device)
        best, best_state, wait = 0.0, None, 0
        for ep in range(epochs):
            head.train()
            opt.zero_grad()
            out = head(Xtr)
            loss = nn.functional.cross_entropy(out, ytr)
            loss.backward(); opt.step()
            head.eval()
            with torch.no_grad():
                f1 = f1_score(yva.cpu(), head(Xva).argmax(1).cpu(), average="macro")
            if f1 > best:
                best, best_state, wait = f1, head.state_dict(), 0
            else:
                wait += 1
                if wait >= patience:
                    break
        head.load_state_dict(best_state)
        with torch.no_grad():
            Xt = feats["test"][0].to(device)
            logits = head(Xt).cpu()
            probs = torch.softmax(logits, 1)
            preds = probs.argmax(1)
        y = feats["test"][1]
        rows = []
        for i, (pr, yv, pv) in enumerate(zip(probs, y, preds)):
            rows.append({"relpath": NianhuaDataset("test").records[i]["relpath"], "split": "test",
                         "y_true": int(yv), "y_pred": int(pv),
                         "probs": [round(float(x), 6) for x in pr]})
        with open(f"{ROOT}/results/raw/pred_{tag}_seed{seed}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f1t = f1_score(y, preds, average="macro")
        print(f"[{tag} seed{seed}] test macro-F1 {f1t:.4f} (val best {best:.4f}, ep{ep})", flush=True)

def main():
    from pathlib import Path
    t0 = time.time()
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16-SigLIP", pretrained=str(MODELS_DIR / "M5" / "siglip_b16.bin"))
    preprocess = transforms.Compose([
        transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    tok = open_clip.get_tokenizer("ViT-B-16-SigLIP")
    model = model.to(DEV).eval()
    # 零样本
    from sklearn.metrics import f1_score
    texts = tok([TEMPLATE.format(n) for n in EN_NAMES]).to(DEV)
    with torch.no_grad():
        tf = model.encode_text(texts)
        tf = tf / tf.norm(dim=-1, keepdim=True)
    ds = NianhuaDataset("test", transform=None)  # 保持 PIL，用 SigLIP 原生 preprocess
    preds, ys, allp, lat = [], [], [], []
    for i in range(len(ds)):
        img, y, rel = ds[i]
        t = time.time()
        with torch.no_grad():
            im = preprocess(img).unsqueeze(0).to(DEV)
            vf = model.encode_image(im)
            vf = vf / vf.norm(dim=-1, keepdim=True)
            p = (100.0 * vf @ tf.T).softmax(-1)[0].cpu()
        lat.append(time.time() - t)
        preds.append(int(p.argmax())); ys.append(y); allp.append([round(float(v), 6) for v in p])
    with open(f"{ROOT}/results/raw/pred_siglip_zeroshot.jsonl", "w", encoding="utf-8") as f:
        for i, (rel, y, pv, pr) in enumerate(zip([ds.records[i]["relpath"] for i in range(len(ds))], ys, preds, allp)):
            f.write(json.dumps({"relpath": rel, "split": "test", "y_true": int(y), "y_pred": int(pv), "probs": pr}, ensure_ascii=False) + "\n")
    print(f"[siglip_zeroshot] macro-F1 {f1_score(ys, preds, average='macro'):.4f}", flush=True)
    train_head(model, DEV, 100, 1e-3, "siglip_linprobe")
    del model
    torch.cuda.empty_cache()
    # ViT-B/16 微调
    import timm
    vm = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=6)
    import safetensors.torch as st
    raw = st.load_file(str(MODELS_DIR / "M5" / "vitb16.safetensors"))
    # 去掉分类头权重（类别数不同），其余加载
    raw = {k: v for k, v in raw.items() if not k.startswith("head.")}
    missing = vm.load_state_dict(raw, strict=False)
    print("[vitb16] 本地权重加载，missing:", len(missing.missing_keys), "unexpected:", len(missing.unexpected_keys), flush=True)
    vm = vm.to(DEV)
    opt = torch.optim.AdamW([
        {"params": vm.patch_embed.parameters(), "lr": 3e-4},
        {"params": vm.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    from sklearn.metrics import f1_score as f1s
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        vm.head.reset_parameters()
        tr_dl = DataLoader(NianhuaDataset("train", transform=TF_VIT_TRAIN), batch_size=32, shuffle=True, num_workers=2)
        va_dl = DataLoader(NianhuaDataset("val", transform=TF_VIT_EVAL), batch_size=64, num_workers=2)
        te_dl = DataLoader(NianhuaDataset("test", transform=TF_VIT_EVAL), batch_size=64, num_workers=2)
        best, best_state, wait = 0.0, None, 0
        for ep in range(30):
            vm.train()
            for im, y, _ in tr_dl:
                im, y = im.to(DEV), y.to(DEV)
                loss = nn.functional.cross_entropy(vm(im), y)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            vm.eval(); vy, vp = [], []
            with torch.no_grad():
                for im, y, _ in va_dl:
                    vp += vm(im.to(DEV)).argmax(1).cpu().tolist(); vy += y.tolist()
            f1 = f1s(vy, vp, average="macro")
            if f1 > best:
                best, best_state, wait = f1, {k: v.clone() for k, v in vm.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 5:
                    break
        vm.load_state_dict(best_state)
        vm.eval(); ty, tp, tprobs, rels = [], [], [], []
        with torch.no_grad():
            for im, y, _ in te_dl:
                p = torch.softmax(vm(im.to(DEV)), 1).cpu()
                tprobs += p.tolist(); tp += p.argmax(1).tolist(); ty += y.tolist()
        with open(f"{ROOT}/results/raw/pred_vit_b16_seed{seed}.jsonl", "w", encoding="utf-8") as f:
            for i, (pr, yv, pv) in enumerate(zip(tprobs, ty, tp)):
                f.write(json.dumps({"relpath": NianhuaDataset("test").records[i]["relpath"], "split": "test",
                                    "y_true": int(yv), "y_pred": int(pv),
                                    "probs": [round(float(x), 6) for x in pr]}, ensure_ascii=False) + "\n")
        print(f"[vit_b16 seed{seed}] test macro-F1 {f1s(ty, tp, average='macro'):.4f} (val {best:.4f})", flush=True)
    print(f"[DONE] bases2 | {time.time()-t0:.0f}s | VRAM peak {torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)

if __name__ == "__main__":
    main()
