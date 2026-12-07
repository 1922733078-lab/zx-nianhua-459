# -*- coding: utf-8 -*-
"""M4/M5 微调基线：ViT-S/16（ImageNet1K）与 ResNet-50（ImageNet1K V1），各 3 种子。

实现说明：
- ViT-S/16 权重渠道：torchvision 无 ViT-S/16（仅 B/L/H 变体），选用 timm
  `vit_small_patch16_224.augreg_in1k`（ViT-S/16 的 ImageNet1K 官方监督权重，AugReg；hf-mirror 下载，
  state_dict 副本位于 $ZX_MODELS_DIR/M4_5/vit_s16_augreg_in1k.pth）。与 ViT-S/16 基线设置一致。
- ResNet-50：torchvision IMAGENET1K V1 权重（resnet50-0676ba61.pth 落 M4_5/）。
- 训练：输入 224；增广仅 RandomResizedCrop(224, scale=(0.7,1.0)) + 水平翻转 + Normalize（禁用色彩增广）；
  AdamW lr 3e-4(backbone)/1e-3(head)，weight_decay 0.01，cosine T_max=30，
  batch 32，max 30 epoch，val macro-F1 早停 patience 5（恢复最优权重再测 test）；种子 42/43/44。
- 推理（val/test）：Resize(256)+CenterCrop(224)。
- Normalize 用各模型原生 ImageNet 统计量：ViT-S(augreg) mean=std=0.5；ResNet-50 用 ImageNet mean/std（notes 登记）。
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import MODELS_DIR, RAW_DIR
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "M4_5" / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "M4_5" / "torch_home"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet50

from dataset import NianhuaDataset, self_check
from metrics import (RAW_DIR, append_metrics_row, compute_metrics,
                     write_pred_jsonl)

M4_5 = MODELS_DIR / "M4_5"
DEVICE = "cuda"
SEEDS = [42, 43, 44]
MAX_EPOCH = 30
PATIENCE = 5
BATCH = 32
IMAGENET_MEAN_STD = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
HALF_MEAN_STD = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_tf(mean_std):
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*mean_std),
    ])

def eval_tf(mean_std):
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(*mean_std),
    ])

def ensure_resnet50_weights():
    """torchvision ResNet50 IMAGENET1K_V1 权重（重试一次）。"""
    from torchvision.models import ResNet50_Weights
    url = ResNet50_Weights.IMAGENET1K_V1.url
    local = M4_5 / Path(url).name
    if not local.exists():
        M4_5.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            try:
                print(f"[weights] 下载 {url}（第 {attempt} 次）")
                urllib.request.urlretrieve(url, local)
                break
            except Exception as e:
                print(f"[weights] 失败：{e}")
                if attempt == 2:
                    raise
    assert local.exists() and local.stat().st_size > 5e7, local
    return local

def ensure_vit_s16_weights():
    """timm vit_small_patch16_224.augreg_in1k（ImageNet1K）→ state_dict 落 M4_5（重试一次）。"""
    import timm
    local = M4_5 / "vit_s16_augreg_in1k.pth"
    if not local.exists():
        M4_5.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            try:
                m = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=True)
                torch.save(m.state_dict(), local)
                del m
                break
            except Exception as e:
                print(f"[weights] timm 下载失败（第 {attempt} 次）：{e}")
                if attempt == 2:
                    raise
    assert local.exists() and local.stat().st_size > 5e7, local
    return local

def build_model(name):
    """返回 (model, mean_std, head_param_names)。预训练权重全量载入后替换 6 类头。"""
    if name == "resnet50":
        sd_path = ensure_resnet50_weights()
        model = resnet50(weights=None)
        model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, 6)
        head_names = ("fc",)
        mean_std = IMAGENET_MEAN_STD
    elif name == "vit_s16":
        sd_path = ensure_vit_s16_weights()
        import timm
        model = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=False, num_classes=1000)
        model.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        model.head = nn.Linear(model.embed_dim, 6)
        head_names = ("head",)
        mean_std = HALF_MEAN_STD
    else:
        raise ValueError(name)
    return model.to(DEVICE), mean_std, head_names

def param_groups(model, head_names):
    head, backbone = [], []
    for n, p in model.named_parameters():
        (head if any(n.startswith(h) or f".{h}" in n for h in head_names) else backbone).append(p)
    assert head, "head 参数组为空"
    return [{"params": backbone, "lr": 3e-4}, {"params": head, "lr": 1e-3}]

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ys, preds, probs_all = [], [], []
    for imgs, labs, _ in loader:
        logits = model(imgs.to(DEVICE, non_blocking=True))
        probs = logits.softmax(dim=-1)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        ys.extend(labs.tolist())
        probs_all.append(probs.cpu())
    return ys, preds, torch.cat(probs_all).numpy()

def run_one(name, seed, mean_std=None):
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model, mean_std, head_names = build_model(name)  # 每种子重载预训练权重；mean_std 按模型原生
    train_ds = NianhuaDataset("train", transform=train_tf(mean_std))
    val_ds = NianhuaDataset("val", transform=eval_tf(mean_std))
    test_ds = NianhuaDataset("test", transform=eval_tf(mean_std))
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=4,
                              pin_memory=True, generator=g, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(param_groups(model, head_names), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCH)
    best_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, MAX_EPOCH + 1):
        model.train()
        for imgs, labs, _ in train_loader:
            logits = model(imgs.to(DEVICE, non_blocking=True))
            loss = nn.functional.cross_entropy(logits, labs.to(DEVICE, non_blocking=True))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        ys, preds, _ = evaluate(model, val_loader)
        val_f1 = f1_score(ys, preds, labels=list(range(6)), average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    t_test = time.time()
    y_true, y_pred, probs = evaluate(model, test_loader)
    test_time = time.time() - t_test
    m = compute_metrics(y_true, y_pred)
    out = RAW_DIR / f"pred_{name}_finetune_seed{seed}.jsonl"
    rels = [r["relpath"] for r in test_ds.records]
    records = [{"relpath": rels[i], "split": "test", "y_true": y_true[i],
                "y_pred": int(y_pred[i]), "probs": probs[i]} for i in range(len(y_true))]
    n = write_pred_jsonl(out, records)
    assert n == 45, n
    notes = (f"best_epoch={best_epoch} stop@{epoch} best_val_macroF1={best_f1:.4f}; "
             f"AdamW lr3e-4/1e-3 wd0.01 cosineT30 batch32; aug=RRC0.7-1.0+flip; "
             f"test_throughput={45/test_time:.1f}img/s")
    append_metrics_row(name, "finetune", seed, m["macro_f1"], m["acc"],
                       m["per_class_f1"], m["per_class_n"], n_test=n,
                       train_time_s=train_time,
                       vram_peak_gb=torch.cuda.max_memory_reserved() / 2**30, notes=notes)
    print(f"[{name}/seed{seed}] macro-F1={m['macro_f1']:.4f} acc={m['acc']:.4f} "
          f"best_epoch={best_epoch} stop@{epoch} train={train_time:.0f}s "
          f"vram={torch.cuda.max_memory_reserved()/2**30:.2f}GB")

if __name__ == "__main__":
    self_check()
    name = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = {"resnet50": ["resnet50"], "vit_s16": ["vit_s16"],
             "all": ["vit_s16", "resnet50"]}[name]
    for nm in names:
        for seed in SEEDS:
            run_one(nm, seed, None)  # mean_std 在 build_model 内按模型返回
    print("[run_ft] 完成")
