# -*- coding: utf-8 -*-
"""统一数据装载器。

实现说明：
- 真值源：classification_and_quality.csv（utf-8-sig），划分用"原始划分"列，标签用"类别"列（01~06）。
- 排除：00_精选（CSV 本身不含，双保险过滤）+ annotations/exclusions.json 截断豁免 1 张（train 368→367）。
- 预处理：图像长边 ≤1344px 等比缩放；不裁切、不做色彩增强；各模型原生处理差异由各 run 脚本登记。
  不应用 CSV"转正角度"旋转（保留原始拍摄角度以评测畸变与翻拍缺陷，不修改原始图像字节）。
- 类别顺序固定：01_门神武将→0 … 06_瑞兽其他→5。EN 类名 = 标准英文类名；CN 类名 = 类别列去编号前缀。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CSV_PATH, DATA_DIR, EXCLUSIONS_PATH
import json

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

CLASSES = [
    "01_门神武将",
    "02_童子娃娃",
    "03_仕女美人",
    "04_文官神像",
    "05_戏曲故事",
    "06_瑞兽其他",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
# 六类标准英文名称
EN_CLASS_NAMES = {
    "01_门神武将": "Martial door god",
    "02_童子娃娃": "Infant/child motif",
    "03_仕女美人": "Lady/beauty",
    "04_文官神像": "Civil-official deity",
    "05_戏曲故事": "Opera scene",
    "06_瑞兽其他": "Auspicious non-figural",
}
# 中文类名 = 类别列去编号前缀（门神武将/童子娃娃/仕女美人/文官神像/戏曲故事/瑞兽其他）
CN_CLASS_NAMES = {c: c.split("_", 1)[1] for c in CLASSES}

MAX_LONG_SIDE = 1344
EXPECTED_COUNTS = {"train": 367, "val": 46, "test": 45}  # 368 − 1 截断豁免

def load_exclusions():
    """返回被排除的相对路径列表（路径基准 = DATA_DIR）。"""
    with open(EXCLUSIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [item["path"] for item in data.get("excluded_from_train", [])]

def load_manifest():
    """读 CSV，返回记录列表：{relpath, class_name, label, split, filename}。"""
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    excluded = set(load_exclusions())
    records = []
    for _, row in df.iterrows():
        cls = str(row["类别"])
        fname = str(row["新文件名"])
        relpath = f"{cls}/{fname}"
        if cls == "00_精选":
            raise RuntimeError(f"CSV 出现 00_精选，非法包含 00_精选：{relpath}")
        if relpath in excluded:
            continue  # 截断豁免（exclusions.json 唯一排除来源）
        records.append(
            {
                "relpath": relpath,
                "path": str(DATA_DIR / cls / fname),
                "class_name": cls,
                "label": CLASS_TO_IDX[cls],
                "split": str(row["原始划分"]),
                "filename": fname,
            }
        )
    return records

def get_split(split):
    """按划分取记录列表，保持 CSV 顺序（确定性）。"""
    assert split in ("train", "val", "test"), split
    return [r for r in load_manifest() if r["split"] == split]

def load_image_pil(path):
    """读图 → RGB → 长边 ≤1344 等比缩放。不旋转、不裁切、不动色彩。"""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    long_side = max(w, h)
    if long_side > MAX_LONG_SIDE:
        scale = MAX_LONG_SIDE / long_side
        img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    return img

class NianhuaDataset(Dataset):
    """统一数据集：transform 由各模型脚本注入（原生处理差异在各自脚本登记）。"""

    def __init__(self, split, transform=None):
        self.records = get_split(split)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        img = load_image_pil(rec["path"])
        if self.transform is not None:
            img = self.transform(img)
        return img, rec["label"], rec["relpath"]

def self_check():
    """自检：各划分样本数、逐类分布、排除生效、无 00_精选。"""
    records = load_manifest()
    assert len(records) == 367 + 46 + 45, f"总数 {len(records)} != 458"
    by_split = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    for s, expected in EXPECTED_COUNTS.items():
        n = len(by_split[s])
        status = "通过" if n == expected else "失败"
        print(f"[self_check] {s}: {n}（预期 {expected}）{status}")
        assert n == expected, (s, n, expected)
    # 逐类分布
    print("[self_check] 划分×类别分布：")
    header = "类别          train  val  test"
    print(header)
    for c in CLASSES:
        counts = [sum(1 for r in by_split[s] if r["class_name"] == c) for s in ("train", "val", "test")]
        print(f"{c}   {counts[0]:5d} {counts[1]:4d} {counts[2]:4d}")
    # 排除生效证明
    excluded = load_exclusions()
    all_rel = {r["relpath"] for r in records}
    for p in excluded:
        assert p not in all_rel, f"豁免样本未被排除：{p}"
        assert (DATA_DIR / p).exists(), f"豁免样本磁盘文件应在（原字节不动）：{p}"
    print(f"[self_check] exclusions.json 豁免 {len(excluded)} 张：均已从装载器排除，磁盘原字节未动。通过")
    # 00_精选 不在任何记录中
    assert not any("00_精选" in r["relpath"] for r in records)
    print("[self_check] 00_精选 0 张进入装载器。通过")
    # EN/CN 类名完整性
    assert len(EN_CLASS_NAMES) == 6 and len(CN_CLASS_NAMES) == 6
    print("[self_check] EN 类名:", [EN_CLASS_NAMES[c] for c in CLASSES])
    print("[self_check] CN 类名:", [CN_CLASS_NAMES[c] for c in CLASSES])
    print("[self_check] 全部通过：train 367 / val 46 / test 45。")
    return by_split

if __name__ == "__main__":
    self_check()
