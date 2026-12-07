# -*- coding: utf-8 -*-
"""
build_fewshot.py — S/RS 档少样本示例清单生成
规则（确定性）：仅 train 划分；每类按（视觉质量分降序，缺陷扣分升序，新文件名升序）取前 2 张，共 12 张。
禁止从 val/test 取例——代码中显式断言。
输出：annotations/fewshot_manifest.json
只读校验，不修改任何图像文件与标注 CSV。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CSV_PATH, DATA_DIR, FEWSHOT_MANIFEST
import csv
import json
from datetime import date

from PIL import Image

DATASET = DATA_DIR

OUT = FEWSHOT_MANIFEST

CATEGORY_DIRS = ["01_门神武将", "02_童子娃娃", "03_仕女美人", "04_文官神像", "05_戏曲故事", "06_瑞兽其他"]

def main() -> int:
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # 禁止从 val/test 取例：先建立 val/test 索引，最后显式断言选例不在其中
    val_test_keys = {
        (r["类别"], r["新文件名"]) for r in rows if r["原始划分"] in ("val", "test")
    }

    examples = []
    for c in CATEGORY_DIRS:
        pool = [r for r in rows if r["类别"] == c and r["原始划分"] == "train"]
        # 显式断言：候选池内不允许出现 val/test
        assert all(r["原始划分"] == "train" for r in pool), f"{c} 候选池混入非 train 划分"
        pool.sort(
            key=lambda r: (
                -int(r["视觉质量1-5"]),  # 视觉质量分降序
                int(r["缺陷扣分"]),      # 缺陷扣分升序
                r["新文件名"],           # 新文件名升序
            )
        )
        top2 = pool[:2]
        assert len(top2) == 2, f"{c} train 不足 2 张"
        for r in top2:
            path = DATASET / c / r["新文件名"]
            assert path.is_file(), f"文件不存在：{path}"
            with Image.open(path) as im:  # 冻结前确认可读、非损坏
                im.load()
            examples.append(
                {
                    "类别": c,
                    "新文件名": r["新文件名"],
                    "绝对路径": str(path),
                    "内容描述": r["内容描述"],
                }
            )

    # 最终显式断言：12 条、每类 2 条、全部来自 train、与 val/test 零交集
    assert len(examples) == 12, f"选例总数 {len(examples)} ≠ 12"
    per_class = {c: sum(1 for e in examples if e["类别"] == c) for c in CATEGORY_DIRS}
    assert all(v == 2 for v in per_class.values()), f"每类应为 2 张，实际 {per_class}"
    for e in examples:
        key = (e["类别"], e["新文件名"])
        assert key not in val_test_keys, f"违例：{key} 属于 val/test"
        row = next(r for r in rows if r["类别"] == e["类别"] and r["新文件名"] == e["新文件名"])
        assert row["原始划分"] == "train", f"违例：{key} 在 CSV 中为 {row['原始划分']}"

    manifest = {
        "meta": {
            "用途": "S/RS 档少样本示例（S/RS 档确定性示例选择 v1.1）",
            "来源": str(CSV_PATH),
            "选择规则": "仅 train 划分；每类按（视觉质量分降序，缺陷扣分升序，新文件名升序）取前 2 张",
            "生成日期": date.today().isoformat(),
            "数量": len(examples),
            "每类张数": per_class,
        },
        "examples": examples,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"已写入：{OUT}")
    print(f"共 {len(examples)} 条：{per_class}")
    for e in examples:
        print(f"  {e['类别']} | {e['新文件名']} | 质量/扣分见 CSV | {e['内容描述']}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
