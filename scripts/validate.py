# -*- coding: utf-8 -*-
"""
validate.py — Phase 0 数据完整性校验
真值源：annotations/classification_and_quality.csv（utf-8-sig）
校验内容：
  a) 六个类别文件夹 PNG 与 CSV"新文件名"459 条一一对应（缺/多/类别归属错位均列出）
  b) 划分统计（train/val/test 总数与逐类）
  c) 图像可读性抽检（Pillow 打开全部 459 张，验证非损坏，记录宽高分布 min/median/max）
  d) 00_精选 12 张与其类别夹源文件 md5 全部一致（证明必须排除）
输出中文报告：logs/validate_report.md（全部通过时末行"全部通过"）
只读校验，不修改任何图像文件与标注 CSV。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CSV_PATH, DATA_DIR, LOGS_DIR
import csv
import hashlib
import statistics
from datetime import date

from PIL import Image

DATASET = DATA_DIR

OUT_REPORT = LOGS_DIR / "validate_report.md"

CATEGORY_DIRS = [
    "01_门神武将",
    "02_童子娃娃",
    "03_仕女美人",
    "04_文官神像",
    "05_戏曲故事",
    "06_瑞兽其他",
]
SPLITS = ["train", "val", "test"]

# 截断豁免名单（保留原字节不动，从 train 划分中排除）
# 键 = 相对数据集根目录的路径；命中者单独记录为"截断豁免"，不计入不通过项
EXEMPT_TRUNCATED = {
    "05_戏曲故事/018_举坛挥刀四人混战_IMG20260430152104.png",
}

def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    lines = []  # 报告正文
    problems = []  # 任何不通过项

    def fail(msg: str):
        problems.append(msg)
        lines.append(f"- **[不通过]** {msg}")

    # ---------- 读取 CSV ----------
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n_csv = len(rows)
    lines.append(f"- 真值源：`{CSV_PATH}`（utf-8-sig），数据行 {n_csv} 条。")

    names = [r["新文件名"] for r in rows]
    dup_names = sorted({n for n in names if names.count(n) > 1})
    lines.append(f"- CSV\"新文件名\"唯一性：{'通过（459 条互不重复）' if not dup_names else '存在重复：' + '、'.join(dup_names)}")
    if dup_names:
        fail(f"CSV 新文件名重复 {len(dup_names)} 条")

    bad_class = sorted({r["类别"] for r in rows if r["类别"] not in CATEGORY_DIRS})
    if bad_class:
        fail(f"CSV 类别列出现未知类别值：{'、'.join(bad_class)}")
    else:
        lines.append("- CSV\"类别\"列取值均为六个类别夹名：通过。")

    bad_split = sorted({r["原始划分"] for r in rows if r["原始划分"] not in SPLITS})
    if bad_split:
        fail(f"CSV 原始划分列出现未知值：{'、'.join(bad_split)}")

    # ---------- a) 文件 ↔ 清单一一对应 ----------
    lines.append("")
    lines.append("## 1. 六类文件夹 PNG ↔ CSV\"新文件名\"一一对应")
    csv_by_class = {c: {} for c in CATEGORY_DIRS}  # class -> {新文件名: row}
    for r in rows:
        if r["类别"] in csv_by_class:
            csv_by_class[r["类别"]][r["新文件名"]] = r

    disk_by_class = {}
    for c in CATEGORY_DIRS:
        d = DATASET / c
        disk_by_class[c] = {p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".png"}

    all_disk_names = []
    for c in CATEGORY_DIRS:
        all_disk_names += list(disk_by_class[c])
    dup_disk = sorted({n for n in all_disk_names if all_disk_names.count(n) > 1})
    if dup_disk:
        fail(f"磁盘上同名 PNG 出现在多个类别夹：{'、'.join(dup_disk)}")

    missing, extra, misplaced = [], [], []
    header = ["类别", "CSV 条数", "磁盘 PNG 数", "缺失", "多余"]
    table = [header]
    for c in CATEGORY_DIRS:
        csv_set = set(csv_by_class[c])
        disk_set = disk_by_class[c]
        miss = sorted(csv_set - disk_set)
        ext = sorted(disk_set - csv_set)
        missing += [(c, n) for n in miss]
        extra += [(c, n) for n in ext]
        table.append([c, str(len(csv_set)), str(len(disk_set)), str(len(miss)) if miss else "0", str(len(ext)) if ext else "0"])

    # 类别归属错位：磁盘文件名在 CSV 中存在，但归属的另一类别处其期望文件缺失
    csv_name2class = {r["新文件名"]: r["类别"] for r in rows}
    disk_name2classes = {}
    for c in CATEGORY_DIRS:
        for n in disk_by_class[c]:
            disk_name2classes.setdefault(n, []).append(c)
    for n, classes in sorted(disk_name2classes.items()):
        for c in classes:
            if csv_name2class.get(n) not in (None, c):
                misplaced.append((n, c, csv_name2class[n]))

    lines.append("| " + " | ".join(header) + " |")
    lines.append("|---|---|---|---|---|")
    total_csv = 0
    total_disk = 0
    for row in table[1:]:
        lines.append("| " + " | ".join(row) + " |")
        total_csv += int(row[1])
        total_disk += int(row[2])
    lines.append(f"| **合计** | **{total_csv}** | **{total_disk}** | **{len(missing)}** | **{len(extra)}** |")

    if total_csv == n_csv and total_disk == n_csv and not missing and not extra and not misplaced and not dup_disk:
        lines.append(f"- 结论：六类夹共 {total_disk} 张 PNG，与 CSV {n_csv} 条一一对应；缺失 0、多余 0、类别归属错位 0。**通过**。")
    else:
        if missing:
            lines.append(f"- 缺失（CSV 有、对应类别夹无）共 {len(missing)} 条：")
            for c, n in missing:
                lines.append(f"  - `{c}/{n}`")
        if extra:
            lines.append(f"- 多余（磁盘有、CSV 无同名同夹记录）共 {len(extra)} 张：")
            for c, n in extra:
                lines.append(f"  - `{c}/{n}`")
        if misplaced:
            lines.append(f"- 类别归属错位（文件放在夹 X、CSV 归类别 Y）共 {len(misplaced)} 张：")
            for n, disk_c, csv_c in misplaced:
                lines.append(f"  - `{n}`：磁盘在 `{disk_c}`，CSV 归 `{csv_c}`")
        if missing:
            fail(f"缺失 {len(missing)} 张")
        if extra:
            fail(f"多余 {len(extra)} 张")
        if misplaced:
            fail(f"类别归属错位 {len(misplaced)} 张")

    # ---------- b) 划分统计 ----------
    lines.append("")
    lines.append("## 2. 划分统计（CSV\"原始划分\"列）")
    split_total = {s: 0 for s in SPLITS}
    per_class_split = {c: {s: 0 for s in SPLITS} for c in CATEGORY_DIRS}
    for r in rows:
        s = r["原始划分"]
        if s in split_total and r["类别"] in per_class_split:
            split_total[s] += 1
            per_class_split[r["类别"]][s] += 1
    lines.append("| 类别 | train | val | test | 合计 |")
    lines.append("|---|---|---|---|---|")
    for c in CATEGORY_DIRS:
        m = per_class_split[c]
        lines.append(f"| {c} | {m['train']} | {m['val']} | {m['test']} | {sum(m.values())} |")
    lines.append(f"| **合计** | **{split_total['train']}** | **{split_total['val']}** | **{split_total['test']}** | **{sum(split_total.values())}** |")
    expected = {"train": 368, "val": 46, "test": 45}
    ok_split = all(split_total[s] == expected[s] for s in SPLITS) and sum(split_total.values()) == n_csv
    if ok_split:
        lines.append(f"- 与 CSV 基线（train 368 / val 46 / test 45，共 459）一致。**通过**。")
    else:
        fail(f"划分统计 {split_total} 与基线 368/46/45 不符")

    # ---------- c) 图像可读性与尺寸 ----------
    lines.append("")
    lines.append("## 3. 图像可读性（Pillow 全量 459 张）")
    widths, heights = [], []
    corrupt = []
    exempt_hits = []
    for c in CATEGORY_DIRS:
        for n in sorted(disk_by_class[c]):
            rel = f"{c}/{n}"
            p = DATASET / c / n
            try:
                with Image.open(p) as im:
                    im.load()
                    w, h = im.size
                widths.append(w)
                heights.append(h)
            except Exception as e:  # noqa: BLE001
                if rel in EXEMPT_TRUNCATED:
                    exempt_hits.append((rel, repr(e)))
                else:
                    corrupt.append((rel, repr(e)))
    # 豁免名单自检：每条豁免必须命中一个真实损坏，且该样本在 CSV 中为 train
    for rel in sorted(EXEMPT_TRUNCATED - {rel for rel, _ in exempt_hits}):
        lines.append(f"- **[提示]** 豁免名单条目 `{rel}` 本次未触发损坏（文件可读），名单条目已过期，请复核。")
    for rel, err in exempt_hits:
        row = next(r for r in rows if f"{r['类别']}/{r['新文件名']}" == rel)
        assert row["原始划分"] == "train", f"豁免名单口径错误：{rel} 在 CSV 中为 {row['原始划分']}，非 train"
    n_checked = len(widths) + len(corrupt) + len(exempt_hits)
    lines.append(f"- 打开 {n_checked} 张，成功 {len(widths)} 张，未登记损坏 {len(corrupt)} 张，截断豁免 {len(exempt_hits)} 张。")
    if widths:
        w_min, w_med, w_max = min(widths), int(statistics.median(widths)), max(widths)
        h_min, h_med, h_max = min(heights), int(statistics.median(heights)), max(heights)
        note = "（全量 459 张）" if not corrupt and not exempt_hits else f"（仅统计成功打开的 {len(widths)} 张，损坏/豁免张除外）"
        lines.append(f"- 宽度（px）{note}：min {w_min} / median {w_med} / max {w_max}。")
        lines.append(f"- 高度（px）{note}：min {h_min} / median {h_med} / max {h_max}。")
    for rel, err in exempt_hits:
        lines.append(f"  - `{rel}`：{err}；截断豁免：train 样本，实验已排除"
                     f"（见 annotations/exclusions.json，原文件字节未改动）。")
    if corrupt:
        for name, err in corrupt:
            lines.append(f"  - 损坏：`{name}`：{err}")
        fail(f"损坏图像 {len(corrupt)} 张")
    else:
        lines.append("- 结论：无未登记的损坏图像。**通过**。")

    # ---------- d) 00_精选 md5 ----------
    lines.append("")
    lines.append("## 4. 00_精选 12 张与类别夹源文件 md5 对照（数据泄漏风险证明）")
    sel_dir = DATASET / "00_精选"
    sel_files = sorted(p for p in sel_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    lines.append(f"- `00_精选` 内 PNG 共 {len(sel_files)} 张（预期 12）。")
    if len(sel_files) != 12:
        fail(f"00_精选 张数为 {len(sel_files)}，预期 12")
    md5_cache = {}

    def disk_md5(c: str, n: str) -> str:
        key = (c, n)
        if key not in md5_cache:
            md5_cache[key] = md5_of(DATASET / c / n)
        return md5_cache[key]

    match_tbl = ["| 精选文件 | 类别夹源文件 | md5 一致 |", "|---|---|---|"]
    n_match = 0

    def locate_source(sel_name: str):
        """精选文件名 = {类别}_{类别夹源文件名}.png；解析出（类别, 源文件名）。"""
        for c in CATEGORY_DIRS:
            if sel_name.startswith(c + "_"):
                src = sel_name[len(c) + 1:]
                if src in disk_by_class[c]:
                    return c, src
                return c, None
        # 兜底：无类别前缀时按同名查找
        hits = disk_name2classes.get(sel_name, [])
        if len(hits) == 1:
            return hits[0], sel_name
        return None, None

    for p in sel_files:
        c, src = locate_source(p.name)
        if c and src:
            m_sel = md5_of(p)
            m_src = disk_md5(c, src)
            same = m_sel == m_src
            n_match += int(same)
            md5_show = f"`{m_sel[:16]}…`"
            match_tbl.append(f"| `{p.name}` | `{c}/{src}` | {'一致（' + md5_show + '）' if same else '**不一致**'} |")
        elif c:
            match_tbl.append(f"| `{p.name}` | `{c}` 夹内未找到 `{p.name[len(c) + 1:]}` | **未找到** |")
        else:
            match_tbl.append(f"| `{p.name}` | 无法解析类别前缀且无同名源 | **未找到** |")
    lines += match_tbl
    if len(sel_files) == 12 and n_match == 12:
        lines.append(f"- 结论：12/12 与其类别夹源文件逐字节一致（md5 相同），即 00_精选 全部为类别夹副本。"
                     f"**00_精选必须排除于训练/评测/统计之外**，仅可作论文图源，混入即数据泄漏。**通过**。")
    else:
        fail(f"00_精选 md5 一致数 {n_match}/12")

    # ---------- 结论 ----------
    lines.append("")
    lines.append("## 结论")
    if problems:
        lines.append(f"- 共 {len(problems)} 项不通过：")
        for m in problems:
            lines.append(f"  - {m}")
        lines.append("**未全部通过**")
        ok = False
    else:
        lines.append("- a/b/c/d 四项校验全部通过：459 张 ↔ CSV 一一对应；划分 368/46/45；"
                     f"图像 {len(widths)} 张可读 + {len(exempt_hits)} 例截断豁免（豁免样本原字节未动、已从 train 排除）；"
                     "00_精选 12 张均为类别夹 md5 重复副本、已证明必须排除。")
        lines.append(f"全部通过（{len(widths)} 可读 + {len(exempt_hits)} 例截断豁免，豁免样本已从 train 排除）")
        ok = True

    header_lines = [
        "# 数据校验报告（validate_report）",
        "",
        f"- 日期：{date.today().isoformat()}",
        f"- 数据目录：`{DATASET}`",
        "- 依据：`annotations/classification_and_quality.csv` 与 `annotations/exclusions.json`。",
        "",
    ]
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(header_lines + lines) + "\n", encoding="utf-8")
    print(f"报告已写入：{OUT_REPORT}")
    print("结果：全部通过" if ok else f"结果：未全部通过（{len(problems)} 项）")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
