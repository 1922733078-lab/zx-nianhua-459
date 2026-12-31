# Data Format

## `annotations/classification_and_quality.csv`
459 rows (`368 train`, `46 val`, `45 test`; 458 effective after excluding the truncated sample in `annotations/exclusions.json`). Columns (UTF-8 with BOM): `类别`, `新文件名`, `原始文件名`, `原始划分`, `画面主体`, `内容描述`, `视觉质量1-5`, `缺陷扣分`, `问题标记`, `转正角度`, `人工复核`, `入选精选`, `论文图面板`.

## `results/raw/*.jsonl`
One JSON object per line per model, task, and condition:
- `relpath`: relative image path
- `split`: `test` / `val` / `full` / `art_test`
- `y_true`, `y_true_name`: ground-truth class id and label
- `y_pred`: predicted class id or quality grade
- `probs`: candidate class or score probabilities
- `latency_s`: per-sample latency in seconds
- `_t2_` files also include `digit_raw` / `digit_exp` / `answer_text`

Naming pattern: `pred_{model}_{task}_{condition}[_variant][_split].jsonl` (`m1` JEV-27B-VL Q4, `m2` Qwen3-VL-8B, `m3` Qwen3-VL-30B-A3B, `vit_s16`, `vit_b16`, `resnet50`, `clip`, `siglip`; conditions `N/R/S/RS/S2/RS2/Rdef/Rbr/Rop/K1/K2/K4/Rfix/Rfix2`).

## Recomputing Tables
Tables in `results/analysis/` (`summary_table.csv`, `significance.csv`, `boundary_cases.csv`, `stratified.csv`, `efficiency.csv`, `tempscale.csv`) can be recomputed from `results/raw/*.jsonl` via `python3 scripts/analysis.py <command>` (seed `0`, 10k bootstrap + McNemar test).

## Image archive versions

The [historical checksum](SHA256SUMS-images.txt) applies to the original v1.0.0 ZIP of processed PNGs, withdrawn in v1.1.0. A later local derivative has different file bytes because embedded provenance metadata was removed. The image pixels, filenames, and annotations are unchanged. A file without embedded credentials may still have undergone image processing. Neither archive is available from GitHub Releases.
