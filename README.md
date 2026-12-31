# ZX-Nianhua-459: Zhuxian Woodblock New Year Print Benchmark

This repository contains the annotations, written evaluation criteria, frozen manifests, model prediction files (`116` JSONL logs), summary tables, and Python evaluation/analysis scripts (`scripts/`) for the **ZX-Nianhua-459** Zhuxian woodblock New Year print benchmark.

## Notes on Data, Annotation, and Licensing

- **Images and versions.** The first author photographed the prints in April 2026. The archived experiments used processed PNGs. The v1.0.0 image archive was withdrawn from GitHub Releases in v1.1.0. No separate license was obtained from a museum or other institution to redistribute the images.
- **Local derivative.** A later local copy omits embedded C2PA provenance metadata from 395 of the 459 PNGs. The decoded pixels are unchanged. The [published SHA-256 value](docs/SHA256SUMS-images.txt) identifies the original v1.0.0 archive only. The local copy is not distributed here, and the archived predictions have not been replaced.
- **License**: Files in this repository (CSV annotations, criteria texts, manifests, analysis tables, prediction JSONLs, and scripts) are released under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** — see `LICENSE`. Commercial use requires prior written permission (`1922733078@qq.com`).
- **Annotation workflow**: Six-class labels, 1–5 photographic quality scores, and defect tags (`background_table`, `finger_in_frame`, `colour_cast`, `crease`, etc.) were coded by one initial annotator and reviewed/adjudicated by a university professor of art and design (`manual_review` column). No multi-annotator parallel coding / inter-rater κ is reported.
- **Sample counts (`459` vs. `458`)**: `annotations/classification_and_quality.csv` lists `459` records (`train: 368`, `val: 46`, `test: 45`). One truncated PNG (`05_戏曲故事/018_举坛挥刀四人混战_IMG20260430152104.png`, missing its `IEND` chunk) is recorded in `annotations/exclusions.json` and excluded from all splits, leaving `458` effective samples (`train: 367`, `val: 46`, `test: 45`). A duplicate `"curated selection"` source folder (12 files) is likewise excluded.

## Repository Structure

| Path | Description |
|---|---|
| `annotations/classification_and_quality.csv` | Ground truth for 459 rows (6 classes `01`–`06`, quality `1`–`5`, defect scores/tags, split, review flag) |
| `annotations/fewshot_manifest.json` | Deterministic few-shot exemplar list (2 `train` exemplars per class) |
| `annotations/exclusions.json` | Excluded truncated sample metadata |
| `criteria/` | Written evaluation criteria (`criteria_six_classes.txt`, `criteria_boundary_rules.txt`, `criteria_quality_scale.txt`, and WikiArt control texts) |
| `results/raw/` | 116 per-sample prediction JSONL files |
| `results/metrics.csv` | Run-level metrics table |
| `results/analysis/` | Recomputed summary, calibration (`tempscale.csv`), stratified, boundary, efficiency, and paired bootstrap/McNemar (`significance.csv`) CSVs |
| `scripts/` | Data loading, validation, model inference runners, and `analysis.py` (`repo_paths.py` handles paths) |
| `docs/` | `DATA_FORMAT.md`, `wikiart_bench_manifest.csv` (320-item manifest; WikiArt images not included), and historical checksum record |

## Usage

### Recompute Tables from `results/raw/` (No Images Needed)

```bash
python3 scripts/analysis.py summarize
python3 scripts/analysis.py calibration
python3 scripts/analysis.py boundary
python3 scripts/analysis.py stratified
python3 scripts/analysis.py efficiency
python3 scripts/analysis.py tempscale
python3 scripts/analysis.py significance pred_m1_t1_R.jsonl pred_m2_t1_R.jsonl
```

Paths default to the local repo directories (`annotations/`, `criteria/`, `results/`). Set `ZX_ANALYSIS_DIR` to write outputs elsewhere.

### Run Inference / Data Validation Locally

Point the environment variables to your own local image and model directories before running `validate.py` or `run_*.py`:

```bash
export ZX_IMAGE_DIR=/path/to/images      # folders 01_门神武将 ... 06_瑞兽其他
export ZX_MODELS_DIR=/path/to/models     # checkpoints M1, M2, M3, M4_5, M5
export ZX_WIKIART_DIR=/path/to/wikiart   # optional WikiArt control benchmark dir
python3 scripts/validate.py
python3 scripts/run_m2.py
```

## Six Classes

- `01_门神武将` (Martial door gods): 114
- `02_童子娃娃` (Infant/child motifs): 84
- `03_仕女美人` (Ladies/beauties): 17
- `04_文官神像` (Civil-official deities): 86
- `05_戏曲故事` (Opera scenes): 124 (`123` effective after exclusion)
- `06_瑞兽其他` (Auspicious non-figural): 34

## Citation

Manuscripts under review; bibliographic citations will be updated here upon publication.
