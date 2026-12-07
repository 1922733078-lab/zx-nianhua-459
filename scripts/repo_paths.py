# -*- coding: utf-8 -*-
"""Default repository and environment-overridable paths."""
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("ZX_ROOT", Path(__file__).resolve().parent.parent))
ANNOTATIONS_DIR = REPO_ROOT / "annotations"
CRITERIA_DIR = REPO_ROOT / "criteria"
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
ANALYSIS_DIR = Path(os.environ.get("ZX_ANALYSIS_DIR", str(RESULTS_DIR / "analysis")))
METRICS_CSV = RESULTS_DIR / "metrics.csv"
LOGS_DIR = REPO_ROOT / "logs"

CSV_PATH = Path(os.environ.get("ZX_CSV_PATH", str(ANNOTATIONS_DIR / "classification_and_quality.csv")))
EXCLUSIONS_PATH = ANNOTATIONS_DIR / "exclusions.json"
FEWSHOT_MANIFEST = ANNOTATIONS_DIR / "fewshot_manifest.json"
WIKIART_MANIFEST = DOCS_DIR / "wikiart_bench_manifest.csv"

# Local external directories (not included in repository)
DATA_DIR = Path(os.environ.get("ZX_IMAGE_DIR", str(REPO_ROOT / "images")))
WIKIART_DIR = Path(os.environ.get("ZX_WIKIART_DIR", str(REPO_ROOT / "wikiart")))
MODELS_DIR = Path(os.environ.get("ZX_MODELS_DIR", str(REPO_ROOT / "models")))
