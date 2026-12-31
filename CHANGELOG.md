# Changelog

## Unreleased

- Clarified the distinction between the withdrawn v1.0.0 image archive and a local copy with reduced metadata. The historical checksum, annotations, and predictions remain unchanged.

## v1.1.0 - 2026-12-07
- Added `scripts/` (`repo_paths.py`, `analysis.py`, `dataset.py`, `metrics.py`, `validate.py`, `build_fewshot.py`, `build_wikiart_bench.py`, trial/ablation/model runners) with configurable repo-relative paths.
- Updated `README.md` and `docs/` to note first-author photography sourcing, single-annotator + professor adjudication workflow, `459` vs. `458` effective splits, and removal of `zx-nianhua-459-images-v1.0.0.zip` from GitHub Releases.

## v1.0.0 - 2026-10-29
- Initial release of annotations, criteria texts, few-shot/exclusion manifests, and 116 per-sample prediction logs with summary tables.
