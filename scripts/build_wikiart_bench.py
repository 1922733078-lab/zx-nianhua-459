#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二语料基准构建：WikiArt 10 风格 × (30 eval + 2 exemplar)/风格，确定性抽样（seed 0）。
产物：$ZX_WIKIART_DIR/bench/{style_name}/{style_id}_{idx:03d}.jpg
      docs/wikiart_bench_manifest.csv（relpath, style_id, style_name, role ∈ {eval, exemplar}）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import WIKIART_DIR
import glob
import io
import json

import numpy as np
import pandas as pd
from PIL import Image

SRC = str(WIKIART_DIR)
OUT = f"{SRC}/bench"
STYLES = {3: "Art_Nouveau", 4: "Baroque", 7: "Cubism", 9: "Expressionism", 12: "Impressionism",
          20: "Post_Impressionism", 21: "Realism", 24: "Symbolism", 23: "Romanticism", 17: "Northern_Renaissance"}
N_EVAL, N_EXEM = 30, 2

def main():
    rows = []
    for f in sorted(glob.glob(f"{SRC}/shard*.parquet")):
        df = pd.read_parquet(f)
        rows.append(df[df["style"].isin(STYLES)])
        print(f, "->", len(rows[-1]))
    df = pd.concat(rows, ignore_index=True)
    rng = np.random.default_rng(0)
    manifest = []
    for sid, name in STYLES.items():
        sub = df[df["style"] == sid].sample(frac=1.0, random_state=0).reset_index(drop=True)
        assert len(sub) >= N_EVAL + N_EXEM, f"{name} 样本不足: {len(sub)}"
        import os
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        n_ev = n_ex = 0
        for _, r in sub.iterrows():
            try:
                img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            except Exception:
                continue
            if img.size[0] < 100 or img.size[1] < 100:
                continue
            if n_ex < N_EXEM:
                role, n_ex = "exemplar", n_ex + 1
            elif n_ev < N_EVAL:
                role, n_ev = "eval", n_ev + 1
            else:
                continue
            rel = f"{name}/{sid}_{n_ev + n_ex - 1:03d}.jpg"
            img.save(f"{OUT}/{rel}", quality=92)
            manifest.append({"relpath": rel, "style_id": sid, "style_name": name, "role": role})
        print(f"{name}: eval={n_ev} exemplar={n_ex}")
    pd.DataFrame(manifest).to_csv(f"{OUT}/bench_manifest.csv", index=False)
    print("manifest 总数:", len(manifest))
    # 冻结校验
    m = pd.read_csv(f"{OUT}/bench_manifest.csv")
    assert (m.groupby("style_name")["role"].apply(lambda s: (s == "eval").sum()) == N_EVAL).all()
    assert (m.groupby("style_name")["role"].apply(lambda s: (s == "exemplar").sum()) == N_EXEM).all()
    print("冻结校验通过：10 风格 × (30 eval + 2 exemplar)")

if __name__ == "__main__":
    main()
