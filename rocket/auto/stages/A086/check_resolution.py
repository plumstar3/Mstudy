"""A086 の追加の確認(探索(事後)): fixed 版の θ の刻み(1時間値を 0.001 で丸めてから日平均した形か)を年ごとに数える。
θ × 1000 × n(n = 1〜24)のどれかが整数に近い(< 1e-6)かを見る。ラベルは読まない。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
AUTO_DIR = Path(__file__).resolve().parents[2]
PROC = AUTO_DIR.parent / "data" / "processed"
OUT_DIR = AUTO_DIR / "outputs" / "A086"

ts = pd.read_csv(PROC / "soilmoisture_timeseries_fixed.csv", encoding="utf-8-sig")
ts = ts[ts.field_id != 515]
meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig", usecols=["field_id", "year"])
ts120 = ts.merge(meta, on=["field_id", "year"])
lines = []
for lab, df in [("全件", ts), ("120件", ts120)]:
    for y, g in df.groupby("year"):
        v = g.VWC.values * 1000
        hit24 = np.abs(v * 24 - np.round(v * 24)) < 1e-6
        anyn = np.zeros(len(v), bool)
        for n in range(1, 25):
            anyn |= np.abs(v * n - np.round(v * n)) < 1e-6
        lines.append(f"{lab} {y}: 行 {len(v)}、θ×24000 が整数 {hit24.mean():.4f}、θ×1000×n(n = 1〜24)のどれかが整数 {anyn.mean():.4f}")
txt = "\n".join(lines)
print(txt)
(OUT_DIR / "resolution_check.txt").write_text(txt, encoding="utf-8")
