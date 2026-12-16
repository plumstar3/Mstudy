"""A087: v2 の1時間値の2016年はすでに量子化されているか(A086 の指摘2 の確認、ラベルを読まない記述)

v2 の1時間値(補間でない・センサー1本の行)で、年ごとに
  1. 隣り合う時刻の差 |Δθ| の非零の最小値・分位点、Δθ = 0 の割合
  2. 格子の検査(q = 非零の最小値、参考 q = 0.001 の整数倍の割合)
  3. 件ごとの値の種類の数 ÷ 行の数
を全件と120件で並べる。ラベル・収量は読まない。設計は plan_queue.md の Q-106。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROCKET_DIR = Path(__file__).resolve().parents[3]
PROC = ROCKET_DIR / "data" / "processed"
OUT_DIR = ROCKET_DIR / "auto" / "outputs" / "A087"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-9
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


hr = pd.read_csv(ROCKET_DIR / "大豆元データ" / "soilmoisture_hourly_v2.csv", encoding="utf-8-sig",
                 usecols=["field_id", "year", "datetime", "VWC", "n_sensors", "interpolated"])
hr = hr[hr.field_id != 328].copy()
hr["datetime"] = pd.to_datetime(hr["datetime"])
hr = hr.sort_values(["field_id", "year", "datetime"]).reset_index(drop=True)
log(f"v2 の1時間値 {len(hr)} 行、件 {hr[['field_id', 'year']].drop_duplicates().shape[0]}")
hr["interpolated"] = hr["interpolated"].astype(str).str.lower().eq("true")
hr["use"] = (~hr["interpolated"]) & (hr["n_sensors"] == 1)
log(f"補間でない かつ センサー1本の行の割合 {hr['use'].mean():.4f}"
    f"(年ごと {hr.groupby('year')['use'].mean().round(4).to_dict()})")

meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig", usecols=["field_id", "year"])
key120 = set(zip(meta.field_id, meta.year))
hr["in120"] = [k in key120 for k in zip(hr.field_id, hr.year)]
log(f"120件のうち v2 にある件 {hr.loc[hr.in120, ['field_id', 'year']].drop_duplicates().shape[0]} / {len(meta)}")

# 隣り合う差(同じ件・1時間差・両方とも use)
g = hr.groupby(["field_id", "year"])
prev_t = g["datetime"].shift(1)
prev_v = g["VWC"].shift(1)
prev_u = g["use"].shift(1).fillna(False).astype(bool)
ok = hr["use"] & prev_u & ((hr["datetime"] - prev_t) == pd.Timedelta(hours=1))
hr["dtheta"] = np.where(ok, hr["VWC"] - prev_v, np.nan)


def grid_frac(a, q):
    r = a / q
    return float(np.mean(np.abs(r - np.round(r)) < 0.01))


rows = []
for setname, m_set in [("全件", np.ones(len(hr), bool)), ("120件", hr["in120"].values)]:
    for yr in [2016, 2017, 2018]:
        sub = hr[m_set & (hr.year == yr).values]
        d = sub["dtheta"].dropna().abs().values
        nz = d[d > EPS]
        q = nz.min() if len(nz) else np.nan
        u = sub[sub.use]
        uniq = u.groupby(["field_id", "year"])["VWC"].agg(lambda v: np.unique(np.round(v.values, 9)).size / len(v))
        th = u["VWC"].values * 1000
        rows.append({
            "set": setname, "year": yr, "n_cases": sub[["field_id", "year"]].drop_duplicates().shape[0],
            "n_rows_use": len(u), "n_diffs": len(d),
            "eq0_frac": float(np.mean(d <= EPS)) if len(d) else np.nan,
            "nz_min": q,
            "nz_q0001": np.quantile(nz, 0.001) if len(nz) else np.nan,
            "nz_q01": np.quantile(nz, 0.01) if len(nz) else np.nan,
            "nz_q05": np.quantile(nz, 0.05) if len(nz) else np.nan,
            "nz_q50": np.quantile(nz, 0.50) if len(nz) else np.nan,
            "grid_frac_qmin": grid_frac(nz, q) if len(nz) else np.nan,
            "grid_frac_q0.001": grid_frac(nz, 0.001) if len(nz) else np.nan,
            "theta_x1000_int_frac": float(np.mean(np.abs(th - np.round(th)) < 1e-6)),
            "uniq_ratio_median": float(uniq.median()),
            "uniq_ratio_min": float(uniq.min()), "uniq_ratio_max": float(uniq.max()),
        })
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "resolution_by_year.csv", index=False, encoding="utf-8-sig")
log("\n[年ごとの刻み(補間でない・センサー1本の行)]")
log(res.set_index(["set", "year"]).T.to_string(float_format=lambda v: f"{v:.6g}"))

# 最小の非零の差の近くの値(上位20個の小さい差)を年ごとに記録(読み方の補助)
log("\n[非零の |Δθ| の小さい順の20個(全件)]")
for yr in [2016, 2017, 2018]:
    d = hr.loc[hr.year == yr, "dtheta"].dropna().abs().values
    nz = np.sort(d[d > EPS])
    log(f"{yr}: " + ", ".join(f"{v:.3e}" for v in nz[:20]))

# 事前の読み方(全件で判定、120件は併記)
a = res[res.set == "全件"].set_index("year")
r16, r17 = a.loc[2016], a.loc[2017]
if r16.nz_min >= 0.0005 and r16.grid_frac_qmin >= 0.9 and not (r17.nz_min >= 0.0005 and r17.grid_frac_qmin >= 0.9):
    read = 1
elif (r16.grid_frac_qmin < 0.5 and r17.grid_frac_qmin < 0.5
      and 0.5 <= r16.nz_min / r17.nz_min <= 2 and 0.5 <= r16.nz_q01 / r17.nz_q01 <= 2):
    read = 2
else:
    read = 3
log(f"\n全件: 2016 q = {r16.nz_min:.3e}(格子 {r16.grid_frac_qmin:.3f})、2017 q = {r17.nz_min:.3e}"
    f"(格子 {r17.grid_frac_qmin:.3f})、1%点の比 {r16.nz_q01 / r17.nz_q01:.2f} → 読み方{read}")
(OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
