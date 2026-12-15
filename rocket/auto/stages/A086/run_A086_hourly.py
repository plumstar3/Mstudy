"""A086 の追加(探索(事後)): 1時間値の段階で小数第3位に丸めたときの、日平均の雨の日・N・NP への影響

v2 の丸めていない1時間値から、120件のうち v2 にある件で
  (a) 1時間値をそのまま日平均 (b) 1時間値を小数第3位に丸めてから日平均
を作り(同じ時間だけ)、段階29の定義(k = 3)で t = −3〜59 の雨の日・N・NP を作って比べる。
ラベル・収量は読まない。設計は plan_queue.md の Q-105 の「追加」。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_A086 import components, PROC, OUT_DIR  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROCKET_DIR = Path(__file__).resolve().parents[3]
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig", usecols=["field_id", "year"])
fl = pd.read_csv(PROC / "field_year_labeled.csv", encoding="utf-8-sig", usecols=["field_id", "year", "flower_date"])
fl["flower_date"] = pd.to_datetime(fl["flower_date"])
meta = meta.merge(fl, on=["field_id", "year"], how="left")

hr = pd.read_csv(ROCKET_DIR / "大豆元データ" / "soilmoisture_hourly_v2.csv", encoding="utf-8-sig",
                 usecols=["field_id", "year", "datetime", "VWC"])
hr = hr.merge(meta[["field_id", "year"]], on=["field_id", "year"])
hr["date"] = pd.to_datetime(hr["datetime"]).dt.normalize()
hr["VWC_r"] = np.round(hr["VWC"], 3)
day = hr.groupby(["field_id", "year", "date"]).agg(a=("VWC", "mean"), b=("VWC_r", "mean"), n=("VWC", "size"))
log(f"v2 の1時間値がある件 {day.reset_index()[['field_id', 'year']].drop_duplicates().shape[0]} / {len(meta)}")
# v2 の2016年の1時間値が丸められていないことの確認
v16 = hr.loc[hr.year == 2016, "VWC"].values * 1000
log(f"v2 の2016年の1時間値で θ×1000 が整数の割合 {np.mean(np.abs(v16 - np.round(v16)) < 1e-6):.4f}(丸めていなければ小さい)")

TA = np.full((len(meta), 63), np.nan)
TB = np.full((len(meta), 63), np.nan)
for i, r in meta.iterrows():
    key = (r.field_id, r.year)
    if key not in day.index.droplevel(2):
        continue
    s = day.loc[key]
    for j, t in enumerate(range(-3, 60)):
        d = r.flower_date + pd.Timedelta(days=t)
        if d in s.index:
            TA[i, j], TB[i, j] = s.loc[d, "a"], s.loc[d, "b"]

ok = ~np.isnan(TA[:, 3:]).any(axis=1)
log(f"窓の中(t = 0〜59)がそろう件 {int(ok.sum())}(年 {meta.year[ok].value_counts().sort_index().to_dict()})")
log(f"日平均の差 |b − a| の最大 {np.nanmax(np.abs(TB - TA)):.2e}、中央値 {np.nanmedian(np.abs(TB - TA)):.2e}")
dA, rainA, postA, NA, NPA = components(TA[ok])
dB, rainB, postB, NB, NPB = components(TB[ok])
yr = meta.year.values[ok]
rows = []
for lab, mm in [("全年", np.ones(ok.sum(), bool)), ("2016", yr == 2016), ("2017", yr == 2017), ("2018", yr == 2018)]:
    rc0, rc1 = rainA[mm].sum(axis=1), rainB[mm].sum(axis=1)
    npn0, npn1 = (NPA[mm] < 0).sum(axis=1), (NPB[mm] < 0).sum(axis=1)
    prs = [np.corrcoef(a, b)[0, 1] for a, b in zip(NPA[mm], NPB[mm]) if a.std() > 0 and b.std() > 0]
    rows.append({
        "set": lab, "n": int(mm.sum()),
        "dtheta_eq0_a": (dA[mm] == 0).mean(), "dtheta_eq0_b": (dB[mm] == 0).mean(),
        "rain_rel_change_mean": np.mean(np.abs(rc1 - rc0) / rc0),
        "rain_change_signed_mean": np.mean(rc1 - rc0),
        "rain_flip_day_frac": (rainA[mm] != rainB[mm]).mean(),
        "NPnz_flip_day_frac": ((NPA[mm] < 0) != (NPB[mm] < 0)).mean(),
        "Nnz_flip_day_frac": ((NA[mm] < 0) != (NB[mm] < 0)).mean(),
        "sp_rain_count": spearmanr(rc0, rc1).statistic,
        "sp_NP_mean": spearmanr(NPA[mm].mean(axis=1), NPB[mm].mean(axis=1)).statistic,
        "sp_N_mean": spearmanr(NA[mm].mean(axis=1), NB[mm].mean(axis=1)).statistic,
        "sp_NP_nonzero": spearmanr(npn0, npn1).statistic,
        "NP_series_pearson_median": np.median(prs), "NP_series_pearson_min": np.min(prs),
    })
sim = pd.DataFrame(rows)
sim.to_csv(OUT_DIR / "rounding_sim_hourly.csv", index=False, encoding="utf-8-sig")
log("\n[1時間値を丸めてから日平均(v2、探索(事後))]")
log(sim.T.to_string(header=False, float_format=lambda v: f"{v:.4f}"))
s0 = sim.iloc[0]
rel, sp = s0.rain_rel_change_mean, s0.sp_rain_count
read = 1 if (rel >= 0.20 or sp < 0.8) else (2 if (rel < 0.05 and sp >= 0.95) else 3)
log(f"\n全年: 雨の日の数の相対変化の平均 {rel:.4f}、Spearman {sp:.4f} → 読み方{read}")
(OUT_DIR / "run_log_hourly.txt").write_text("\n".join(LOG), encoding="utf-8")
