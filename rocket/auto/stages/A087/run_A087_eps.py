"""A087 の追加(探索(事後)): 非零のしきい値を 1e-6 にした刻みの確認

主(run_A087.py)では非零の最小値が float32 の表現の誤差(約 1e-9〜1e-8)で決まったので、
しきい値 1e-6 で同じ量を計算し直し、非零の |Δθ| の離散の段(多い値の上位)を年ごとに並べる。
ラベル・収量は読まない。設計は plan_queue.md の Q-106 の「追加」。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROCKET_DIR = Path(__file__).resolve().parents[3]
PROC = ROCKET_DIR / "data" / "processed"
OUT_DIR = ROCKET_DIR / "auto" / "outputs" / "A087"
EPS = 1e-6
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


hr = pd.read_csv(ROCKET_DIR / "大豆元データ" / "soilmoisture_hourly_v2.csv", encoding="utf-8-sig",
                 usecols=["field_id", "year", "datetime", "VWC", "n_sensors", "interpolated"])
hr = hr[hr.field_id != 328].copy()
hr["datetime"] = pd.to_datetime(hr["datetime"])
hr = hr.sort_values(["field_id", "year", "datetime"]).reset_index(drop=True)
hr["interpolated"] = hr["interpolated"].astype(str).str.lower().eq("true")
hr["use"] = (~hr["interpolated"]) & (hr["n_sensors"] == 1)
meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig", usecols=["field_id", "year"])
key120 = set(zip(meta.field_id, meta.year))
hr["in120"] = [k in key120 for k in zip(hr.field_id, hr.year)]

g = hr.groupby(["field_id", "year"])
prev_t = g["datetime"].shift(1)
prev_v = g["VWC"].shift(1)
prev_u = g["use"].shift(1).fillna(False).astype(bool)
ok = hr["use"] & prev_u & ((hr["datetime"] - prev_t) == pd.Timedelta(hours=1))
hr["dtheta"] = np.where(ok, hr["VWC"] - prev_v, np.nan)

# float32 の確認: 値を float32 にして戻すと元と同じか
v = hr["VWC"].values
log(f"VWC を float32 にして戻しても同じ値の割合 {np.mean(v.astype(np.float32).astype(np.float64) == v):.4f}"
    f"(年ごと {pd.Series(v.astype(np.float32).astype(np.float64) == v).groupby(hr.year.values).mean().round(4).to_dict()})")


def grid_frac(a, q):
    r = a / q
    return float(np.mean(np.abs(r - np.round(r)) < 0.01))


rows, top_rows = [], []
for setname, m_set in [("全件", np.ones(len(hr), bool)), ("120件", hr["in120"].values)]:
    for yr in [2016, 2017, 2018]:
        d = hr.loc[m_set & (hr.year == yr).values, "dtheta"].dropna().abs().values
        nz = d[d > EPS]
        q = nz.min()
        r6 = np.round(nz, 6)
        vals, cnt = np.unique(r6, return_counts=True)
        order = np.argsort(-cnt)
        top10_share = cnt[order[:10]].sum() / len(nz)
        rows.append({
            "set": setname, "year": yr, "n_diffs": len(d),
            "eq0_frac": float(np.mean(d <= EPS)),
            "nz_min": q, "nz_q01": np.quantile(nz, 0.01), "nz_q05": np.quantile(nz, 0.05),
            "nz_q50": np.quantile(nz, 0.5),
            "grid_frac_qmin": grid_frac(nz, q), "grid_frac_q0.001": grid_frac(nz, 0.001),
            "n_distinct_nz_1e-6": len(vals), "top10_share": top10_share,
        })
        for rank, i in enumerate(order[:10], 1):
            top_rows.append({"set": setname, "year": yr, "rank": rank, "abs_dtheta": vals[i],
                             "count": int(cnt[i]), "share": cnt[i] / len(nz)})
res = pd.DataFrame(rows)
top = pd.DataFrame(top_rows)
res.to_csv(OUT_DIR / "resolution_by_year_eps1e-6.csv", index=False, encoding="utf-8-sig")
top.to_csv(OUT_DIR / "top_steps_eps1e-6.csv", index=False, encoding="utf-8-sig")
log("\n[年ごとの刻み(しきい値 1e-6、補間でない・センサー1本の行)]")
log(res.set_index(["set", "year"]).T.to_string(float_format=lambda x: f"{x:.6g}"))
log("\n[非零の |Δθ|(1e-6 で丸め)の多い順の上位10個(全件)]")
for yr in [2016, 2017, 2018]:
    t = top[(top.set == "全件") & (top.year == yr)]
    log(f"{yr}: " + ", ".join(f"{r.abs_dtheta:.6f}({r.share:.3f})" for r in t.itertuples()))

a = res[res.set == "全件"].set_index("year")
r16, r17 = a.loc[2016], a.loc[2017]
if r16.nz_min >= 0.0005 and r16.grid_frac_qmin >= 0.9 and not (r17.nz_min >= 0.0005 and r17.grid_frac_qmin >= 0.9):
    read = 1
elif (r16.grid_frac_qmin < 0.5 and r17.grid_frac_qmin < 0.5
      and 0.5 <= r16.nz_min / r17.nz_min <= 2 and 0.5 <= r16.nz_q01 / r17.nz_q01 <= 2):
    read = 2
else:
    read = 3
log(f"\n全件(しきい値 1e-6): 2016 q = {r16.nz_min:.3e}(格子 {r16.grid_frac_qmin:.3f})、2017 q = {r17.nz_min:.3e}"
    f"(格子 {r17.grid_frac_qmin:.3f})、最小値の比 {r16.nz_min / r17.nz_min:.2f}、1%点の比 {r16.nz_q01 / r17.nz_q01:.2f}"
    f" → 読み方{read}")
(OUT_DIR / "run_log_eps.txt").write_text("\n".join(LOG), encoding="utf-8")
