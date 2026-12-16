"""A090: 系列ごとのセンサー機種の手がかり(元Excel の注記)と値の刻みの対応(ラベルを読まない記述)

設計は plan_queue.md の Q-109(計算の前に記入)。
- 機種: カタログの header_text・block_header に「10HS」「EC-5」があればそれ(系列の文字)、
  無ければ同じファイル・シートの sheet_notes の機種の文字(1種類ならそれ、2種類以上は「混在」、無ければ「不明」)
- 刻み: raw_long の元の値の時刻順の隣どうしの |Δθ| > 1e-6 を 1e-6 で丸めた最頻値 q_mode
- 120件の市町村×年ごとに機種の区分・刻みの区分が1種類か
ラベル(meta.csv の y)・収量は読まない。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROCKET_DIR = Path(__file__).resolve().parents[3]
RAW = ROCKET_DIR / "大豆元データ"
PROC = ROCKET_DIR / "data" / "processed"
OUT_DIR = ROCKET_DIR / "auto" / "outputs" / "A090"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-6
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


def models_in(text):
    t = str(text)
    found = set()
    if re.search(r"10HS", t, flags=re.I):
        found.add("10HS")
    if re.search(r"EC-?5", t, flags=re.I):
        found.add("EC-5")
    return found


# ---- カタログと機種 ----
cat = pd.read_csv(RAW / "soilmoisture_series_catalog.csv", encoding="utf-8-sig")
cat = cat[cat.variable == "vwc"].copy()
sheet_models = {}
for (f, s), g in cat.groupby(["source_file", "sheet"]):
    ms = set()
    for t in g["sheet_notes"].dropna().unique():
        ms |= models_in(t)
    sheet_models[(f, s)] = ms


def assign(row):
    ms = models_in(row["header_text"]) | models_in(row["block_header"])
    if len(ms) == 1:
        return next(iter(ms)), "系列の文字"
    if len(ms) >= 2:
        return "混在", "系列の文字"
    ms = sheet_models[(row["source_file"], row["sheet"])]
    if len(ms) == 1:
        return next(iter(ms)), "シートの文字"
    if len(ms) >= 2:
        return "混在", "シートの文字"
    return "不明", "不明"


cat[["model", "model_src"]] = cat.apply(lambda r: pd.Series(assign(r)), axis=1)

# ---- 刻み ----
raw = pd.read_csv(RAW / "soilmoisture_raw_long.csv", encoding="utf-8-sig", usecols=["series_id", "datetime", "value"])
raw = raw[raw.series_id.isin(cat.series_id)].copy()
raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
raw = raw.dropna(subset=["value"])
raw["datetime"] = pd.to_datetime(raw["datetime"], format="mixed")
raw = raw.sort_values(["series_id", "datetime"])
raw["d"] = raw.groupby("series_id")["value"].diff().abs()


def on_grid(x, q):
    r = x / q
    return (np.round(r) >= 1) & (np.abs(r - np.round(r)) < 0.01)  # 段の1%以内


rows = []
for sid, g in raw.groupby("series_id"):
    d = g["d"].dropna().values
    nz = d[d > EPS]
    rec = {"series_id": sid, "n_val": len(g), "n_nz": len(nz), "eq0_frac": np.nan, "q_mode": np.nan,
           "grid850": np.nan, "grid283": np.nan, "vwc_med": float(np.median(g["value"]))}
    if len(d):
        rec["eq0_frac"] = float(np.mean(d <= EPS))
    if len(nz):
        rd = np.round(nz, 6)
        vals, cnt = np.unique(rd, return_counts=True)
        rec["q_mode"] = float(vals[np.argmax(cnt)])
        rec["q_mode_share"] = float(cnt.max() / len(nz))
        rec["grid850"] = float(np.mean(on_grid(nz, 0.000850)))
        rec["grid283"] = float(np.mean(on_grid(nz, 0.000283)))
    rows.append(rec)
q = pd.DataFrame(rows)


def q_class(x):
    if not np.isfinite(x):
        return "値なし"
    if abs(x / 0.000850 - 1) <= 0.02:
        return "0.00085"
    if abs(x / 0.000283 - 1) <= 0.02:
        return "0.000283"
    return "その他"


q["q_class"] = q["q_mode"].map(q_class)
ser = cat.merge(q, on="series_id", how="left")
ser.to_csv(OUT_DIR / "series_model_step.csv", index=False, encoding="utf-8-sig")

# ---- 圃場×年への対応 ----
mp = pd.read_csv(RAW / "soilmoisture_field_series_map.csv", encoding="utf-8-sig")
st = pd.read_csv(PROC / "field_year_static.csv", encoding="utf-8-sig", usecols=["field_id", "year", "muniCd"],
                 dtype={"muniCd": str})
meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig", usecols=["field_id", "year", "muniyear"])
key120 = set(zip(meta.field_id, meta.year))
ser_idx = ser.set_index("series_id")

fy = []
for _, r in mp.iterrows():
    ids = [int(float(x)) for x in re.split(r"[;,\s]+", str(r["matched_series"])) if x not in ("", "nan")]
    ms = sorted({ser_idx.at[i, "model"] for i in ids if i in ser_idx.index})
    qs = sorted({ser_idx.at[i, "q_class"] for i in ids if i in ser_idx.index})
    srcs = sorted({ser_idx.at[i, "model_src"] for i in ids if i in ser_idx.index})
    fy.append({"field_id": r.field_id, "year": r.year, "place": r.place, "series": ";".join(map(str, ids)),
               "n_series": len(ids), "model": "+".join(ms) if ms else "対応なし",
               "model_src": "+".join(srcs), "q_class": "+".join(qs) if qs else "対応なし",
               "source_file": ";".join(sorted({ser_idx.at[i, "source_file"] for i in ids if i in ser_idx.index})),
               "sheet": ";".join(sorted({str(ser_idx.at[i, "sheet"]) for i in ids if i in ser_idx.index}))})
fy = pd.DataFrame(fy).merge(st, on=["field_id", "year"], how="right")
fy["in120"] = [k in key120 for k in zip(fy.field_id, fy.year)]
fy["muniyear"] = fy["muniCd"].astype(str) + "_" + fy["year"].astype(str)
fy.to_csv(OUT_DIR / "fieldyear_model_step.csv", index=False, encoding="utf-8-sig")

# ---- 集計 ----
log(f"vwc の系列 {len(ser)}、値のある系列 {int((ser.n_val > 0).sum())}")
log(f"圃場×年 {len(fy)}(対応なし {int((fy.model == '対応なし').sum())})、120件の中 {int(fy.in120.sum())}")
log("")
log("[1] 系列: 機種 × 出どころ × 年")
log(ser.pivot_table(index=["model", "model_src"], columns="year", values="series_id", aggfunc="count", fill_value=0).to_string())
log("")
log("[1] 圃場×年: 機種 × 年(全件 / 120件)")
log(pd.crosstab(fy.model, fy.year, margins=True).to_string())
log(pd.crosstab(fy[fy.in120].model, fy[fy.in120].year, margins=True).to_string())
log("")
log("[2] 系列: 機種 × 刻みの区分(値のある系列)")
s2 = ser[ser.n_nz > 0]
log(pd.crosstab([s2.model, s2.year], s2.q_class, margins=True).to_string())
log("")
log("[2] 圃場×年(120件): 機種 × 刻みの区分")
f120 = fy[fy.in120]
log(pd.crosstab(f120.model, f120.q_class, margins=True).to_string())
log("")
log("[2] 系列の q_mode の値(上位、値のある系列)")
log(s2.q_mode.round(6).value_counts().head(12).to_string())
log("")
log("[3] 120件の市町村×年ごとの区分の数")
grp = f120.groupby("muniyear").agg(n=("field_id", "size"), n_model=("model", "nunique"), n_q=("q_class", "nunique"),
                                   models=("model", lambda x: ",".join(sorted(set(x)))),
                                   qs=("q_class", lambda x: ",".join(sorted(set(x)))),
                                   sheets=("sheet", lambda x: ",".join(sorted(set(x)))))
grp.to_csv(OUT_DIR / "group_model_step.csv", encoding="utf-8-sig")
log(grp.to_string())
n_g = len(grp)
one_model = int((grp.n_model == 1).sum())
one_q = int((grp.n_q == 1).sum())
log(f"集団 {n_g}: 機種の区分が1種類 {one_model}、刻みの区分が1種類 {one_q}、両方 {int(((grp.n_model == 1) & (grp.n_q == 1)).sum())}")
mixed = grp[(grp.n_model > 1) | (grp.n_q > 1)]
log(f"混ざる集団 {len(mixed)}、件数 {int(mixed.n.sum())}")
unk_frac = float((f120.model == "不明").mean())
log(f"120件で機種が「不明」の割合 {unk_frac:.3f}")
log("")
log("[4] 参考: 機種ごとの系列の VWC の中央値(値のある系列)")
log(s2.groupby("model").vwc_med.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(3).to_string())
log("")
if unk_frac >= 0.5:
    reading = 3
elif len(mixed) == 0:
    reading = 1
else:
    reading = 2
log(f"事前の読み方: {reading}")
(OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
