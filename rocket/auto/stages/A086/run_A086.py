"""A086(AEXP-086): 2016年の値の小数第3位の丸めが Δθ・N・NP・雨の日の判定に与える影響(ラベルを読まない記述)

fixed 版から開花日 + t(t = −3〜59)の θ を組み立て、段階43の X_D・X_N・X_NP と一致することを確かめてから、
年ごとの Δθ = 0 の日の割合などを数え、2017・2018年の件の θ を小数第3位に丸めたときの雨の日・N・NP の変化を見る。
学習・置換なし。ラベル・収量は読まない(meta.csv の y、field_year_labeled.csv のラベルの列は usecols で読まない)。
設計は plan_queue.md の Q-105。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
ROCKET_DIR = AUTO_DIR.parent
PROC = ROCKET_DIR / "data" / "processed"
OUT_DIR = AUTO_DIR / "outputs" / "A086"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 3          # 雨の直後の日数(段階29の主の設定)
T_PRE = 3      # 窓の前の Δθ の日数(t = −2〜0)
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


def load():
    meta = pd.read_csv(PROC / "stage43" / "meta.csv", encoding="utf-8-sig",
                       usecols=["field_id", "year", "muniyear"])
    fl = pd.read_csv(PROC / "field_year_labeled.csv", encoding="utf-8-sig",
                     usecols=["field_id", "year", "flower_date"])
    fl["flower_date"] = pd.to_datetime(fl["flower_date"])
    meta = meta.merge(fl, on=["field_id", "year"], how="left")
    ts = pd.read_csv(PROC / "soilmoisture_timeseries_fixed.csv", encoding="utf-8-sig")
    ts = ts[ts.field_id != 515].copy()
    ts["date"] = pd.to_datetime(ts["date"])
    return meta, ts


def theta_matrix(meta, ts):
    """θ(t)、t = −3〜59(列 0 が t = −3)。観測が無ければ NaN"""
    ts_ = ts.set_index(["field_id", "year", "date"]).VWC
    TH = np.full((len(meta), 63), np.nan)
    for i, r in meta.iterrows():
        s = ts_.loc[(r.field_id, r.year)]
        for j, t in enumerate(range(-3, 60)):
            d = r.flower_date + pd.Timedelta(days=t)
            if d in s.index:
                TH[i, j] = s.loc[d]
    return TH


def components(TH):
    """TH(t = −3〜59)から D(t = 1〜59)、雨の日、雨の直後、N、NP(段階29の定義、k = 3)"""
    ext = np.diff(TH, axis=1)                    # t = −2〜59 の Δθ(62列)
    d = ext[:, T_PRE:]                            # t = 1〜59
    rain_ext = np.nan_to_num(ext, nan=0.0) > 0    # 窓の前の欠けは雨の日なし
    rain = rain_ext[:, T_PRE:]
    post = np.zeros_like(rain)
    for t in range(d.shape[1]):
        te = t + T_PRE
        post[:, t] = rain_ext[:, max(0, te - K):te].any(axis=1) & ~rain[:, t]
    N = np.minimum(d, 0.0)
    NP = np.where(post, N, 0.0)
    return d, rain, post, N, NP


def main():
    meta, ts = load()
    log(f"件数 {len(meta)}、年 {meta.year.value_counts().sort_index().to_dict()}、開花日の欠け {meta.flower_date.isna().sum()}")
    TH = theta_matrix(meta, ts)
    log(f"窓の中(t = 0〜59)の θ の欠け {int(np.isnan(TH[:, 3:]).sum())}、窓の前(t = −3〜−1)の欠け {int(np.isnan(TH[:, :3]).sum())}")

    d, rain, post, N, NP = components(TH)
    XD = np.load(PROC / "stage43" / "X_D.npy").reshape(len(meta), -1)
    XN = np.load(PROC / "stage43" / "X_N.npy").reshape(len(meta), -1)
    XNP = np.load(PROC / "stage43" / "X_NP.npy").reshape(len(meta), -1)
    diffs = {"D": np.nanmax(np.abs(d - XD)), "N": np.nanmax(np.abs(N - XN)), "NP": np.nanmax(np.abs(NP - XNP))}
    log(f"確認(段階43 の入力との最大差): {', '.join(f'{k} {v:.2e}' for k, v in diffs.items())}")
    if not all(v < 1e-9 for v in diffs.values()):
        log("一致しないので止める")
        (OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
        sys.exit(1)

    yr = meta.year.values
    # 1〜3: 年ごとの記述
    rows = []
    for y in sorted(set(yr)):
        m = yr == y
        th = TH[m][:, 3:]
        th = th[~np.isnan(th)]
        q = np.abs(th * 1000 - np.round(th * 1000)) < 1e-6
        dd = d[m]
        rows.append({
            "year": y, "n": int(m.sum()),
            "theta_mult_0.001": q.mean(),
            "dtheta_eq0": (dd == 0).mean(),
            "abs_dtheta_lt_0.0005": (np.abs(dd) < 0.0005).mean(),
            "abs_dtheta_lt_0.0015": (np.abs(dd) < 0.0015).mean(),
            "rain_days_mean": rain[m].sum(axis=1).mean(),
            "N_nonzero_mean": (N[m] < 0).sum(axis=1).mean(),
            "NP_nonzero_mean": (NP[m] < 0).sum(axis=1).mean(),
            "post_days_mean": post[m].sum(axis=1).mean(),
            "median_abs_dtheta": np.median(np.abs(dd)),
        })
    by_year = pd.DataFrame(rows)
    by_year.to_csv(OUT_DIR / "by_year.csv", index=False, encoding="utf-8-sig")
    log("\n[年ごとの記述(窓の中 t = 1〜59、件ごとの平均)]")
    log(by_year.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 4: 2017・2018 年の件を丸めたシミュレーション
    m = yr != 2016
    THr = TH.copy()
    THr[m] = np.round(TH[m], 3)
    d2, rain2, post2, N2, NP2 = components(THr)
    sim_rows = []
    for lab, mm in [("2017+2018", m), ("2017", yr == 2017), ("2018", yr == 2018)]:
        rc0, rc1 = rain[mm].sum(axis=1), rain2[mm].sum(axis=1)
        npm0, npm1 = NP[mm].mean(axis=1), NP2[mm].mean(axis=1)
        nm0, nm1 = N[mm].mean(axis=1), N2[mm].mean(axis=1)
        npn0, npn1 = (NP[mm] < 0).sum(axis=1), (NP2[mm] < 0).sum(axis=1)
        prs = []
        for a, b in zip(NP[mm], NP2[mm]):
            prs.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)
        sim_rows.append({
            "set": lab, "n": int(mm.sum()),
            "rain_rel_change_mean": np.mean(np.abs(rc1 - rc0) / rc0),
            "rain_change_signed_mean": np.mean(rc1 - rc0),
            "rain_flip_day_frac": (rain[mm] != rain2[mm]).mean(),
            "NPnz_flip_day_frac": ((NP[mm] < 0) != (NP2[mm] < 0)).mean(),
            "Nnz_flip_day_frac": ((N[mm] < 0) != (N2[mm] < 0)).mean(),
            "NPnz_change_signed_mean": np.mean(npn1 - npn0),
            "sp_rain_count": spearmanr(rc0, rc1).statistic,
            "sp_NP_mean": spearmanr(npm0, npm1).statistic,
            "sp_N_mean": spearmanr(nm0, nm1).statistic,
            "sp_NP_nonzero": spearmanr(npn0, npn1).statistic,
            "NP_series_pearson_median": np.nanmedian(prs),
            "NP_series_pearson_min": np.nanmin(prs),
        })
    sim = pd.DataFrame(sim_rows)
    sim.to_csv(OUT_DIR / "rounding_sim.csv", index=False, encoding="utf-8-sig")
    log("\n[丸めのシミュレーション(2017・2018 年の θ を小数第3位に丸める)]")
    log(sim.T.to_string(header=False, float_format=lambda v: f"{v:.4f}"))

    # 件ごとの表(ラベルなし)
    per = meta[["field_id", "year", "muniyear"]].copy()
    per["rain_days"] = rain.sum(axis=1)
    per["rain_days_rounded"] = rain2.sum(axis=1)
    per["NP_nonzero"] = (NP < 0).sum(axis=1)
    per["NP_nonzero_rounded"] = (NP2 < 0).sum(axis=1)
    per["dtheta_eq0_days"] = (d == 0).sum(axis=1)
    per["dtheta_eq0_days_rounded"] = (d2 == 0).sum(axis=1)
    per.to_csv(OUT_DIR / "per_case.csv", index=False, encoding="utf-8-sig")

    # 事前の読み方の当てはめ(主: 2017+2018)
    s0 = sim.iloc[0]
    rel, sp = s0.rain_rel_change_mean, s0.sp_rain_count
    if rel >= 0.20 or sp < 0.8:
        read = 1
    elif rel < 0.05 and sp >= 0.95:
        read = 2
    else:
        read = 3
    log(f"\n主: 雨の日の数の相対変化の平均 {rel:.4f}、Spearman {sp:.4f} → 読み方{read}")
    (OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
