"""A089(AEXP-089): 雨の日の定義(Δθ > 0)が小さな上昇にどれだけ敏感か(ラベルを読まない記述)

雨の日を Δθ > ε(主 ε = 0.0005、参考 0.00085・0.001・0.002)に変えて、雨の日・雨の直後・NP の0の判定が
ε = 0(段階29の定義)からどれだけ動くかを数える。学習・置換なし。ラベル・収量は読まない。
θ の組み立ては A086 の load・theta_matrix を使う。設計は plan_queue.md の Q-108。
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
OUT_DIR = AUTO_DIR / "outputs" / "A089"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(AUTO_DIR / "stages" / "A086"))
from run_A086 import load, theta_matrix  # noqa: E402

K = 3
T_PRE = 3
EPS_MAIN = 0.0005
EPS_ALL = [0.0005, 0.00085, 0.001, 0.002]
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


def components(TH, eps):
    """A086 の components と同じ。雨の日だけ Δθ > eps"""
    ext = np.diff(TH, axis=1)
    d = ext[:, T_PRE:]
    rain_ext = np.nan_to_num(ext, nan=0.0) > eps
    rain = rain_ext[:, T_PRE:]
    post = np.zeros_like(rain)
    for t in range(d.shape[1]):
        te = t + T_PRE
        post[:, t] = rain_ext[:, max(0, te - K):te].any(axis=1) & ~rain[:, t]
    N = np.minimum(d, 0.0)
    NP = np.where(post, N, 0.0)
    return d, rain, post, N, NP


def compare(base, alt, mm, eps):
    d0, r0, p0, N0, NP0 = (a[mm] for a in base)
    d1, r1, p1, N1, NP1 = (a[mm] for a in alt)
    rc0, rc1 = r0.sum(axis=1), r1.sum(axis=1)
    npn0, npn1 = (NP0 < 0).sum(axis=1), (NP1 < 0).sum(axis=1)
    prs = [np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan for a, b in zip(NP0, NP1)]
    small = (d0 > 0) & (d0 <= eps)
    return {
        "n": int(mm.sum()),
        "rain_days_base_mean": rc0.mean(),
        "rain_days_eps_mean": rc1.mean(),
        "rain_rel_change_mean": np.mean(np.abs(rc1 - rc0) / rc0),
        "rain_flip_day_frac": (r0 != r1).mean(),
        "post_flip_day_frac": (p0 != p1).mean(),
        "NPnz_flip_day_frac": ((NP0 < 0) != (NP1 < 0)).mean(),
        "NPnz_base_mean": npn0.mean(),
        "NPnz_eps_mean": npn1.mean(),
        "small_rise_frac_of_rain": small.sum() / max(r0.sum(), 1),
        "sp_rain_count": spearmanr(rc0, rc1).statistic,
        "sp_NP_mean": spearmanr(NP0.mean(axis=1), NP1.mean(axis=1)).statistic,
        "sp_NP_nonzero": spearmanr(npn0, npn1).statistic,
        "NP_series_pearson_median": np.nanmedian(prs),
        "NP_series_pearson_min": np.nanmin(prs),
        "N_unchanged": bool(np.array_equal(N0, N1)),
    }


def main():
    meta, ts = load()
    log(f"件数 {len(meta)}、年 {meta.year.value_counts().sort_index().to_dict()}、開花日の欠け {meta.flower_date.isna().sum()}")
    TH = theta_matrix(meta, ts)
    base = components(TH, 0.0)
    XD = np.load(PROC / "stage43" / "X_D.npy").reshape(len(meta), -1)
    XN = np.load(PROC / "stage43" / "X_N.npy").reshape(len(meta), -1)
    XNP = np.load(PROC / "stage43" / "X_NP.npy").reshape(len(meta), -1)
    diffs = {"D": np.nanmax(np.abs(base[0] - XD)), "N": np.nanmax(np.abs(base[3] - XN)),
             "NP": np.nanmax(np.abs(base[4] - XNP))}
    log(f"確認(段階43 の入力との最大差): {', '.join(f'{k} {v:.2e}' for k, v in diffs.items())}")
    if not all(v < 1e-9 for v in diffs.values()):
        log("一致しないので止める")
        (OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
        sys.exit(1)

    yr = meta.year.values
    sets = [("all", np.ones(len(meta), bool))] + [(str(y), yr == y) for y in sorted(set(yr))]

    # 正の Δθ の大きさの分布(ε = 0 の雨の日、窓の中)
    d0 = base[0]
    log("\n[雨の日(Δθ > 0、t = 1〜59)の Δθ の分位点]")
    for lab, mm in sets:
        pos = d0[mm][d0[mm] > 0]
        qs = np.quantile(pos, [0.05, 0.10, 0.25, 0.50])
        log(f"  {lab}: 日数 {pos.size}、5% {qs[0]:.5f}、10% {qs[1]:.5f}、25% {qs[2]:.5f}、50% {qs[3]:.5f}")

    rows = []
    for eps in EPS_ALL:
        alt = components(TH, eps)
        for lab, mm in sets:
            r = compare(base, alt, mm, eps)
            rows.append({"eps": eps, "set": lab, **r})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "eps_sensitivity.csv", index=False, encoding="utf-8-sig")
    log("\n[ε ごとの変化(ε = 0 と比べる)]")
    for eps in EPS_ALL:
        log(f"\n-- ε = {eps}")
        log(res[res.eps == eps].drop(columns="eps").set_index("set").T.to_string(float_format=lambda v: f"{v:.4f}"))

    m = res[(res.eps == EPS_MAIN) & (res.set == "all")].iloc[0]
    rel, sp = m.rain_rel_change_mean, m.sp_rain_count
    if rel >= 0.20 or sp < 0.8:
        read = 1
    elif rel < 0.05 and sp >= 0.95:
        read = 2
    else:
        read = 3
    log(f"\n主(全120件、ε = {EPS_MAIN}): 雨の日の数の相対変化の平均 {rel:.4f}、Spearman {sp:.4f} → 読み方{read}")
    (OUT_DIR / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
