"""A085(AEXP-085): 保存 OOF スコアの件ごとの再現性(ラベルを使わない記述)

保存済みの A063・A065 の partial_*.pkl の out['S'](カーネルの乱数10 × 分割の繰り返し20 × 120件)だけを読む。
学習・置換なし。ラベル・収量は読まない。設計は plan_queue.md の Q-104。
"""
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = AUTO_DIR / "outputs" / "A085"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SETS = {
    "A063": ["NP_L", "NP_S", "NP_L12"],
    "A065": ["NP", "NP_S", "MSK_S", "SHF_S"],
}


def corr(a, b, method):
    if method == "pearson":
        return float(np.corrcoef(a, b)[0, 1])
    return float(spearmanr(a, b).statistic)


def sb2(r):
    """Spearman–Brown で2倍に補正"""
    return 2 * r / (1 + r)


def reliab(S, method):
    K, R, _ = S.shape
    r_rep = np.mean([corr(S[k, i], S[k, j], method)
                     for k in range(K) for i, j in itertools.combinations(range(R), 2)])
    r_ker = np.mean([corr(S[i, r], S[j, r], method)
                     for r in range(R) for i, j in itertools.combinations(range(K), 2)])
    hr = R // 2
    hk = K // 2
    rel_rep = sb2(corr(S[:, :hr].mean((0, 1)), S[:, hr:].mean((0, 1)), method))
    rel_ker = sb2(corr(S[:hk].mean((0, 1)), S[hk:].mean((0, 1)), method))
    raw_both = corr(S[:hk, :hr].mean((0, 1)), S[hk:, hr:].mean((0, 1)), method)
    return dict(r_rep=r_rep, r_ker=r_ker, rel_rep=rel_rep, rel_ker=rel_ker,
                r_both_half=raw_both, rel_both=sb2(raw_both))


rel_rows, pair_rows, check_rows = [], [], []
for stage, names in SETS.items():
    S = {}
    for nm in names:
        d = pickle.load(open(AUTO_DIR / "outputs" / stage / f"partial_{nm}.pkl", "rb"))
        S[nm] = d["out"]["S"]
        assert S[nm].shape == (10, 20, 120), (stage, nm, S[nm].shape)
        assert np.isfinite(S[nm]).all()
    mean = {nm: S[nm].mean((0, 1)) for nm in names}

    # 保存済みの score_corr.csv との照合
    sc = pd.read_csv(AUTO_DIR / "outputs" / stage / "score_corr.csv", index_col=0, encoding="utf-8-sig")
    for a, b in itertools.combinations(names, 2):
        mine = corr(mean[a], mean[b], "pearson")
        saved = float(sc.loc[a, b])
        check_rows.append(dict(stage=stage, a=a, b=b, mine=mine, saved=saved, diff=abs(mine - saved)))
        if abs(mine - saved) > 1e-6:
            print(f"照合が合わない: {stage} {a}-{b} {mine} vs {saved}")
            pd.DataFrame(check_rows).to_csv(OUT_DIR / "check.csv", index=False, encoding="utf-8-sig")
            sys.exit(1)

    rel = {}
    for method in ["pearson", "spearman"]:
        for nm in names:
            r = reliab(S[nm], method)
            rel[(nm, method)] = r
            rel_rows.append(dict(stage=stage, score=nm, method=method, **r))
            print(stage, nm, method, {k: round(v, 3) for k, v in r.items()})
        for a, b in itertools.combinations(names, 2):
            r_obs = corr(mean[a], mean[b], method)
            ceil = np.sqrt(max(rel[(a, method)]["rel_both"], 0) * max(rel[(b, method)]["rel_both"], 0))
            # 参考: 1回の CV(同じ乱数・同じ繰り返し)どうしの組の相関の平均
            r_single = np.mean([corr(S[a][k, r], S[b][k, r], method)
                                for k in range(10) for r in range(20)])
            pair_rows.append(dict(stage=stage, a=a, b=b, method=method, r_obs=r_obs,
                                  ceiling=ceil, r_disatt=r_obs / ceil if ceil > 0 else np.nan,
                                  r_single_mean=r_single))

pd.DataFrame(check_rows).to_csv(OUT_DIR / "check.csv", index=False, encoding="utf-8-sig")
rel_df = pd.DataFrame(rel_rows)
pair_df = pd.DataFrame(pair_rows)
rel_df.to_csv(OUT_DIR / "reliability.csv", index=False, encoding="utf-8-sig")
pair_df.to_csv(OUT_DIR / "pairs.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(rel_df.round(3).to_string())
print(pair_df.round(3).to_string())
print("照合の最大差", max(r["diff"] for r in check_rows))
