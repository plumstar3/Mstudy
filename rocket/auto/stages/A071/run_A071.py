"""
A071(AEXP-071): NP_S のスコアと、ユーザーの段階46 の特徴量(longstretch1・FirstMin_ac ほか)の重なり(Q-092)。
記述のみ・置換なし・p なし・再学習なし。設定・読み方は計算の前に plan_queue.md の Q-092 に記入。

  特徴量: outputs/stage46/features.csv の raw_*(ユーザーの段階46、読むだけ)
  スコア: NP_S(A063 主・A065 確認)、NP(段階39 主の相手・A065 確認の相手)、DTW_S(A070、参考)
  量: スコアと特徴量の層内 Spearman(両クラスのある集団、集団1票)、市町村単位のクラスターブートストラップ2000回(default_rng(92))
  参考(ラベルなし): 特徴量と n_S・frac_S・RR_1(A068)の層内 Spearman

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A071/run_A071.py
出力: rocket/auto/outputs/A071/
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ['A039', 'A067', 'A068']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A067 as a67  # noqa: E402
import run_A068 as a68  # noqa: E402

D39 = a39.D39
F46 = os.path.join(ROCKET_DIR, 'outputs', 'stage46', 'features.csv')
O68 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A068')
O70 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A070')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A071')
N_BOOT = 2000
FEATS = ['longstretch1', 'FirstMin_ac', 'NP_mag', 'RISE_mag', 'NP_mag_early', 'NP_mag_late', 'n_events', 'G1', 'G2']


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    log('A071  設定は plan_queue.md の Q-092(記述のみ、置換なし・p なし)')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    f46 = pd.read_csv(F46, encoding='utf-8-sig', dtype={'muniCd': str})
    m = meta[['field_id', 'year', 'muniCd', 'muniyear', 'y']].merge(
        f46[['field_id', 'year', 'y'] + [f'raw_{f}' for f in FEATS]], on=['field_id', 'year'], how='left',
        suffixes=('', '_46'))
    if len(m) != 120 or m[[f'raw_{f}' for f in FEATS]].isna().any().any():
        raise SystemExit('段階46 の特徴量と120件がそろわない。止めて報告する')
    if not np.array_equal(m.y.values, m.y_46.values):
        raise SystemExit('段階46 のラベルと一致しない。止めて報告する')
    log(f'  段階46 の特徴量と結合: 120件・ラベル一致(段階46 の行の順番は meta と '
        f'{"同じ" if np.array_equal(f46.field_id.values, meta.field_id.values) else "違う(結合で合わせた)"})')

    per68 = pd.read_csv(os.path.join(O68, 'per_case_response.csv'), encoding='utf-8-sig')
    assert np.array_equal(per68.field_id.values, meta.field_id.values) and np.array_equal(per68.year.values, meta.year.values)

    # スコア(A068 の load_scores で NP_S A063・A065、NP 段階39・A065 を読み、AUC を確認)
    sc = a68.load_scores(log)
    z = np.load(os.path.join(O70, 'scores.npz'))
    a70 = float(np.nanmean(z['fold_auc']))
    log(f'  確認 DTW_S(A070)の保存値 AUC {a70:.4f}')
    if abs(a70 - 0.611) > 5e-4:
        raise SystemExit('DTW_S の保存値が report(0.611)と一致しない。止めて報告する')
    sc['DTW_S_A070'] = np.nanmean(z['S_dtw'], axis=(0, 1))
    order = ['NP_S_A063', 'NP_S_A065', 'NP_st39', 'NP_A065', 'DTW_S_A070']
    log('  スコアどうしの Spearman(全体)\n' + pd.DataFrame({k: sc[k] for k in order}).corr('spearman').round(3).to_string())

    y = meta.y.values
    gname = meta.muniyear.to_numpy(dtype=str)
    groups_all = list(pd.unique(gname))
    groups = [k for k in groups_all if len(set(y[gname == k])) == 2]
    gmuni = np.array([meta.muniCd[gname == k].iloc[0] for k in groups])
    gmuni_all = np.array([meta.muniCd[gname == k].iloc[0] for k in groups_all])
    log(f'  集団 {len(groups_all)}(両クラスあり {len(groups)})・市町村 {len(set(gmuni))}')
    rng = np.random.default_rng(92)
    munis = np.unique(gmuni)
    boot_idx = [rng.integers(0, len(munis), len(munis)) for _ in range(N_BOOT)]

    # 主: スコアと特徴量の層内 Spearman
    rows = []
    for f in FEATS:
        v = m[f'raw_{f}'].values.astype(float)
        for nm in order:
            r = a67.group_spearman(v, sc[nm], gname, groups)
            lo, hi = a67.boot_ci(r, gmuni, boot_idx)
            rows.append({'feature': f, 'score': nm, 'rho_group_mean': np.nanmean(r), 'ci_lo': lo, 'ci_hi': hi,
                         'n_groups': int(np.sum(~np.isnan(r)))})
    dr = pd.DataFrame(rows)
    dr.to_csv(os.path.join(OUT, 'score_feature_rho.csv'), index=False, encoding='utf-8-sig')
    log('\n[主] スコアと段階46 の特徴量の層内 Spearman(集団1票、両クラスのある集団)\n'
        + dr.pivot(index='feature', columns='score', values='rho_group_mean').loc[FEATS, order].round(3).to_string())
    log('\n  区間(市町村ブートストラップ2000回)\n' + dr.round(3).to_string(index=False))

    # 参考(ラベルなし): 特徴量と n_S・frac_S・RR_1、全集団
    rows = []
    rng2 = np.random.default_rng(92)
    munis_all = np.unique(gmuni_all)
    boot_all = [rng2.integers(0, len(munis_all), len(munis_all)) for _ in range(N_BOOT)]
    for f in FEATS:
        v = m[f'raw_{f}'].values.astype(float)
        for q in ['n_S', 'frac_S', 'RR_1']:
            r = a67.group_spearman(v, per68[q].values.astype(float), gname, groups_all)
            lo, hi = a67.boot_ci(r, gmuni_all, boot_all)
            rows.append({'feature': f, 'var': q, 'rho_group_mean': np.nanmean(r), 'ci_lo': lo, 'ci_hi': hi,
                         'n_groups': int(np.sum(~np.isnan(r)))})
    dl = pd.DataFrame(rows)
    dl.to_csv(os.path.join(OUT, 'feature_S_rho.csv'), index=False, encoding='utf-8-sig')
    log('\n[参考・ラベルなし] 特徴量と S イベントの量の層内 Spearman(全集団、集団1票)\n'
        + dl.pivot(index='feature', columns='var', values='rho_group_mean').loc[FEATS].round(3).to_string())

    # 事前の読み方
    def rho(f, nm):
        return float(dr[(dr.feature == f) & (dr.score == nm)].rho_group_mean.iloc[0])

    for nm in ['NP_S_A063', 'NP_S_A065']:
        a, b = abs(rho('longstretch1', nm)), abs(rho('FirstMin_ac', nm))
        mx = max(a, b)
        rd = 1 if mx >= 0.30 else (2 if mx < 0.15 else 3)
        log(f'[事前の読み方] {nm}: |ρ(longstretch1)| {a:.3f}、|ρ(FirstMin_ac)| {b:.3f} → 読み方 {rd}')
    logf.close()


if __name__ == '__main__':
    main()
