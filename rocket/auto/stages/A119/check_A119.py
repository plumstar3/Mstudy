"""
A119(AEXP-119): 依頼「精度を追う」以降の41行のまとめ(Q-140、計算なし・新しい学習 / 置換なし)。

  1. report.md の表3 に転記した値(下の TABLE)を、各段階の summary.csv / auc_summary.csv と diff_bootstrap.csv と照合する
  2. 保存済みの帰無分布(null_*.npy)から p を計算し直し、summary の p と一致することで帰無の AUC の列を確かめる
  3. NP との OOF スコアの Spearman(分割 0〜19 の行は段階39 の NP、分割 40〜59 は A113 の同じ分割の NP)。ラベルは読まない
  4. 参考の補正 p(選択込み): 各設定の帰無の AUC を独立に1つずつ引いた最大値 ≥ 観測の最高値 の割合(100,000 回)。
     置換の p としては数えない

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A119/check_A119.py
出力: rocket/auto/outputs/A119/(check_log.txt、table.csv、maxT.csv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A119')
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(s=''):
    print(s)
    LOG.append(str(s))


M = '−'  # diff_bootstrap.csv の比較名の「−」
# (試した数, 段階, 設定, summary のファイル, null のファイル名, 分割, 区分, 転記した値)
# 区分: single = 新しい単独の設定 / confirm = 確かめ直し / ens = 事後の組み合わせ
# 転記した値: auc, p, alpha(上限の割合、無ければ None), d_fold, d_pool, lo, hi, rho(report の記載、無ければ None)
TABLE = [
    (1, 'A091', 'BK', 'auc_summary.csv', 'null_BK.npy', 0, 'single', dict(auc=0.442, p=0.832, alpha=None, d_fold=-0.210, d_pool=-0.170, lo=-0.314, hi=-0.061, rho=0.106)),
    (2, 'A092', 'NP_aug', 'summary.csv', 'null_NP_aug.npy', 0, 'single', dict(auc=0.626, p=0.005, alpha=0.998, d_fold=-0.026, d_pool=-0.038, lo=-0.064, hi=-0.002, rho=0.859)),
    (3, 'A093', 'MT_NP', 'summary.csv', 'null_MT_NP.npy', 0, 'single', dict(auc=0.594, p=0.047, alpha=0.48, d_fold=-0.058, d_pool=-0.058, lo=-0.127, hi=0.006, rho=0.614)),
    (4, 'A093', 'MT_D', 'summary.csv', 'null_MT_D.npy', 0, 'single', dict(auc=0.559, p=0.140, alpha=0.70, d_fold=-0.093, d_pool=-0.092, lo=-0.164, hi=-0.026, rho=0.504)),
    (5, 'A093', 'MT_R', 'summary.csv', 'null_MT_R.npy', 0, 'single', dict(auc=0.563, p=0.146, alpha=0.78, d_fold=-0.089, d_pool=-0.085, lo=-0.169, hi=-0.010, rho=0.458)),
    (6, 'A094', 'TS_NP', 'summary.csv', 'null_TS_NP.npy', 0, 'single', dict(auc=0.579, p=0.063, alpha=0.63, d_fold=-0.073, d_pool=-0.083, lo=-0.128, hi=-0.035, rho=0.777)),
    (7, 'A095', 'SIG_NP', 'summary.csv', 'null_SIG_NP.npy', 0, 'single', dict(auc=0.454, p=0.833, alpha=0.67, d_fold=-0.199, d_pool=-0.182, lo=-0.288, hi=-0.091, rho=0.337)),
    (8, 'A095', 'SIG_D', 'summary.csv', 'null_SIG_D.npy', 0, 'single', dict(auc=0.498, p=0.493, alpha=0.83, d_fold=-0.154, d_pool=-0.143, lo=-0.278, hi=-0.011, rho=-0.164)),
    (9, 'A096', 'GAK_NP', 'summary.csv', 'null_GAK_NP.npy', 0, 'single', dict(auc=0.624, p=0.012, alpha=None, d_fold=-0.028, d_pool=-0.027, lo=-0.135, hi=0.083, rho=0.552)),
    (10, 'A096', 'GAK_N', 'summary.csv', 'null_GAK_N.npy', 0, 'single', dict(auc=0.594, p=0.045, alpha=None, d_fold=-0.058, d_pool=-0.049, lo=-0.153, hi=0.048, rho=0.491)),
    (11, 'A097', 'TF_NP', 'summary.csv', 'null_TF_NP.npy', 0, 'single', dict(auc=0.473, p=0.716, alpha=0.97, d_fold=-0.179, d_pool=-0.169, lo=-0.244, hi=-0.097, rho=0.419)),
    (12, 'A097', 'TF_D', 'summary.csv', 'null_TF_D.npy', 0, 'single', dict(auc=0.390, p=0.970, alpha=1.00, d_fold=-0.262, d_pool=-0.251, lo=-0.334, hi=-0.169, rho=0.079)),
    (13, 'A098', 'MSD_NP', 'summary.csv', 'null_MSD_NP.npy', 0, 'single', dict(auc=0.485, p=0.558, alpha=0.83, d_fold=-0.167, d_pool=-0.160, lo=-0.253, hi=-0.073, rho=0.454)),
    (14, 'A098', 'MSD_N', 'summary.csv', 'null_MSD_N.npy', 0, 'single', dict(auc=0.504, p=0.442, alpha=0.81, d_fold=-0.148, d_pool=-0.152, lo=-0.252, hi=-0.058, rho=0.532)),
    # ここから表3(A099 以降)
    (15, 'A100', 'GAK_NP', 'summary.csv', 'null_GAK_NP_sp20.npy', 20, 'confirm', dict(auc=0.625, p=0.012, alpha=None, d_fold=-0.028, d_pool=-0.025, lo=-0.130, hi=0.077, rho=None)),
    (16, 'A101', 'DIU3', 'auc_summary.csv', 'null_DIU3.npy', 0, 'single', dict(auc=0.626, p=0.009, alpha=0.40, d_fold=-0.026, d_pool=-0.014, lo=-0.092, hi=0.055, rho=None)),
    (17, 'A101', 'AMP1', 'auc_summary.csv', 'null_AMP1.npy', 0, 'single', dict(auc=0.607, p=0.019, alpha=0.82, d_fold=-0.045, d_pool=-0.031, lo=-0.112, hi=0.049, rho=None)),
    (18, 'A102', 'TFS_NP', 'summary.csv', 'null_TFS_NP.npy', 0, 'single', dict(auc=0.476, p=0.678, alpha=None, d_fold=-0.176, d_pool=-0.153, lo=-0.248, hi=-0.076, rho=None)),
    (19, 'A104', 'CNN_NP', 'summary.csv', 'null_CNN_NP.npy', 0, 'single', dict(auc=0.583, p=0.025, alpha=None, d_fold=-0.070, d_pool=-0.059, lo=-0.126, hi=-0.008, rho=None)),
    (20, 'A105', 'FLR_NP', 'summary.csv', 'null_FLR_NP.npy', 0, 'single', dict(auc=0.496, p=0.546, alpha=None, d_fold=-0.156, d_pool=-0.144, lo=-0.265, hi=-0.047, rho=None)),
    (21, 'A105', 'FLR_D', 'summary.csv', 'null_FLR_D.npy', 0, 'single', dict(auc=0.527, p=0.210, alpha=None, d_fold=-0.125, d_pool=-0.123, lo=-0.268, hi=0.018, rho=None)),
    (22, 'A106', 'NPP2', 'auc_summary.csv', 'null_NPP2.npy', 0, 'single', dict(auc=0.641, p=0.002, alpha=0.81, d_fold=-0.011, d_pool=-0.007, lo=-0.043, hi=0.024, rho=0.822)),
    (23, 'A106', 'PR1', 'auc_summary.csv', 'null_PR1.npy', 0, 'single', dict(auc=0.551, p=0.093, alpha=1.00, d_fold=-0.101, d_pool=-0.098, lo=-0.207, hi=-0.002, rho=None)),
    (24, 'A107', 'HMM_NP', 'summary.csv', 'null_HMM_NP.npy', 0, 'single', dict(auc=0.623, p=0.019, alpha=None, d_fold=-0.029, d_pool=-0.014, lo=-0.081, hi=0.041, rho=0.698)),
    (25, 'A107', 'HMM_D', 'summary.csv', 'null_HMM_D.npy', 0, 'single', dict(auc=0.525, p=0.354, alpha=None, d_fold=-0.127, d_pool=-0.117, lo=-0.192, hi=-0.037, rho=None)),
    (26, 'A108', 'MIL_GB', 'summary.csv', 'null_MIL_GB.npy', 0, 'single', dict(auc=0.646, p=0.011, alpha=None, d_fold=-0.006, d_pool=-0.001, lo=-0.065, hi=0.062, rho=0.611)),
    (27, 'A108', 'MIL_LR', 'summary.csv', 'null_MIL_LR.npy', 0, 'single', dict(auc=0.530, p=0.282, alpha=None, d_fold=-0.122, d_pool=-0.115, lo=-0.223, hi=-0.004, rho=None)),
    (28, 'A109', 'MIL_GB', 'summary.csv', 'null_MIL_GB_sp20.npy', 20, 'confirm', dict(auc=0.649, p=0.013, alpha=None, d_fold=-0.004, d_pool=0.006, lo=-0.055, hi=0.059, rho=None)),
    (29, 'A110', 'TDA_NP', 'summary.csv', 'null_TDA_NP.npy', 0, 'single', dict(auc=0.646, p=0.010, alpha=None, d_fold=-0.006, d_pool=0.004, lo=-0.105, hi=0.093, rho=0.496)),
    (30, 'A110', 'TDA_D', 'summary.csv', 'null_TDA_D.npy', 0, 'single', dict(auc=0.494, p=0.547, alpha=None, d_fold=-0.158, d_pool=-0.157, lo=-0.225, hi=-0.087, rho=None)),
    (31, 'A111', 'TDA_NP', 'summary.csv', 'null_TDA_NP_sp20.npy', 20, 'confirm', dict(auc=0.637, p=0.020, alpha=None, d_fold=-0.015, d_pool=0.008, lo=-0.102, hi=0.091, rho=None)),
    (32, 'A113', 'ENS3', 'summary.csv', 'null_ENS3_sp40.npy', 40, 'ens', dict(auc=0.687, p=0.001, alpha=None, d_fold=0.047, d_pool=0.053, lo=0.009, hi=0.095, rho=None)),
    (34, 'A115', 'OP_NP', 'summary.csv', 'null_OP_NP.npy', 0, 'single', dict(auc=0.555, p=0.184, alpha=None, d_fold=-0.098, d_pool=-0.102, lo=-0.240, hi=0.033, rho=0.059)),
    (35, 'A115', 'OP_D', 'summary.csv', 'null_OP_D.npy', 0, 'single', dict(auc=0.494, p=0.519, alpha=None, d_fold=-0.158, d_pool=-0.154, lo=-0.264, hi=-0.053, rho=None)),
    (36, 'A116', 'RQA_NP', 'summary.csv', 'null_RQA_NP.npy', 0, 'single', dict(auc=0.585, p=0.092, alpha=None, d_fold=-0.068, d_pool=-0.056, lo=-0.151, hi=0.033, rho=0.364)),
    (37, 'A116', 'RQA_D', 'summary.csv', 'null_RQA_D.npy', 0, 'single', dict(auc=0.498, p=0.497, alpha=None, d_fold=-0.155, d_pool=-0.144, lo=-0.261, hi=-0.036, rho=None)),
    (38, 'A117', 'PW_NP', 'summary.csv', 'null_PW_NP.npy', 0, 'single', dict(auc=0.589, p=0.057, alpha=None, d_fold=-0.064, d_pool=-0.047, lo=-0.119, hi=0.009, rho=None)),
    (39, 'A117', 'PW_D', 'summary.csv', 'null_PW_D.npy', 0, 'single', dict(auc=0.517, p=0.379, alpha=None, d_fold=-0.135, d_pool=-0.126, lo=-0.226, hi=-0.044, rho=None)),
    (40, 'A118', 'VG_NP', 'summary.csv', 'null_VG_NP.npy', 0, 'single', dict(auc=0.554, p=0.187, alpha=None, d_fold=-0.098, d_pool=-0.080, lo=-0.201, hi=0.014, rho=0.198)),
    (41, 'A118', 'VG_D', 'summary.csv', 'null_VG_D.npy', 0, 'single', dict(auc=0.540, p=0.220, alpha=None, d_fold=-0.112, d_pool=-0.122, lo=-0.212, hi=-0.031, rho=None)),
]
N_MC = 100_000


def cmp(got, want, tol=0.0005):
    """小数第3位で比べる。0.0015 以内の差は二重の丸めとして数える。"""
    d = abs(got - want)
    if d <= tol + 1e-12:
        return 'ok'
    if d <= 0.0015:
        return 'round'
    return 'NG'


def null_auc(stage, fname, auc_obs, p_csv):
    """帰無の AUC の列を取り出し、p を計算し直して summary の p と比べる。"""
    a = np.load(os.path.join(AO, stage, fname))
    cands = [a] if a.ndim == 1 else [a[:, j] for j in range(a.shape[1])]
    best = None
    for j, c in enumerate(cands):
        c = c[~np.isnan(c)]
        p = (1 + np.sum(c >= auc_obs - 1e-12)) / (len(c) + 1)
        if abs(p - p_csv) < 1e-6:
            best = (j, c, p)
            break
    return a.ndim, best


def main():
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    np_ref = a39.load_ref(list(range(10)))['S']          # (10, 20, 120)
    np_mean0 = np_ref.reshape(-1, np_ref.shape[-1]).mean(axis=0)
    S40 = np.load(os.path.join(AO, 'A113', 'scores_NP_sp40.npy'))
    np_mean40 = S40.reshape(-1, S40.shape[-1]).mean(axis=0)
    assert np_mean0.shape == (120,) and np_mean40.shape == (120,)

    counts = {'ok': 0, 'round': 0, 'NG': 0, 'skip': 0}
    rows, nulls = [], {}
    for n_try, stage, cfg, sfile, nfile, split, kind, v in TABLE:
        sm = pd.read_csv(os.path.join(AO, stage, sfile), encoding='utf-8-sig')
        r = sm[sm.config == cfg].iloc[0]
        pcol = 'p_auc' if 'p_auc' in sm.columns else 'p'
        dd = pd.read_csv(os.path.join(AO, stage, 'diff_bootstrap.csv'), encoding='utf-8-sig')
        q = dd[dd.comparison == f'{cfg} {M} NP'].iloc[0]
        alpha = r['alpha_at_max'] if 'alpha_at_max' in r.index and pd.notna(r['alpha_at_max']) else np.nan
        got = dict(auc=r['auc'], p=r[pcol], alpha=alpha, d_fold=q['point_fold_mean'], d_pool=q['point_pooled_pairs'],
                   lo=q['boot_q025'], hi=q['boot_q975'])
        # スコアの相関
        rho_c = np.nan
        ref = np_mean0 if split == 0 else (np_mean40 if split == 40 else None)
        f = os.path.join(AO, stage, f'scores_{cfg}.npy' if split == 0 else f'scores_{cfg}_sp{split}.npy')
        fc = os.path.join(AO, stage, 'score_corr_spearman.csv')
        if ref is not None and os.path.exists(f):
            S = np.load(f)
            S = S.reshape(-1, S.shape[-1]).mean(axis=0)
            rho_c = spearmanr(S, ref).statistic
        elif split == 0 and os.path.exists(fc):
            # A101・A106 は「設定~NP」の列を1行で保存している
            sc = pd.read_csv(fc, encoding='utf-8-sig')
            if f'{cfg}~NP' in sc.columns:
                rho_c = float(sc[f'{cfg}~NP'].iloc[0])
        got['rho'] = rho_c
        res = {}
        for k in ['auc', 'p', 'alpha', 'd_fold', 'd_pool', 'lo', 'hi']:
            if v[k] is None:
                res[k] = 'skip'
            elif isinstance(got[k], float) and np.isnan(got[k]):
                res[k] = 'NG'
            else:
                res[k] = cmp(float(got[k]), v[k], tol=0.005 if k == 'alpha' else 0.0005)
        if v['rho'] is None:
            res['rho'] = 'skip'
        elif np.isnan(rho_c):
            res['rho'] = 'NG'
        else:
            res['rho'] = 'ok' if abs(rho_c - v['rho']) <= 0.002 else 'NG'
        # 帰無の列の確認
        ndim, nb = null_auc(stage, nfile, float(got['auc']), float(got['p']))
        res['null'] = 'ok' if nb is not None else 'NG'
        if nb is not None:
            nulls[(n_try, stage, cfg)] = nb[1]
        for k, s in res.items():
            counts[s] += 1
        rows.append({'n_try': n_try, 'stage': stage, 'config': cfg, 'split': split, 'kind': kind,
                     **{f'got_{k}': got[k] for k in got}, **{f'tab_{k}': v[k] for k in v},
                     **{f'chk_{k}': res[k] for k in res}, 'null_col': None if nb is None else nb[0],
                     'n_null': None if nb is None else len(nb[1]), 'half_width': (got['hi'] - got['lo']) / 2})
        log(f'{n_try:2d} {stage} {cfg:7s} ' + ' '.join(f'{k}={res[k]}' for k in res)
            + f'  | rho計算 {rho_c:.3f}  半幅 {(got["hi"] - got["lo"]) / 2:.3f}  null列 {None if nb is None else nb[0]}')
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT, 'table.csv'), index=False, encoding='utf-8-sig')
    log(f'\n照合の数: {counts}')

    # 数え上げ(記述)
    def tally(sub, name):
        a = int((sub.got_lo > 0).sum())
        b = int((sub.got_hi < 0).sum())
        log(f'{name}({len(sub)}行): 区間が0より上 {a}・0を含む {len(sub) - a - b}・0より下 {b}')
    new_single = tb[(tb.kind == 'single') & (tb.n_try >= 15)]
    all_single = tb[tb.kind == 'single']
    tally(new_single, '表3 の新しい単独の設定')
    tally(all_single, '依頼以降の単独の設定(1〜41)')
    tally(tb[tb.kind == 'confirm'], '確かめ直し')
    sub = all_single[all_single.got_alpha.notna()]
    log(f'alpha の上限の割合と AUC の Spearman(alpha のある単独の {len(sub)} 行、記述): '
        f'{spearmanr(sub.got_alpha, sub.got_auc).statistic:.3f}')
    for name, s in [('p < 0.05 の単独の設定', all_single[all_single.got_p < 0.05])]:
        log(f'{name}: {len(s)} 個 / {len(all_single)}  ' + ', '.join(f'{c}({a:.3f})' for c, a in zip(s.config, s.got_auc)))

    # 参考の補正 p(独立に引いた帰無の最大値)
    rng = np.random.default_rng(140)
    mt_rows = []
    sets = [('新しい単独の設定(15〜41)', new_single),
            ('依頼以降の単独の設定(1〜41)', all_single),
            ('1〜41 の単独 + ENS3', tb[tb.kind.isin(['single', 'ens'])])]
    for name, s in sets:
        keys = [(int(a), b, c) for a, b, c in zip(s.n_try, s.stage, s.config)]
        if any(k not in nulls for k in keys):
            log(f'{name}: 帰無の欠け → skip')
            continue
        obs_best = float(s.got_auc.max())
        best_cfg = s.config.iloc[int(np.argmax(s.got_auc.values))]
        mx = np.full(N_MC, -np.inf)
        for k in keys:
            c = nulls[k]
            mx = np.maximum(mx, c[rng.integers(0, len(c), N_MC)])
        p_corr = (1 + np.sum(mx >= obs_best - 1e-12)) / (N_MC + 1)
        q95 = float(np.quantile(mx, 0.95))
        # 2番目以降も、同じ最大値の分布での割合(step-down はしない、記述)
        log(f'{name}: 設定 {len(keys)} 個、最高 {best_cfg} {obs_best:.4f}、最大値の帰無の95%点 {q95:.4f}、補正 p {p_corr:.4f}')
        top = s.sort_values('got_auc', ascending=False).head(5)
        for c, a in zip(top.config, top.got_auc):
            pc = (1 + np.sum(mx >= a - 1e-12)) / (N_MC + 1)
            log(f'    {c:7s} AUC {a:.4f}  max の分布での割合 {pc:.4f}')
            mt_rows.append({'set': name, 'n_settings': len(keys), 'config': c, 'auc': a, 'maxnull_q95': q95,
                            'p_corr_single_step': pc})
    pd.DataFrame(mt_rows).to_csv(os.path.join(OUT, 'maxT.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(OUT, 'check_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
