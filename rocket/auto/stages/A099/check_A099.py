"""
A099(AEXP-099): 依頼「精度を追う」以降の14設定と、それ以前の NP を上回る狙いの主な試みの中間まとめ(Q-121、計算なし)。

  - report.md の表に転記した数値(下の TABLE)を、各段階の summary.csv / auc_summary.csv / diff_bootstrap.csv と照合する
  - NP との OOF スコアの Spearman を、保存済みのスコア(scores_*.npy)と段階39 の NP の保存スコアから計算し、
    report の記載と照合する(BK は記載が無いのでここで初めて出す)。ラベルは読まない。p は出さない

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A099/check_A099.py
出力: rocket/auto/outputs/A099/(check_log.txt、table.csv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A099')
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(s=''):
    print(s)
    LOG.append(str(s))


# 転記した値(report の表と同じ)。auc, p, alpha(上限の割合、無ければ None), d_fold, d_pool, lo, hi, rho(report の記載、無ければ None)
# (段階, 設定, summary のファイル, diff の比較名)
TABLE = [
    # 依頼以降(leaderboard 1〜14)
    ('A091', 'BK', 'auc_summary.csv', 'BK − NP', dict(auc=0.442, p=0.832, alpha=None, d_fold=-0.210, d_pool=-0.170, lo=-0.314, hi=-0.061, rho=None)),
    ('A092', 'NP_aug', 'summary.csv', 'NP_aug − NP', dict(auc=0.626, p=0.005, alpha=0.998, d_fold=-0.026, d_pool=-0.038, lo=-0.064, hi=-0.002, rho=0.859)),
    ('A093', 'MT_NP', 'summary.csv', 'MT_NP − NP', dict(auc=0.594, p=0.047, alpha=0.48, d_fold=-0.058, d_pool=-0.058, lo=-0.127, hi=0.006, rho=0.614)),
    ('A093', 'MT_D', 'summary.csv', 'MT_D − NP', dict(auc=0.559, p=0.140, alpha=0.70, d_fold=-0.093, d_pool=-0.092, lo=-0.164, hi=-0.026, rho=0.504)),
    ('A093', 'MT_R', 'summary.csv', 'MT_R − NP', dict(auc=0.563, p=0.146, alpha=0.78, d_fold=-0.089, d_pool=-0.085, lo=-0.169, hi=-0.010, rho=0.458)),
    ('A094', 'TS_NP', 'summary.csv', 'TS_NP − NP', dict(auc=0.579, p=0.063, alpha=0.63, d_fold=-0.073, d_pool=-0.083, lo=-0.128, hi=-0.035, rho=0.777)),
    ('A095', 'SIG_NP', 'summary.csv', 'SIG_NP − NP', dict(auc=0.454, p=0.833, alpha=0.67, d_fold=-0.199, d_pool=-0.182, lo=-0.288, hi=-0.091, rho=0.337)),
    ('A095', 'SIG_D', 'summary.csv', 'SIG_D − NP', dict(auc=0.498, p=0.493, alpha=0.83, d_fold=-0.154, d_pool=-0.143, lo=-0.278, hi=-0.011, rho=-0.164)),
    ('A096', 'GAK_NP', 'summary.csv', 'GAK_NP − NP', dict(auc=0.624, p=0.012, alpha=None, d_fold=-0.028, d_pool=-0.027, lo=-0.135, hi=0.083, rho=0.552)),
    ('A096', 'GAK_N', 'summary.csv', 'GAK_N − NP', dict(auc=0.594, p=0.045, alpha=None, d_fold=-0.058, d_pool=-0.049, lo=-0.153, hi=0.048, rho=0.491)),
    ('A097', 'TF_NP', 'summary.csv', 'TF_NP − NP', dict(auc=0.473, p=0.716, alpha=0.97, d_fold=-0.179, d_pool=-0.169, lo=-0.244, hi=-0.097, rho=0.419)),
    ('A097', 'TF_D', 'summary.csv', 'TF_D − NP', dict(auc=0.390, p=0.970, alpha=1.00, d_fold=-0.262, d_pool=-0.251, lo=-0.334, hi=-0.169, rho=0.079)),
    ('A098', 'MSD_NP', 'summary.csv', 'MSD_NP − NP', dict(auc=0.485, p=0.558, alpha=0.83, d_fold=-0.167, d_pool=-0.160, lo=-0.253, hi=-0.073, rho=0.454)),
    ('A098', 'MSD_N', 'summary.csv', 'MSD_N − NP', dict(auc=0.504, p=0.442, alpha=0.81, d_fold=-0.148, d_pool=-0.152, lo=-0.252, hi=-0.058, rho=0.532)),
    # 依頼以前(NP を上回る狙い)
    ('A044', 'NP_reg', 'summary.csv', 'NP_reg − NP', dict(auc=0.612, p=0.011, alpha=0.906, d_fold=-0.040, d_pool=-0.029, lo=-0.073, hi=0.008, rho=None)),
    ('A044', 'NP_rk', 'summary.csv', 'NP_rk − NP', dict(auc=0.658, p=0.002, alpha=0.258, d_fold=0.006, d_pool=0.007, lo=-0.021, hi=0.036, rho=None)),
    ('A053', 'NP_ens', 'summary.csv', 'NP_ens − NP', dict(auc=0.652, p=0.004, alpha=None, d_fold=-0.001, d_pool=-0.000, lo=-0.003, hi=0.002, rho=None)),
    ('A055', 'NP_pcU', 'summary.csv', 'NP_pcU − NP', dict(auc=0.645, p=0.005, alpha=0.496, d_fold=-0.007, d_pool=-0.011, lo=-0.024, hi=0.001, rho=None)),
    ('A066', 'LS2', 'summary.csv', 'LS2 − NP', dict(auc=0.681, p=0.001, alpha=0.011, d_fold=0.029, d_pool=0.023, lo=-0.045, hi=0.089, rho=0.616)),
    ('A066', 'LSsum', 'summary.csv', 'LSsum − NP', dict(auc=0.692, p=0.001, alpha=None, d_fold=0.039, d_pool=0.040, lo=-0.024, hi=0.104, rho=0.604)),
]

PCOL = {'auc_summary.csv': 'p_auc'}


def cmp(name, got, want, tol=0.0005):
    """小数第3位で比べる。0.0015 以内の差は二重の丸めとして数える。"""
    if want is None:
        return 'skip'
    d = abs(got - want)
    if d <= tol + 1e-12:
        return 'ok'
    if d <= 0.0015:
        return 'round'
    return 'NG'


def main():
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    np_ref = a39.load_ref(list(range(10)))['S']          # (10, 20, 120)
    np_mean = np_ref.reshape(-1, np_ref.shape[-1]).mean(axis=0)
    assert np_mean.shape == (120,)

    counts = {'ok': 0, 'round': 0, 'NG': 0, 'skip': 0}
    rows = []
    for stage, cfg, sfile, comp, v in TABLE:
        sm = pd.read_csv(os.path.join(AO, stage, sfile), encoding='utf-8-sig')
        r = sm[sm.config == cfg].iloc[0]
        dd = pd.read_csv(os.path.join(AO, stage, 'diff_bootstrap.csv'), encoding='utf-8-sig')
        q = dd[dd.comparison == comp].iloc[0]
        got = dict(auc=r['auc'], p=r[PCOL.get(sfile, 'p')],
                   alpha=r['alpha_at_max'] if 'alpha_at_max' in r.index and pd.notna(r['alpha_at_max']) else np.nan,
                   d_fold=q['point_fold_mean'], d_pool=q['point_pooled_pairs'], lo=q['boot_q025'], hi=q['boot_q975'])
        # スコアの相関(保存スコアがあれば計算)
        rho_c = np.nan
        f = os.path.join(AO, stage, f'scores_{cfg}.npy')
        if os.path.exists(f):
            S = np.load(f)
            S = S.reshape(-1, S.shape[-1]).mean(axis=0)
            rho_c = spearmanr(S, np_mean).statistic
        elif stage == 'A066':
            sc = pd.read_csv(os.path.join(AO, 'A066', 'score_corr.csv'), encoding='utf-8-sig', index_col=0)
            rho_c = sc.loc['NP', cfg]
        got['rho'] = rho_c
        res = {}
        for k in ['auc', 'p', 'alpha', 'd_fold', 'd_pool', 'lo', 'hi']:
            if v[k] is None or (isinstance(got[k], float) and np.isnan(got[k])):
                res[k] = 'skip' if v[k] is None else 'NG(CSV に無い)'
            else:
                res[k] = cmp(k, float(got[k]), v[k])
        if v['rho'] is None:
            res['rho'] = 'skip(計算のみ)' if not np.isnan(rho_c) else 'skip'
        elif np.isnan(rho_c):
            res['rho'] = 'skip(スコア無し)'
        else:
            res['rho'] = 'ok' if abs(rho_c - v['rho']) <= 0.002 else 'NG'
        for k, s in res.items():
            counts[s.split('(')[0] if s.split('(')[0] in counts else 'NG'] += 1
        rows.append({'stage': stage, 'config': cfg, **{f'got_{k}': got[k] for k in got},
                     **{f'tab_{k}': v[k] for k in v}, **{f'chk_{k}': res[k] for k in res},
                     'half_width': (got['hi'] - got['lo']) / 2})
        log(f'{stage} {cfg:7s} ' + ' '.join(f'{k}={res[k]}' for k in res)
            + f'  | rho計算 {rho_c:.3f}' + f'  半幅 {(got["hi"] - got["lo"]) / 2:.3f}')
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT, 'table.csv'), index=False, encoding='utf-8-sig')
    log(f'\n照合の数: {counts}')

    # 集計(記述)
    lead = tb.iloc[:14]
    above = int((lead.got_lo > 0).sum())
    below = int((lead.got_hi < 0).sum())
    log(f'依頼以降14設定: 区間が0より上 {above}・0を含む {14 - above - below}・0より下 {below}')
    allr = tb
    log(f'全20行: 区間が0より上 {int((allr.got_lo > 0).sum())}・0を含む {int(((allr.got_lo <= 0) & (allr.got_hi >= 0)).sum())}・'
        f'0より下 {int((allr.got_hi < 0).sum())}')
    hi_dim = lead[lead.config.str.match(r'^(SIG|TF|MSD)_')]
    log(f'高次元 + Ridge(SIG・TF・MSD)6設定: AUC {hi_dim.got_auc.min():.3f}〜{hi_dim.got_auc.max():.3f}、'
        f'alpha 上限 {hi_dim.got_alpha.min():.2f}〜{hi_dim.got_alpha.max():.2f}')
    sub = tb[tb.got_alpha.notna()]
    rr = spearmanr(sub.got_alpha, sub.got_auc).statistic
    log(f'alpha の上限の割合と AUC の Spearman(alpha のある {len(sub)} 行、記述): {rr:.3f}')
    with open(os.path.join(OUT, 'check_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
