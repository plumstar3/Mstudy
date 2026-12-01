"""
段階42: 段階41の境目の p を置換1000回で精密にする(EXP-051、D-022)。

段階41で補正前の p が0.05の境目にあった D_full・D_A_W3(主)と、参考の N_full・N_A_W3・N_B_W2・
NP_full・NP_A_W3 を、設定を変えずに置換の回数だけ1000回にして計算し直す。置換 i は段階41と同じ
default_rng([0, i]) なので、最初の200回は段階41と同じ置換になる(保存済みの null_*.npy と一致を確認)。
参考(置換なし): D_full・D_A_W3 のカーネルの乱数10〜19での全体 AUC、D_A_W3 の alpha が張り付いた fold の決定スコア。

実行:
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage42\\run_stage42.py --part trial   (確認だけ)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage42\\run_stage42.py --part main    (本番)
出力: rocket/outputs/stage42/(試運転は outputs/stage42/trial/)
"""
import argparse
import os
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
import run_stage41 as s41  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s40, s38, s39, s6, s13 = s41.s40, s41.s38, s41.s39, s41.s6, s41.s13
D41, O41 = s41.NEW_DATA, s41.OUT_MAIN
D40, O40, O39 = s40.NEW_DATA, s40.OUT_MAIN, s40.O39
OUT_MAIN = os.path.join(ROCKET_DIR, 'outputs', 'stage42')
# 設定名: (区分, 入力ファイル, 比べる per_seed.csv と config 名, 比べる null ファイル, 段階41の p の出どころ)
TARGETS = {
    'D_full': ('主', os.path.join(D41, 'D_full_X.npy'), (O41, 'D_full'), os.path.join(O41, 'null_D_full.npy')),
    'D_A_W3': ('主', os.path.join(D41, 'D_A_W3_X.npy'), (O41, 'D_A_W3'), os.path.join(O41, 'null_D_A_W3.npy')),
    'N_full': ('参考', os.path.join(D41, 'N_full_X.npy'), (O41, 'N_full'), os.path.join(O41, 'null_N_full.npy')),
    'N_A_W3': ('参考', os.path.join(D41, 'N_A_W3_X.npy'), (O41, 'N_A_W3'), os.path.join(O41, 'null_N_A_W3.npy')),
    'N_B_W2': ('参考', os.path.join(D41, 'N_B_W2_X.npy'), (O41, 'N_B_W2'), os.path.join(O41, 'null_N_B_W2.npy')),
    'NP_full': ('参考', os.path.join(D40, 'NP_full_X.npy'), (O40, 'NP_full'), os.path.join(O39, 'null_NP.npy')),
    'NP_A_W3': ('参考', os.path.join(D40, 'A_W3_X.npy'), (O40, 'A_W3'), os.path.join(O40, 'null_A_W3.npy')),
}
s38.NAMES.update({'NP_full': 'NP(窓の操作なし、段階39・40)', 'NP_A_W3': 'NP、W3(t = 35〜59)の外を0(段階40の A_W3)'})
INK, MUTED = s6.INK, s6.MUTED
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def wilson(p, n, z=1.959963984540054):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def old_summary():
    """段階41(NP は段階40)の auc_summary の p・95%点。"""
    a41 = pd.read_csv(os.path.join(O41, 'auc_summary.csv'), encoding='utf-8-sig').set_index('config')
    a40 = pd.read_csv(os.path.join(O40, 'auc_summary.csv'), encoding='utf-8-sig').set_index('config')
    out = {}
    for nm, (_, _, (od, oc), _) in TARGETS.items():
        r = (a41 if od == O41 else a40).loc[oc]
        out[nm] = {'auc_old': r.auc, 'q95_old': r.auc_null_q95, 'p_old': r.p_auc, 'n_perm_old': int(r.n_perm)}
    return out


def part_eval(log, out_dir, seeds, P, seeds_extra):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、参考の乱数 {seeds_extra}) ====')
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40)
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '120件')
    old = old_summary()
    t0 = time.time()
    res, rows = {}, []
    for nm, (fam, path, (od, oc), nfile) in TARGETS.items():
        X = np.load(path)
        res[nm] = s38.run_mr(nm, X, meta, sp, seeds, P, log, out_dir)
        # 全体 AUC が段階41(NP は段階40)と一致するか
        ps = pd.read_csv(os.path.join(od, 'per_seed.csv'), encoding='utf-8-sig')
        o = ps[ps.config == oc].set_index('seed').all_auc
        m = pd.DataFrame(res[nm]['seed']).set_index('seed').all_auc
        ok_auc = np.allclose(m.values, o.reindex(m.index).values, rtol=0, atol=1e-12)
        log(f'  確認 {nm} の乱数ごとの全体 AUC が {os.path.basename(od)} の {oc} と一致: {ok_auc}')
        if not ok_auc:
            raise SystemExit(f'{nm} の全体 AUC が一致しない。止めて報告する')
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))
        if len(seeds) == 10:   # 帰無分布は乱数10通りの平均なので、本番だけで比べられる
            ref = np.load(nfile)
            k = min(len(ref), P)
            ok_null = np.allclose(null[:k], ref[:k], rtol=0, atol=1e-12, equal_nan=True)
            log(f'  確認 {nm} の最初の {k} 回の帰無分布(AUC・bacc)が保存済みの {os.path.relpath(nfile, ROCKET_DIR)} と一致: {ok_null}')
            if not ok_null:
                raise SystemExit(f'{nm} の帰無分布が一致しない。止めて報告する')
        r = {x['metric']: x for x in res[nm]['summary']}['all_auc']
        nl = null[:, 1]
        k_ge = int(np.sum(nl >= r['mean']))
        p = (k_ge + 1) / (P + 1)
        assert np.isclose(p, r['p'])
        lo, hi = wilson(p, P)
        rows.append({'role': fam, 'config': nm, 'name': s38.NAMES.get(nm, ''), 'n': len(meta), 'n_seeds': len(seeds), 'n_perm': P,
                     'auc': r['mean'], 'seed_min': r['seed_min'], 'seed_max': r['seed_max'], 'null_mean': np.nanmean(nl),
                     'auc_null_q95': np.nanquantile(nl, .95), 'n_null_ge_obs': k_ge, 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi,
                     'wilson_spans_005': lo < 0.05 < hi, 'p_lt_005': p < 0.05, 'alpha_at_max': r['alpha_at_max'],
                     **old[nm]})
        log(f'  {nm}: AUC {r["mean"]:.4f}、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f}(誤差 {rows[-1]["mc_se"]:.4f}、'
            f'Wilson [{lo:.4f}, {hi:.4f}])、段階41/40 の p {old[nm]["p_old"]:.4f}(置換 {old[nm]["n_perm_old"]} 回)  '
            f'[{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'perm1000_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[置換のまとめ]\n' + sm.drop(columns=['name']).round(4).to_string(index=False))
    # ---- 参考: カーネルの乱数10〜19
    log(f'\n[参考: カーネルの乱数 {seeds_extra}(置換なし)]')
    rob = []
    for nm in ['D_full', 'D_A_W3']:
        X = np.load(TARGETS[nm][1])
        out = s40.eval_noperm(X, meta, sp, seeds_extra)
        for x in out['seed']:
            rob.append({'config': nm, 'seed_set': '10〜19', **x})
        for x in res[nm]['seed']:
            rob.append({'config': nm, 'seed_set': '0〜9', 'seed': x['seed'], 'all_auc': x['all_auc'], 'all_bacc': x['all_bacc'],
                        'alpha_at_max': x['alpha_at_max']})
    rob = pd.DataFrame(rob)
    rob.to_csv(os.path.join(out_dir, 'seed_robustness.csv'), index=False, encoding='utf-8-sig')
    g = rob.groupby(['config', 'seed_set']).all_auc.agg(['mean', 'std', 'min', 'max', 'count'])
    log(g.round(4).to_string())
    # ---- 参考: D_A_W3 の alpha が張り付いた fold
    log('\n[参考: D_A_W3、alpha が上限に張り付いた fold と張り付かなかった fold(乱数0〜9、各100 fold)]')
    f = pd.concat(res['D_A_W3']['folds'])
    f['at_max'] = np.isclose(f.alpha_over_n, s6.BASE_ALPHAS[-1])
    sc = pd.concat(res['D_A_W3']['scores'])
    sd = sc.groupby(['seed', 'repeat', 'fold']).score.agg(score_sd='std', score_range=lambda v: v.max() - v.min()).reset_index()
    f = f.merge(sd, on=['seed', 'repeat', 'fold'])
    f[['seed', 'repeat', 'fold', 'n_test', 'n_train', 'alpha_over_n', 'at_max', 'auc', 'bacc', 'score_sd', 'score_range']].to_csv(
        os.path.join(out_dir, 'dAW3_alpha_folds.csv'), index=False, encoding='utf-8-sig')
    gs = f.groupby('at_max').agg(n_folds=('auc', 'size'), auc_mean=('auc', 'mean'), auc_median=('auc', 'median'),
                                 score_sd_median=('score_sd', 'median'), score_sd_min=('score_sd', 'min'),
                                 score_sd_max=('score_sd', 'max'), bacc_mean=('bacc', 'mean'))
    log(gs.round(6).to_string())
    a, b = f.loc[f.at_max, 'auc'].dropna(), f.loc[~f.at_max, 'auc'].dropna()
    if len(a) and len(b):
        log(f'  fold の AUC の中央値: 張り付き {a.median():.3f}({len(a)} fold)、張り付かない {b.median():.3f}({len(b)} fold)、'
            f'Mann–Whitney p = {stats.mannwhitneyu(a, b).pvalue:.3f}(記述)')
    log(f'  張り付いた fold で決定スコアがすべて同じ値(SD < 1e-12)の fold: {int((f.at_max & (f.score_sd < 1e-12)).sum())}')
    plot_null(sm, out_dir)


def plot_null(sm, out_dir):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, nm in zip(axs, ['D_full', 'D_A_W3']):
        r = sm.set_index('config').loc[nm]
        nl = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        ax.hist(nl[np.isfinite(nl)], bins=40, color='#d8d6cf', edgecolor='white')
        ax.axvline(r.auc_null_q95, color=s6.C_RED, ls='--', lw=1.8, label=f'95%点 {r.auc_null_q95:.3f}')
        ax.axvline(r.auc, color='#2a78d6', lw=2.2, label=f'実データ {r.auc:.3f}')
        ax.set_title(f'{nm}: p = {r.p:.3f}(Wilson [{r.wilson_lo:.3f}, {r.wilson_hi:.3f}])、段階41は {r.p_old:.3f}',
                     loc='left', fontsize=10.5, color=INK)
        ax.set_xlabel('全体 AUC')
        ax.legend(frameon=False, fontsize=9)
        s6.style(ax)
    axs[0].set_ylabel('置換の回数')
    fig.suptitle('段階42: 置換1000回の帰無分布(市町村×年の中、乱数10通りの平均)', fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out_dir, 'fig_null_1000.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', nargs='+', default=['trial'], choices=['trial', 'main'])
    args = ap.parse_args()
    trial = 'trial' in args.part
    out_dir = os.path.join(OUT_MAIN, 'trial') if trial else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'段階42({" ".join(args.part)})  並列数 {s13.N_JOBS}  設定は D-022(1000回の p を最終の値とする)')
    docs = open(os.path.join(ROCKET_DIR, 'docs', 'experiments.md'), encoding='utf-8').read()
    log(f'確認 EXP-051 が docs/experiments.md に無い: {"## EXP-051" not in docs}')
    if trial:
        part_eval(log, out_dir, [0, 1], 20, [10, 11])
    if 'main' in args.part:
        part_eval(log, out_dir, list(range(10)), 1000, list(range(10, 20)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
