"""
A100(AEXP-100): GAK_NP(A096)を新しい分割で確かめ直す(Q-122、計算の前に plan_queue.md に記入)。

  分割      make_splits(y, muniCd, 5, 20, 20)(乱数 20〜39。seed0 = 1 だと 0〜19 と19回分が同じになるため)
  GAK_NP    A096 と同じ(run_A096.py の関数をそのまま使う)。置換1000回、市町村×年の中、default_rng([122, i])
  NP        段階39 と同じ MiniRocket → Ridge(A039 の run_config、カーネルの乱数 0〜9)を同じ分割で計算し直す(置換なし)
  差        GAK_NP − NP(同じ分割、ペア合算)を市町村単位のクラスターブートストラップ2000回
  確認      分割 0〜19 で GAK_NP を計算し直し、A096 の保存値 0.624 と ±0.001 で合うこと(置換なし)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A100/run_A100.py --part trial   (置換20・ブートストラップ100・NP は乱数0だけ)
  venv_rocket/Scripts/python auto/stages/A100/run_A100.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A100/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A096'))
import run_A039 as a39  # noqa: E402
import run_A096 as a96  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A100')
SPLIT_SEED0 = 20
A096_AUC = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A096', 'summary.csv')


def part_eval(log, out_dir, P, n_boot, np_seeds):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values
    X = a96.load_X('NP')
    assert np.array_equal(np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :], X)

    # 確認: 分割 0〜19 で A096 の GAK_NP を再現(置換なし)
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    r0 = a96.run_config('GAK_NP_sp0', X, meta, sp0, np.zeros((0, len(y)), int), log, out_dir, a39, s6, s13)
    a0 = r0['seed'][0]['all_auc']
    ref = float(pd.read_csv(A096_AUC, encoding='utf-8-sig').set_index('config').loc['GAK_NP', 'auc'])
    log(f'  確認 分割 0〜19 の GAK_NP: {a0:.4f}(A096 の保存値 {ref:.4f}、差 {a0 - ref:+.5f})')
    if abs(a0 - ref) > 1e-3:
        raise SystemExit('A096 の GAK_NP を再現できない。止めて記録する')

    # 新しい分割
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'主 120件(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    n_same = sum(np.array_equal(np.sort(a[3]), np.sort(b[3])) for a, b in zip(sp, sp0))
    log(f'  確認 分割 0〜19 と同じテスト fold の数(同じ繰り返し番号どうし): {n_same} / {len(sp)}')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([122, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    log('\n[GAK_NP](主、分割 20〜39)')
    rg = a96.run_config('GAK_NP_sp20', X, meta, sp, PI, log, out_dir, a39, s6, s13)
    log('\n[NP](比べる相手、同じ分割、置換なし)')
    rn = a39.run_config('NP_sp20', np.load(os.path.join(D39, 'NP_X.npy')), meta, sp, np_seeds, PI[:0],
                        np.ones(len(y)), log, out_dir)

    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    nref = len(np_seeds)
    res_b = {'GAK_NP': {'S': np.repeat(rg['S'], nref, axis=0), 'seed': rg['seed']}, 'NP': rn}
    rows = []
    for nm, rr in [('GAK_NP', rg), ('NP', rn)]:
        a = np.mean([x['all_auc'] for x in rr['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'split_seed0': SPLIT_SEED0, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in rr['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm == 'GAK_NP':
            null = rr['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                      'n_sv_mean': rr['seed'][0]['n_sv_mean'], 'sigma_mean': rr['seed'][0]['sigma_mean']})
            np.save(os.path.join(out_dir, 'null_GAK_NP_sp20.npy'), null)
            np.save(os.path.join(out_dir, 'scores_GAK_NP_sp20.npy'), rr['S'])
        else:
            r.update({'seed_min': min(x['all_auc'] for x in rr['seed']), 'seed_max': max(x['all_auc'] for x in rr['seed']),
                      'alpha_at_max': np.mean([x['alpha_at_max'] for x in rr['seed']])})
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd, _ = s39.diffs(res_b, [('GAK_NP', 'NP')], meta, sp, n_boot, '主 120件(分割 20〜39)')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))

    # 記述: OOF スコアの相関(分割 20〜39 どうし、分割をまたいだ同じ手法)
    s_g20 = rg['S'].mean(axis=(0, 1))
    s_n20 = rn['S'].mean(axis=(0, 1))
    s_g0 = np.load(os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A096', 'scores_GAK_NP.npy')).mean(axis=(0, 1))
    s_n0 = a39.load_ref(list(range(10)))['S'].mean(axis=(0, 1))
    Sm = pd.DataFrame({'GAK_NP_sp20': s_g20, 'NP_sp20': s_n20, 'GAK_NP_sp0': s_g0, 'NP_sp0': s_n0})
    cr = Sm.corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + cr.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A100({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-122')
    if args.part == 'trial':
        part_eval(log, out_dir, 20, 100, [0])
    else:
        part_eval(log, out_dir, 1000, 2000, list(range(10)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
