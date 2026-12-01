"""
A004(AEXP-004): 学習の件数の不足と年の違いを分ける(Q-007)。

AEXP-002 と同じ 2016年の79件(段階41 の入力を year = 2016 に絞ったもの)で、
市町村単位の2分割にして学習を約40件に減らし、AEXP-003 の2016年テスト(別の年の41件で学習、0.624)と比べる。
  - カーネルの乱数 0〜9
  - 分割 make_splits(y16, muniCd16, 2, 20, 0)。テスト側が片方のクラスだけの fold があれば止める
  - 置換は市町村×年の中で1000回、乱数 default_rng([7, i])(これまでの段階と独立)
主は D_A_W3、参考は D_full。分類器は段階41 と同じ。
読み込み・評価の部品は A002(run_A002.py)の関数を使う。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A004\\run_A004.py --part check   (件数と fold の確認だけ。AUC は出さない)
  venv_rocket\\Scripts\\python auto\\stages\\A004\\run_A004.py --part trial   (確認と所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A004\\run_A004.py --part main    (本番)
出力: rocket/auto/outputs/A004/(試運転は trial/、確認は check/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A002'))
import run_A002 as a2  # noqa: E402
from src.evaluation import permute_within  # noqa: E402

s42, s38, s6, s13 = a2.s42, a2.s38, a2.s6, a2.s13
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A004')
PERM_BASE = 7
a2.K_CANDIDATES = [2]
a2.PERM_BASE = PERM_BASE      # a2.perm_sets_new が使う置換の乱数
TARGETS = {k: v for k, v in a2.TARGETS.items() if k in ('D_A_W3', 'D_full')}
# 比べる値: AEXP-003 の2016年テスト(LOYO、学習41件)と AEXP-002(2016年の中の5分割)
A003_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A003', 'summary.csv')
A002_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A002', 'summary.csv')


def run(log, out_dir, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    mask, m16 = a2.load_subset(log)
    k, sp = a2.choose_k(m16, log)
    if k is None:
        raise SystemExit('k = 2 でも片方のクラスだけの fold が出る。止めて記録する')
    ntr = [len(tr) for _, _, tr, _ in sp]
    log(f'  使う k = {k}、学習件数 {min(ntr)}〜{max(ntr)}(平均 {np.mean(ntr):.1f})')
    s38.check_splits(m16, sp, log, f'2016年、k = {k}、分割の乱数 0〜{s6.N_REPEATS - 1}')
    if seeds is None:
        return
    # 置換が default_rng([7, i]) になっていることの確認
    y, g = m16.y.values, m16.muniyear.to_numpy(dtype=str)
    Ym, *_ = a2.perm_sets_new('muniyear_median', m16, 2)
    assert np.array_equal(Ym[1], permute_within(y, g, np.random.default_rng([PERM_BASE, 1])))
    s13.perm_sets = a2.perm_sets_new
    a3 = pd.read_csv(A003_SUM, encoding='utf-8-sig').set_index(['config', 'metric'])
    a2s = pd.read_csv(A002_SUM, encoding='utf-8-sig').set_index('config')
    rows, t0 = [], time.time()
    for nm, (role, path) in TARGETS.items():
        X = np.load(path)[mask]
        out = s38.run_mr(nm, X, m16, sp, seeds, P, log, out_dir)
        sm = {x['metric']: x for x in out['summary']}
        r = sm['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        p = (int(np.sum(null >= r['mean'])) + 1) / (P + 1)
        assert np.isclose(p, r['p'])
        lo, hi = s42.wilson(p, P)
        rows.append({'role': role, 'config': nm, 'n': len(m16), 'k': k, 'n_train_mean': np.mean(ntr),
                     'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'perm_base': PERM_BASE, 'n_perm': P,
                     'auc': r['mean'], 'seed_min': r['seed_min'], 'seed_max': r['seed_max'],
                     'bacc': sm['all_bacc']['mean'], 'null_mean': np.nanmean(null),
                     'auc_null_q95': np.nanquantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                     'p_lt_005': p < 0.05, 'alpha_at_max': r['alpha_at_max'],
                     'W': sm['W']['mean'], 'W_p': sm['W'].get('p', np.nan), 'B': sm['B']['mean'],
                     'B_p': sm['B'].get('p', np.nan), 'n_pairs_W': sm['W']['n_pairs_per_repeat'],
                     'n_pairs_B': sm['B']['n_pairs_per_repeat'],
                     'loyo2016_auc_A003': a3.loc[(nm, 'ALL_2016'), 'mean'],
                     'loyo2016_W_A003': a3.loc[(nm, 'W_2016'), 'mean'],
                     'loyo2016_B_A003': a3.loc[(nm, 'B_2016'), 'mean'],
                     'k5_2016_auc_A002': a2s.loc[nm, 'auc']})
        log(f'  {nm}: AUC {r["mean"]:.4f}(LOYO 2016 {rows[-1]["loyo2016_auc_A003"]:.4f}、5分割 '
            f'{rows[-1]["k5_2016_auc_A002"]:.4f})、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} '
            f'[Wilson {lo:.4f}, {hi:.4f}]、alpha 上限 {r["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='check', choices=['check', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part != 'main' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A004({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'check':
        run(log, out_dir, None, 0)
    elif args.part == 'trial':
        run(log, out_dir, [0, 1], 20)
    else:
        run(log, out_dir, list(range(10)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
