"""
A043(AEXP-043): NP_lm(A042)の乱数・分割を変えた再確認(Q-062、既存の信号の再確認、判定は計算の前に plan_queue.md に固定)。

A042 と同じ75件(label_muniyear が付く件)・同じ入力(段階39 の NP)・同じ分類器で、次の3つだけを変える
(AEXP-031・037 と同じ形):
  - カーネルの乱数 0〜9 → 10〜19
  - 分割 make_splits(y75, muniCd75, 5, 20, 0) → make_splits(y75, muniCd75, 5, 20, 20)
  - 置換 default_rng([42, i]) → default_rng([62, i])(市町村×年の中の並べ替え、1000回)
判定: p < 0.05 → 「A042 の判定は乱数・分割を変えても保たれた(同じ件の中の再確認)」、p ≥ 0.05 → 「乱数・分割による揺れ」。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A043/run_A043.py --part trial   (乱数10・置換20)
  venv_rocket/Scripts/python auto/stages/A043/run_A043.py --part main    (乱数10〜19・置換1000)
出力: rocket/auto/outputs/A043/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A042'))
import run_A042 as a42  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

a39, s6, s13, s27, s38 = a42.a39, a42.s6, a42.s13, a42.s27, a42.s38
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A043')
SPLIT_SEED0 = 20
PERM_BASE = 62
A042_SUMMARY = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A042', 'summary.csv')


def part_eval(log, out_dir, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    meta, Xs = a42.load_data(log)
    X = Xs['NP_lm']
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, 'label_muniyear 75件(分割の乱数 20〜39)')
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    same_te = np.mean([np.array_equal(np.sort(a[3]), np.sort(b[3])) for a, b in zip(sp, sp0)])
    log(f'  確認3 A042 の分割とテスト fold が同じ割合: {same_te:.3f}(1 未満なら分割は変わっている)')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([PERM_BASE, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認2 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    cn = 'NP_lm'
    log(f'\n[{cn}](主・再確認、形 {X.shape}、カーネルの乱数 {seeds[0]}〜{seeds[-1]})')
    res = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
    per = pd.DataFrame(res['seed'])
    a = per.all_auc.mean()
    null = res['null']
    p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
    p_low = (int(np.sum(null[:, 1] <= a)) + 1) / (P + 1)
    b = per.all_bacc.mean()
    p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    row = {'config': cn, 'role': '主(再確認)', 'n': len(y), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
           'split_seed0': SPLIT_SEED0, 'perm_base': PERM_BASE, 'n_perm': P,
           'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
           'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
           'p_lower': p_low, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
           'bacc': b, 'bacc_null_q95': np.nanquantile(null[:, 0], .95), 'p_bacc': p_b,
           'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()}
    log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 '
        f'{row["null_mean"]:.4f}・95%点 {row["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、'
        f'bacc {b:.4f}(p {p_b:.4f})、alpha 上限 {row["alpha_at_max"]:.2f}')
    # 地域内 W / 地域間 B のペアの合算 AUC(記述)
    my = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    same = my[:, None] == my[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(res['S'], meta, sp)
    _, pW = s27.boot_diff({cn: C * same}, Nn * same, meta, 1)
    _, pB = s27.boot_diff({cn: C * between}, Nn * between, meta, 1)
    row['W_pooled'], row['B_pooled'] = pW[cn], pB[cn]
    log(f'  地域内 W {pW[cn]:.4f}・地域間 B {pB[cn]:.4f}(ペアの合算、記述)')
    if os.path.exists(A042_SUMMARY):
        ref = pd.read_csv(A042_SUMMARY, encoding='utf-8-sig').set_index('config').loc[cn]
        row['auc_A042'] = ref.auc
        row['p_A042'] = ref.p
        log(f'  A042(乱数0〜9・分割0〜19・置換 [42, i]): AUC {ref.auc:.4f}、p {ref.p:.4f} → 差 {a - ref.auc:+.4f}(記述)')
    pd.DataFrame(res['seed']).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame([row])
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).T.to_string())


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
    log(f'A043({args.part})  並列数 {s13.N_JOBS}  設定と判定は plan_queue.md の Q-062')
    if args.part == 'trial':
        part_eval(log, out_dir, [10], 20)
    else:
        part_eval(log, out_dir, list(range(10, 20)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
