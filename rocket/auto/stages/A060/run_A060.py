"""
A060(AEXP-060): 灌水ありの18件を除いた NP の低下と、無作為に18件除いた場合の比較(Q-080、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件から
  NP_ni   灌水ありの18件(多収10・低収8)を除いた102件(A048 と同じ選び方)
  R000〜R199  多収61件から10件・低収59件から8件を一様に無作為に除いた102件(default_rng([80, b]))
の NP を A039 の run_config(MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV、置換なし)で評価する。
分割は部分集合ごとに make_splits(y102, muniCd102, 5, 20, 0)、カーネルの乱数0〜2。
記述の p: p_rand = (#{b: AUC_b ≤ AUC_NP_ni} + 1) / (B + 1)(片側・下側。置換検定ではない)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A060/run_A060.py --part trial   (乱数0・無作為3通り)
  venv_rocket/Scripts/python auto/stages/A060/run_A060.py --part main    (乱数0〜2・無作為200通り)
出力: rocket/auto/outputs/A060/(試運転は trial/)。部分集合ごとの途中結果は sub/ に保存し、再実行で読み込む
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A048'))
import run_A039 as a39  # noqa: E402
import run_A048 as a48  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s6, s13 = a39.s6, a39.s13
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A060')
A057_PER_SEED = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A057', 'per_seed.csv')
N_DROP_H, N_DROP_L = 10, 8


def eval_subset(nm, X, meta_all, keep, seeds, sub_dir, log):
    meta = meta_all[keep].reset_index(drop=True)
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    PI = np.zeros((0, len(y)), dtype=int)
    quiet = (lambda m: None) if nm.startswith('R') else log
    out = a39.run_config(nm, X[keep], meta, sp, seeds, PI, np.ones(len(y)), quiet, sub_dir)
    per = pd.DataFrame(out['seed'])
    return per


def random_keep(y, b):
    rng = np.random.default_rng([80, b])
    hi, lo = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    drop = np.r_[rng.choice(hi, N_DROP_H, replace=False), rng.choice(lo, N_DROP_L, replace=False)]
    keep = np.ones(len(y), bool)
    keep[drop] = False
    return keep


def run(log, out_dir, seeds, B):
    s6.N_JOBS = s13.N_JOBS
    sub_dir = os.path.join(out_dir, 'sub')
    os.makedirs(sub_dir, exist_ok=True)
    meta_all, irr = a48.load_all(log)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape[0] == 120
    y = meta_all.y.values
    my = meta_all.muniyear.to_numpy(dtype=str)
    n_grp = pd.Series(my).value_counts()
    if not (int(y[irr].sum()) == N_DROP_H and int((1 - y[irr]).sum()) == N_DROP_L):
        raise SystemExit('灌水ありの件が多収10・低収8でない。止めて報告する')

    def struct(keep):
        dropped = pd.Series(my[~keep]).value_counts()
        full = int(sum(dropped[g] == n_grp[g] for g in dropped.index))
        return {'n_groups_touched': len(dropped), 'n_groups_removed_full': full,
                'n_groups_left': int(pd.Series(my[keep]).nunique()),
                'n_muni_left': int(meta_all.muniCd[keep].nunique())}

    # 実際の除外(灌水あり)
    t0 = time.time()
    per = eval_subset('NP_ni', X, meta_all, ~irr, seeds, sub_dir, log)
    a_ni = per.all_auc.mean()
    st_ni = struct(~irr)
    log(f'\n[NP_ni] AUC {a_ni:.4f}(乱数 {", ".join(f"{v:.4f}" for v in per.all_auc)})、構成 {st_ni}  [{time.time() - t0:.0f}s]')
    ref = pd.read_csv(A057_PER_SEED, encoding='utf-8-sig')
    ref = ref[(ref.config == 'NP_ni') & ref.seed.isin(seeds)].sort_values('seed')
    dev = np.abs(ref.all_auc.values - per.sort_values('seed').all_auc.values).max()
    log(f'  確認1 A057 の NP_ni(乱数 {seeds})との最大の差 {dev:.2e}')
    if dev > 1e-6:
        raise SystemExit('NP_ni が A057 と一致しない。止めて報告する')
    a120 = np.mean([r['all_auc'] for r in a39.load_ref(list(range(10)))['seed'] if r['seed'] in seeds])
    log(f'  120件の NP(段階39 の保存値、同じ乱数): {a120:.4f}、NP_ni の低下 {a_ni - a120:+.4f}')

    rows = []
    t1 = time.time()
    for b in range(B):
        keep = random_keep(y, b)
        assert keep.sum() == 102 and int(y[keep].sum()) == 51
        pb = eval_subset(f'R{b:03d}', X, meta_all, keep, seeds, sub_dir, log)
        n_irr_dropped = int((irr & ~keep).sum())
        rows.append({'b': b, 'auc': pb.all_auc.mean(), **{f'auc_seed{s}': v for s, v in zip(pb.seed, pb.all_auc)},
                     'alpha_at_max': pb.alpha_at_max.mean(), 'n_irr_dropped': n_irr_dropped, **struct(keep)})
        if b % 10 == 9 or b == B - 1:
            el = time.time() - t1
            log(f'  無作為 {b + 1}/{B} 通り  AUC の平均 {np.mean([r["auc"] for r in rows]):.4f}  [{el:.0f}s、残り約 {el / (b + 1) * (B - b - 1):.0f}s]')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'random_subsets.csv'), index=False, encoding='utf-8-sig')
    a = df.auc.values
    p_rand = (int(np.sum(a <= a_ni)) + 1) / (B + 1)
    lo, hi = a39.wilson(p_rand, B)
    sm = {'n_random': B, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'auc_NP120': a120, 'auc_NP_ni': a_ni,
          'drop_NP_ni': a_ni - a120, 'rand_mean': a.mean(), 'rand_sd': a.std(ddof=1), 'rand_q05': np.quantile(a, .05),
          'rand_q50': np.median(a), 'rand_min': a.min(), 'rand_max': a.max(), 'rand_mean_drop': a.mean() - a120,
          'p_rand': p_rand, 'wilson_lo': lo, 'wilson_hi': hi,
          'percentile_NP_ni': float(np.mean(a <= a_ni) * 100), **{f'NP_ni_{k}': v for k, v in st_ni.items()}}
    pd.DataFrame([sm]).to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + pd.Series(sm).to_string())

    # 記述: 構成と AUC
    log('\n[記述] 無作為の部分集合の構成と AUC_b(Spearman、判定に使わない)')
    desc = []
    for c in ['n_groups_touched', 'n_groups_removed_full', 'n_groups_left', 'n_muni_left', 'n_irr_dropped']:
        rho = spearmanr(df[c], df.auc).statistic if df[c].nunique() > 1 else np.nan
        desc.append({'var': c, 'rand_mean': df[c].mean(), 'rand_min': df[c].min(), 'rand_max': df[c].max(),
                     'NP_ni_value': st_ni.get(c, int(irr.sum())), 'spearman_with_auc': rho})
    dsc = pd.DataFrame(desc)
    dsc.to_csv(os.path.join(out_dir, 'structure_vs_auc.csv'), index=False, encoding='utf-8-sig')
    log(dsc.round(4).to_string(index=False))
    tab = df.groupby('n_groups_removed_full').auc.agg(['size', 'mean', 'min', 'max'])
    log('  丸ごと消えた集団の数ごとの AUC_b\n' + tab.round(4).to_string())
    tab.to_csv(os.path.join(out_dir, 'auc_by_full_removed.csv'), encoding='utf-8-sig')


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
    log(f'A060({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-080')
    if args.part == 'trial':
        run(log, out_dir, [0], 3)
    else:
        run(log, out_dir, [0, 1, 2], 200)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
