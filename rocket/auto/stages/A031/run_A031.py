"""
A031(AEXP-031): NP_apc5 を判定を固定して別の乱数で確かめる(Q-046、計算の前に plan_queue.md に記入)。

AEXP-030 の参考 NP_apc5(降水 ≥ 5 mm で雨の日を決めた N_post、0.637、p 0.004)の入力はそのままにして、次の3つだけを変える:
  - カーネルの乱数: 0〜9 → 10〜19
  - 分割: make_splits(y, muniCd, 5, 20, 0) → make_splits(y, muniCd, 5, 20, 20)(分割の乱数 20〜39)
  - 置換の乱数: default_rng([0, i]) → default_rng([31, i])。置換は市町村×年の中で1000回
主は NP_apc5、参考は段階39 の NP を同じ新しい設定で(差のブートストラップ用、記述)。
最初に、主の評価の分割・カーネルの乱数0 で NP_apc5 の全体 AUC が AEXP-030 の保存値と一致するかを確かめる。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A031/run_A031.py --part trial   (乱数10・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A031/run_A031.py --part main    (乱数10〜19・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A031/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A030'))
import run_A030 as a30  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

a8, s39, s38, s6, s13 = a30.a8, a30.s39, a30.s38, a30.s6, a30.s13
D39 = a30.D39
D30 = a30.NEW_DATA
O30 = a30.OUT_MAIN
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A031')
SPLIT_SEED0 = 20
PERM_BASE = 31
TARGETS = {'NP_apc5': ('主', os.path.join(D30, 'NP_apc5_X.npy')),
           'NP': ('参考', os.path.join(D39, 'NP_X.npy'))}


def perm_sets_new(key, meta, P):
    """段階13 の perm_sets と同じ形(市町村×年の中)で、置換の乱数だけ default_rng([PERM_BASE, i]) にしたもの。"""
    assert key != 'year_median'
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).reshape(P, len(y))
    for gg in np.unique(g):
        assert (Ym[:, g == gg].sum(1) == y[g == gg].sum()).all()
    rows = np.arange(1, P + 1)
    return Ym, Ym, Ym, rows, rows, 'muniyear'


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def run(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D30, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(meta.field_id.values, m39.field_id.values) and np.array_equal(meta.year.values, m39.year.values)
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = {k: np.load(p) for k, (_, p) in TARGETS.items()}

    # ---- 確認: 主の評価の分割・カーネルの乱数0 で NP_apc5 の全体 AUC が AEXP-030 と一致
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    chk = s6.eval_cached(s6.fold_features('minirocket', 0, X['NP_apc5'], sp0), y, sp0).auc.mean()
    ps30 = pd.read_csv(os.path.join(O30, 'per_seed.csv'), encoding='utf-8-sig')
    ref = ps30[(ps30.config == 'NP_apc5') & (ps30.seed == 0)].all_auc.iloc[0]
    ok = np.isclose(chk, ref, rtol=0, atol=1e-12)
    log(f'  確認 主の評価・乱数0 の NP_apc5 の全体 AUC {chk:.6f} が AEXP-030 の保存値 {ref:.6f} と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')

    # ---- 本体: 分割の乱数 20〜39、カーネルの乱数 10〜19、置換 default_rng([31, i])
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1}')
    same = sum(np.array_equal(a[3], b[3]) for a, b in zip(sp, sp0))
    log(f'  主の評価の分割とテストの件が同じ fold: {same} / {len(sp)}')
    s13.perm_sets = perm_sets_new   # s27.run_input が使う置換を差し替える(この実行の中だけ)
    chk_ps = s13.perm_sets('median', meta, 3)[2]
    assert np.array_equal(chk_ps[0], permute_within(y, meta.muniyear.to_numpy(dtype=str), np.random.default_rng([PERM_BASE, 0])))
    a30_sum = pd.read_csv(os.path.join(O30, 'auc_summary.csv'), encoding='utf-8-sig').set_index('config')
    res, rows, t0 = {}, [], time.time()
    for nm, (role, path) in TARGETS.items():
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        r = {x['metric']: x for x in res[nm]['summary']}
        a = r['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        p = (int(np.sum(null >= a['mean'])) + 1) / (P + 1)
        assert np.isclose(p, a['p'])
        lo, hi = wilson(p, P)
        mv = a30_sum.loc[nm]
        rows.append({'role': role, 'config': nm, 'n': len(meta), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                     'split_seed0': SPLIT_SEED0, 'perm_base': PERM_BASE, 'n_perm': P,
                     'auc': a['mean'], 'seed_min': a['seed_min'], 'seed_max': a['seed_max'],
                     'bacc': r['all_bacc']['mean'], 'p_bacc': r['all_bacc']['p'],
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': a.get('alpha_at_max'),
                     'W': r['W']['mean'], 'p_W': r['W'].get('p', np.nan), 'B': r['B']['mean'], 'p_B': r['B'].get('p', np.nan),
                     'prev_auc': mv.auc, 'prev_q95': mv.auc_null_q95, 'prev_p': mv.p_auc, 'prev_n_perm': mv.n_perm,
                     'auc_minus_prev': a['mean'] - mv.auc})
        log(f'  {nm}: AUC {a["mean"]:.4f}(乱数 {a["seed_min"]:.4f}〜{a["seed_max"]:.4f}、AEXP-030 {mv.auc:.4f})、'
            f'帰無の平均 {rows[-1]["null_mean"]:.4f}、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]  '
            f'bacc {rows[-1]["bacc"]:.3f}(p {rows[-1]["p_bacc"]:.4f})  W {rows[-1]["W"]:.3f} / B {rows[-1]["B"]:.3f}  '
            f'alpha 上限 {rows[-1]["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    dd, boot = s39.diffs(res, [('NP_apc5', 'NP')], meta, sp, n_boot, '分割20〜39・乱数10〜19')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、記述)]\n' + dd.round(4).to_string(index=False))
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in TARGETS]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A031({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-046')
    if args.part == 'trial':
        run(log, out_dir, [10], 20, 100)
    else:
        run(log, out_dir, list(range(10, 20)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
