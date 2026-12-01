"""
A002(AEXP-002): 2016年だけで D_A_W3 を確かめる(Q-002)。

段階41・42 の入力(保存済み、120件)のうち year = 2016 の行だけに絞り、2016年の中だけで学習・評価する。
ラベルは120件のときのまま(市町村×年の中の中央値分割)。分類器は段階41 と同じ。
  - カーネルの乱数 0〜9
  - 分割 make_splits(y16, muniCd16, k, 20, 0)。k は 5, 4, 3 の順に、テスト側が片方のクラスだけの fold が
    1つも無い最大の k(AUC を見る前に分割だけで決める。--part check)
  - 置換は市町村×年の中で1000回、乱数 default_rng([2, i])(段階41・42・AEXP-001 と独立)
主は D_A_W3、参考は D_full・NP_full。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A002\\run_A002.py --part check   (件数と fold の確認だけ。AUC は出さない)
  venv_rocket\\Scripts\\python auto\\stages\\A002\\run_A002.py --part trial   (確認と所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A002\\run_A002.py --part main    (本番)
出力: rocket/auto/outputs/A002/(試運転は trial/、確認は check/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage42'))
import run_stage42 as s42  # noqa: E402
from src.evaluation import make_splits, permute_within, split_table  # noqa: E402

s41, s40, s38, s6, s13 = s42.s41, s42.s40, s42.s38, s42.s6, s42.s13
D41, D40 = s41.NEW_DATA, s40.NEW_DATA
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A002')
YEAR = 2016
PERM_BASE = 2
K_CANDIDATES = [5, 4, 3]
TARGETS = {
    'D_A_W3': ('主', os.path.join(D41, 'D_A_W3_X.npy')),
    'D_full': ('参考', os.path.join(D41, 'D_full_X.npy')),
    'NP_full': ('参考', os.path.join(D40, 'NP_full_X.npy')),
}
s38.NAMES.update({'D_A_W3': 'D、W3(t = 35〜59)の外を0(段階41)', 'D_full': 'D(窓の操作なし、段階41)'})
# 主の評価(120件、分割の乱数0〜19・カーネルの乱数0〜9・置換1000回)の値。段階42
MAIN_EVAL = os.path.join(ROCKET_DIR, 'outputs', 'stage42', 'perm1000_summary.csv')


def perm_sets_new(key, meta, P):
    """段階13 の perm_sets と同じ形(市町村×年の中)で、置換の乱数だけ default_rng([PERM_BASE, i]) にしたもの。"""
    assert key != 'year_median'
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).reshape(P, len(y))
    rows = np.arange(1, P + 1)
    return Ym, Ym, Ym, rows, rows, 'muniyear'


def load_subset(log):
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40)
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて報告する')
    assert not (meta.field_id == 515).any()
    log('  120件の年ごとの件数: ' + ', '.join(f'{yr} {n}' for yr, n in meta.year.value_counts().sort_index().items()))
    mask = (meta.year == YEAR).to_numpy()
    m16 = meta.iloc[np.flatnonzero(mask)].reset_index(drop=True)
    log(f'  {YEAR}年: {len(m16)} 件(多収 {int(m16.y.sum())} / 低収 {int((1 - m16.y).sum())})・'
        f'{m16.muniyear.nunique()} 集団・{m16.muniCd.nunique()} 市町村')
    g = m16.groupby('muniyear').y.agg(['size', 'sum'])
    log(f'  集団の件数 {g["size"].min()}〜{g["size"].max()}、両クラスがある集団 {int(((g["sum"] > 0) & (g["sum"] < g["size"])).sum())}')
    return mask, m16


def choose_k(m16, log):
    for k in K_CANDIDATES:
        if m16.muniCd.nunique() < k:
            continue
        sp = make_splits(m16.y.values, m16.muniCd.values, k, s6.N_REPEATS, 0)
        t = split_table(sp, m16.y.values, m16.muniCd.values)
        n_one = int(((t.n_test_pos == 0) | (t.n_test_neg == 0)).sum())
        log(f'  k = {k}: テスト件数 {t.n_test.min()}〜{t.n_test.max()}、テストの市町村数 {t.n_test_groups.min()}〜'
            f'{t.n_test_groups.max()}、片方のクラスだけの fold {n_one} / {len(t)}')
        if n_one == 0:
            return k, sp
    return None, None


def run(log, out_dir, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    mask, m16 = load_subset(log)
    k, sp = choose_k(m16, log)
    if k is None:
        raise SystemExit('どの k でも片方のクラスだけの fold が出る。止めて記録する')
    log(f'  使う k = {k}')
    s38.check_splits(m16, sp, log, f'{YEAR}年、k = {k}、分割の乱数 0〜{s6.N_REPEATS - 1}')
    if seeds is None:
        return
    s13.perm_sets = perm_sets_new   # s27.run_input が使う置換を差し替える(この実行の中だけ)
    main_ev = pd.read_csv(MAIN_EVAL, encoding='utf-8-sig').set_index('config')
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
        mv = main_ev.loc[nm]
        rows.append({'role': role, 'config': nm, 'year': YEAR, 'n': len(m16), 'k': k,
                     'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'perm_base': PERM_BASE, 'n_perm': P,
                     'auc': r['mean'], 'seed_min': r['seed_min'], 'seed_max': r['seed_max'],
                     'bacc': sm['all_bacc']['mean'], 'null_mean': np.nanmean(null),
                     'auc_null_q95': np.nanquantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                     'p_lt_005': p < 0.05, 'alpha_at_max': r['alpha_at_max'],
                     'W': sm['W']['mean'], 'W_p': sm['W'].get('p', np.nan), 'B': sm['B']['mean'],
                     'B_p': sm['B'].get('p', np.nan), 'n_pairs_W': sm['W']['n_pairs_per_repeat'],
                     'n_pairs_B': sm['B']['n_pairs_per_repeat'],
                     'main_auc_120': mv.auc, 'main_p_120': mv.p})
        log(f'  {nm}: AUC {r["mean"]:.4f}(120件の主の評価 {mv.auc:.4f})、95%点 {rows[-1]["auc_null_q95"]:.4f}、'
            f'p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、alpha 上限 {r["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))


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
    log(f'A002({args.part})  並列数 {s13.N_JOBS}')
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
