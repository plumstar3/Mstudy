"""
A001(AEXP-001): 後半 W3 だけの入力(D・N・NP)を、カーネルの乱数と CV の分割の両方を変えて確かめる(Q-001)。

段階41・42 の設定(入力・120件・分類器)はそのままにして、次の3つだけを変える:
  - カーネルの乱数: 0〜9 → 10〜19
  - 分割: make_splits(y, muniCd, 5, 20, 0) → make_splits(y, muniCd, 5, 20, 20)(分割の乱数 20〜39、段階20 と同じ)
  - 置換の乱数: default_rng([0, i]) → default_rng([1, i])(段階41・42 と独立な置換)。置換は市町村×年の中で1000回
主は W3 だけの3設定(D_A_W3・N_A_W3・NP_A_W3)、参考は full の3設定。入力は保存済みのもの(新しく作らない)。
最初に、主の評価(分割の乱数0〜19、カーネルの乱数0)で D_A_W3 の全体 AUC が段階41 の保存値と一致するかを確かめる。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A001\\run_A001.py --part trial   (確認と所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A001\\run_A001.py --part main    (本番)
出力: rocket/auto/outputs/A001/(試運転は trial/)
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
from src.evaluation import make_splits, permute_within  # noqa: E402

s41, s40, s38, s6, s13 = s42.s41, s42.s40, s42.s38, s42.s6, s42.s13
D41, O41, D40 = s41.NEW_DATA, s41.OUT_MAIN, s40.NEW_DATA
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A001')
SPLIT_SEED0 = 20
PERM_BASE = 1
TARGETS = {
    'D_A_W3': ('主', os.path.join(D41, 'D_A_W3_X.npy')),
    'N_A_W3': ('主', os.path.join(D41, 'N_A_W3_X.npy')),
    'NP_A_W3': ('主', os.path.join(D40, 'A_W3_X.npy')),
    'D_full': ('参考', os.path.join(D41, 'D_full_X.npy')),
    'N_full': ('参考', os.path.join(D41, 'N_full_X.npy')),
    'NP_full': ('参考', os.path.join(D40, 'NP_full_X.npy')),
}
# 主の評価(分割の乱数0〜19・カーネルの乱数0〜9・置換1000回)の値。段階42(NP_full・NP_A_W3 も段階42)
MAIN_EVAL = os.path.join(ROCKET_DIR, 'outputs', 'stage42', 'perm1000_summary.csv')


def perm_sets_new(key, meta, P):
    """段階13 の perm_sets と同じ形(市町村×年の中)で、置換の乱数だけ default_rng([PERM_BASE, i]) にしたもの。"""
    assert key != 'year_median'
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).reshape(P, len(y))
    rows = np.arange(1, P + 1)
    return Ym, Ym, Ym, rows, rows, 'muniyear'


def run(log, out_dir, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40)
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて報告する')
    assert not (meta.field_id == 515).any()

    # ---- 確認: 主の評価の分割・カーネルの乱数0 で D_A_W3 の全体 AUC が段階41 と一致
    sp0 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    chk = s40.eval_noperm(np.load(TARGETS['D_A_W3'][1]), meta, sp0, [0])['seed'][0]['all_auc']
    ps41 = pd.read_csv(os.path.join(O41, 'per_seed.csv'), encoding='utf-8-sig')
    ref = ps41[(ps41.config == 'D_A_W3') & (ps41.seed == 0)].all_auc.iloc[0]
    ok = np.isclose(chk, ref, rtol=0, atol=1e-12)
    log(f'  確認 主の評価・乱数0 の D_A_W3 の全体 AUC {chk:.6f} が段階41 の保存値 {ref:.6f} と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')

    # ---- 本体: 分割の乱数 20〜39
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1}')
    same = sum(np.array_equal(a[3], b[3]) for a, b in zip(sp, sp0))
    log(f'  主の評価の分割とテストの件が同じ fold: {same} / {len(sp)}')
    s13.perm_sets = perm_sets_new   # s27.run_input が使う置換を差し替える(この実行の中だけ)
    main_ev = pd.read_csv(MAIN_EVAL, encoding='utf-8-sig').set_index('config')
    rows, t0 = [], time.time()
    for nm, (role, path) in TARGETS.items():
        X = np.load(path)
        out = s38.run_mr(nm, X, meta, sp, seeds, P, log, out_dir)
        r = {x['metric']: x for x in out['summary']}['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        k_ge = int(np.sum(null >= r['mean']))
        p = (k_ge + 1) / (P + 1)
        assert np.isclose(p, r['p'])
        lo, hi = s42.wilson(p, P)
        mv = main_ev.loc[nm]
        rows.append({'role': role, 'config': nm, 'n': len(meta), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                     'split_seed0': SPLIT_SEED0, 'perm_base': PERM_BASE, 'n_perm': P,
                     'auc': r['mean'], 'seed_min': r['seed_min'], 'seed_max': r['seed_max'],
                     'bacc': {x['metric']: x for x in out['summary']}['all_bacc']['mean'],
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'alpha_at_max': r['alpha_at_max'],
                     'main_auc': mv.auc, 'main_q95': mv.auc_null_q95, 'main_p': mv.p, 'auc_minus_main': r['mean'] - mv.auc})
        log(f'  {nm}: AUC {r["mean"]:.4f}(主の評価 {mv.auc:.4f})、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} '
            f'[Wilson {lo:.4f}, {hi:.4f}]、alpha 上限 {r["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))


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
    log(f'A001({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        run(log, out_dir, [10, 11], 20)
    else:
        run(log, out_dir, list(range(10, 20)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
