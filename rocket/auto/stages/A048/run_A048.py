"""
A048(AEXP-048): 灌水ありの件を除いた NP(Q-068、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち irrigation が「なし」の102件に絞り、
  NP_ni  段階39 の NP(主)
  D_ni   段階41 の D_full(参考)
を段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)で評価する。
分類器は A039 の核の形の解き方を重み1で使う(sklearn と照合)。分割は make_splits(y102, muniCd102, 5, 20, 0)、
置換は102件の中で市町村×年の中の並べ替え default_rng([68, i])。
記述: 段階39 の120件の NP の OOF スコア(保存値)を、灌水なしどうしのペア / 灌水ありを含むペアに分けた合算 AUC。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A048/run_A048.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A048/run_A048.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A048/(試運転は trial/)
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
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A048')
CONFIGS = {'NP_ni': '主', 'D_ni': '参考'}
NONE = '無し'


def load_all(log):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    same_order = (np.array_equal(meta.field_id.values, m41.field_id.values)
                  and np.array_equal(meta.year.values, m41.year.values))
    st = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_static.csv'),
                     encoding='utf-8-sig', dtype={'muniCd': str})[['field_id', 'year', 'irrigation']]
    j = meta[['field_id', 'year', 'irrigation']].merge(st, on=['field_id', 'year'], how='left', suffixes=('', '_st'))
    same_irr = (j.irrigation.fillna('NA') == j.irrigation_st.fillna('NA')).all()
    irr = (meta.irrigation.fillna('NA').astype(str).str.strip() != NONE).values
    log(f'  確認1 段階39・41 の meta の順が同じ {same_order}、meta の irrigation が field_year_static.csv と同じ {same_irr}')
    log('  irrigation の値と件数(多収 y=1 / 低収 y=0):')
    ct = pd.crosstab(meta.irrigation.fillna('NA'), meta.y)
    log('    ' + ct.to_string().replace('\n', '\n    '))
    log(f'  灌水あり {int(irr.sum())} 件(多収 {int(meta.y[irr].sum())} / 低収 {int((1 - meta.y[irr]).sum())})・'
        f'{meta.muniyear[irr].nunique()} 集団、灌水なし {int((~irr).sum())} 件')
    if not (same_order and same_irr and irr.sum() == 18):
        raise SystemExit('件・順・灌水の値が想定と違う。止めて報告する')
    return meta, irr


def describe_full(log, out_dir, meta, irr):
    """段階39 の120件の NP の OOF スコア(保存値)をペアの種類で分けた合算 AUC(記述)。"""
    ref = a39.load_ref(list(range(10)))
    sp120 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    C, N = s27.pair_sums(ref['S'], meta, sp120)
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    nn = (~irr)[:, None] & (~irr)[None, :]
    kinds = {'全ペア': np.ones_like(nn), '灌水なしどうし': nn, '灌水ありを含む': ~nn,
             '灌水なしどうし・地域内 W': nn & same, '灌水ありを含む・地域内 W': ~nn & same}
    rows = []
    for k, mk in kinds.items():
        n_pairs = (N * mk).sum() / ref['S'].shape[0]
        rows.append({'pairs': k, 'pooled_auc': (C * mk).sum() / (N * mk).sum(), 'n_scored_pairs_per_seed': n_pairs})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'full120_pairs.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述] 段階39 の120件の NP(保存値、乱数0〜9)のペアの合算 AUC\n' + df.round(4).to_string(index=False))


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta_all, irr = load_all(log)
    describe_full(log, out_dir, meta_all, irr)
    sel = ~irr
    meta = meta_all[sel].reset_index(drop=True)
    log(f'\n  対象 {len(meta)} 件(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if not (len(meta) == 102 and int(meta.y.sum()) == 51):
        raise SystemExit('102件・多収51件にならない。止めて報告する')
    Xs = {'NP_ni': np.load(os.path.join(D39, 'NP_X.npy'))[sel],
          'D_ni': np.load(os.path.join(D41, 'D_full_X.npy'))[sel]}
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '灌水なし102件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([68, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認2 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    res, rows = {}, []
    for cn, role in CONFIGS.items():
        X = Xs[cn]
        log(f'\n[{cn}]({role}、形 {X.shape})')
        res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        per = pd.DataFrame(res[cn]['seed'])
        a = per.all_auc.mean()
        null = res[cn]['null']
        p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
        b = per.all_bacc.mean()
        p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
        p_low = (int(np.sum(null[:, 1] <= a)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'config': cn, 'role': role, 'n': len(y), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
                     'p_lower': p_low, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'bacc': b, 'bacc_null_q95': np.nanquantile(null[:, 0], .95), 'p_bacc': p_b,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
        log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 '
            f'{np.nanmean(null[:, 1]):.4f}・95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、'
            f'bacc {b:.4f}(p {p_b:.4f})、alpha 上限 {per.alpha_at_max.mean():.2f}')
    dd, _ = s39.diffs(res, [('NP_ni', 'D_ni')], meta, sp, n_boot, '灌水なし102件')
    # 地域内 W / 地域間 B(同じ年・違う市町村)のペアの合算 AUC(記述)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    for cn in CONFIGS:
        C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
        i = [r['config'] for r in rows].index(cn)
        rows[i]['W_pooled'] = (C * same).sum() / (Nn * same).sum()
        rows[i]['B_pooled'] = (C * between).sum() / (Nn * between).sum()
        log(f'  {cn} の地域内 W {rows[i]["W_pooled"]:.4f}・地域間 B {rows[i]["B_pooled"]:.4f}(記述)')
    ps = pd.concat([pd.DataFrame(res[cn]['seed']) for cn in res])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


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
    log(f'A048({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-068')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
