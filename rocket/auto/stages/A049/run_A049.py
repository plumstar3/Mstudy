"""
A049(AEXP-049): 品種が集団の中で同じ集団だけでの NP(Q-069、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち、市町村×年の集団の中で品種が1つ・欠測なしの18集団・74件に絞り、
  NP_bh   段階39 の NP(主)を段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV
  B3_bh   品種の one-hot + 播種日の通日 → LR(段階14 の B3、参考)、同じ74件
  B3_120  同じ B3 を全120件で(参考、段階39 と同じ分割・置換)
分類器は A039 の核の形の解き方を重み1で使う(sklearn と照合)。分割は make_splits(y74, muniCd74, 5, 20, 0)、
置換は74件の中で市町村×年の中の並べ替え default_rng([69, i])。B3_120 は make_splits(y, muniCd, 5, 20, 0)・default_rng([0, i])。
記述: 段階39 の120件の NP の OOF スコア(保存値)を、部分集合の件どうしのペア / 除いた集団の件を含むペアに分けた合算 AUC。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A049/run_A049.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A049/run_A049.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A049/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage14'))
import run_A039 as a39  # noqa: E402
import run_stage14 as s14  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A049')
EXPECT = {'n': 74, 'n_high': 38, 'n_groups': 18, 'n_muni': 16}


def load_all(log):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    meta['seed_doy'] = pd.to_datetime(meta.seed_date).dt.dayofyear
    st = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_static.csv'),
                     encoding='utf-8-sig', dtype={'muniCd': str})[['field_id', 'year', 'breed', 'seed_date']]
    j = meta[['field_id', 'year', 'breed', 'seed_date']].merge(st, on=['field_id', 'year'], how='left',
                                                              suffixes=('', '_st'))
    same = ((j.breed.fillna('NA') == j.breed_st.fillna('NA')).all()
            and (j.seed_date.astype(str) == j.seed_date_st.astype(str)).all())
    log(f'  確認1 meta の品種・播種日が field_year_static.csv と同じ {same}、播種日の欠測 {int(meta.seed_doy.isna().sum())}')
    ok = meta.groupby('muniyear').breed.agg(lambda s: s.notna().all() and s.nunique() == 1)
    keep = meta.muniyear.isin(ok[ok].index).values
    ms = meta[keep]
    got = {'n': int(keep.sum()), 'n_high': int(ms.y.sum()), 'n_groups': int(ok.sum()), 'n_muni': ms.muniCd.nunique()}
    log(f'  部分集合: {got}(想定 {EXPECT})')
    for g, d in meta[~keep].groupby('muniyear'):
        log(f'    除く {g}: {len(d)}件(多{int(d.y.sum())}/低{len(d) - int(d.y.sum())})、'
            + '/'.join(d.breed.fillna('(欠測)').astype(str).unique()))
    log('  品種の内訳(部分集合): ' + '、'.join(f'{b} {n}件' for b, n in ms.breed.value_counts().items()))
    if not (same and got == EXPECT and meta.seed_doy.notna().all()):
        raise SystemExit('件・品種・播種日が想定と違う。止めて報告する')
    return meta, keep


def describe_full(log, out_dir, meta, keep):
    """段階39 の120件の NP の OOF スコア(保存値)をペアの種類で分けた合算 AUC(記述)。"""
    ref = a39.load_ref(list(range(10)))
    sp120 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    C, N = s27.pair_sums(ref['S'], meta, sp120)
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    kk = keep[:, None] & keep[None, :]
    kinds = {'全ペア': np.ones_like(kk), '部分集合どうし': kk, '除いた集団の件を含む': ~kk,
             '部分集合どうし・地域内 W': kk & same, '除いた集団・地域内 W': ~kk & same}
    rows = []
    for k, mk in kinds.items():
        rows.append({'pairs': k, 'pooled_auc': (C * mk).sum() / (N * mk).sum(),
                     'n_scored_pairs_per_seed': (N * mk).sum() / ref['S'].shape[0]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'full120_pairs.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述] 段階39 の120件の NP(保存値、乱数0〜9)のペアの合算 AUC\n' + df.round(4).to_string(index=False))


def run_b3(nm, meta, sp, PI, n_seeds, log):
    """B3(品種 + 播種日 → LR)。乱数によらないので、スコアを n_seeds 通り分並べて NP と重みをそろえる。"""
    t0 = time.time()
    y = meta.y.values
    P = len(PI)
    F = s14.b3_features(meta)
    Y = np.vstack([y, y[PI]])
    decs = Parallel(n_jobs=s13.N_JOBS)(delayed(s14._b3_fold)(F, tr, te, Y) for r, f, tr, te in sp)
    S1 = np.full((s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for k, ((r, f, tr, te), dec) in enumerate(zip(sp, decs)):
        S1[r, te] = dec[0]
        Yte = Y[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': None, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.nan, 'alpha_at_max_perm': np.nan}
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]
    log(f'    {nm}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  [{time.time() - t0:.0f}s]')
    return {'S': np.repeat(S1[None], n_seeds, axis=0), 'seed': [row] * n_seeds, 'null': null}


def summarize(nm, role, res, meta, sp, P, seeds_lbl, rows, log):
    per = pd.DataFrame(res['seed'])
    a = per.all_auc.mean()
    null = res['null']
    p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
    b = per.all_bacc.mean()
    p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
    p_low = (int(np.sum(null[:, 1] <= a)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    g = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(res['S'], meta, sp)
    r = {'config': nm, 'role': role, 'n': len(meta), 'kernel_seeds': seeds_lbl, 'n_perm': P,
         'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
         'null_mean': np.nanmean(null[:, 1]), 'null_sd': np.nanstd(null[:, 1]),
         'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p, 'p_lower': p_low,
         'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
         'bacc': b, 'bacc_null_q95': np.nanquantile(null[:, 0], .95), 'p_bacc': p_b,
         'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean(),
         'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
    rows.append(r)
    log(f'  {nm}({role}): AUC {a:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})、帰無の平均 {r["null_mean"]:.4f}'
        f'・SD {r["null_sd"]:.4f}・95%点 {r["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、下側 p {p_low:.4f}、'
        f'bacc {b:.4f}(p {p_b:.4f})、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}(記述)、alpha 上限 {r["alpha_at_max"]:.2f}')


def make_perm(meta, P, key):
    g = meta.muniyear.to_numpy(dtype=str)
    n = len(meta)
    PI = np.array([permute_within(np.arange(n), g, np.random.default_rng([key, i])) for i in range(P)]).reshape(P, n)
    ok = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    assert ok
    return PI


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta_all, keep = load_all(log)
    describe_full(log, out_dir, meta_all, keep)
    meta = meta_all[keep].reset_index(drop=True)
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '品種の部分集合74件')
    PI = make_perm(meta, P, 69)
    log('  確認2 置換は市町村×年の中だけで並べ替える: True')
    rows, res = [], {}
    lbl = f'{seeds[0]}-{seeds[-1]}'

    X = np.load(os.path.join(D39, 'NP_X.npy'))[keep]
    log(f'\n[NP_bh](主、形 {X.shape})')
    res['NP_bh'] = a39.run_config('NP_bh', X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
    summarize('NP_bh', '主', res['NP_bh'], meta, sp, P, lbl, rows, log)

    log('\n[B3_bh](参考、74件)')
    res['B3_bh'] = run_b3('B3_bh', meta, sp, PI, len(seeds), log)
    summarize('B3_bh', '参考', res['B3_bh'], meta, sp, P, '-', rows, log)
    dd1, _ = s39.diffs(res, [('NP_bh', 'B3_bh')], meta, sp, n_boot, '品種の部分集合74件')

    log('\n[B3_120](参考、120件、段階39 と同じ分割・置換)')
    y120 = meta_all.y.values
    sp120 = make_splits(y120, meta_all.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    PI120 = make_perm(meta_all, P, 0)
    r120 = {'B3_120': run_b3('B3_120', meta_all, sp120, PI120, len(seeds), log)}
    summarize('B3_120', '参考', r120['B3_120'], meta_all, sp120, P, '-', rows, log)
    ref = a39.load_ref(seeds)
    r120['NP'] = {'S': ref['S'], 'seed': ref['seed']}
    dd2, _ = s39.diffs(r120, [('NP', 'B3_120')], meta_all, sp120, n_boot, '全120件')
    log(f'  (参照)段階39 の NP: AUC {np.mean([x["all_auc"] for x in ref["seed"]]):.4f}(保存値、乱数 {lbl})')

    ps = pd.concat([pd.DataFrame(res['NP_bh']['seed'])])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd = pd.concat([dd1, dd2])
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
    log(f'A049({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-069')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
