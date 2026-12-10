"""
A070(AEXP-070): NP_S を 1-NN DTW(窓 0.1)で評価する(Q-091、レビュー 2026-12-10 §6-3、事前に決定)。

ユーザーの段階43〜45 の knn_dtw と同じ定義(aeon 1.6.0 の DTW: Sakoe–Chiba の帯 厚さ int(0.1 × 長さ)、
二乗誤差の累積、平方根なし。スコア = 最も近い低収までの距離 − 最も近い多収までの距離)を numba で書き写す。
  確認: 段階43 の X_N・段階41 の分割で、段階44 の DTW・N の保存スコア・AUC 0.597 と一致すること
  主:   A063 の NP_S、分割は A065 と同じ(seed0 = 20)、置換は A065 と同じ default_rng([83, i]) 1000回
  参考: 1-NN ユークリッドの NP_S(置換なし)、DTW_S − NP_S(A065 の保存スコア)の市町村ブートストラップ2000回

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A070/run_A070.py --part trial   (確認と置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A070/run_A070.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A070/(試運転は trial/)
"""
import argparse
import math
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from numba import njit, prange

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s27 = a39.s39, a39.s27
D39 = a39.D39
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
O44 = os.path.join(ROCKET_DIR, 'outputs', 'stage44', 'runs')
O65 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A065')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A070')
SPLIT_SEED0 = 20
WINDOW = 0.1


def sakoe_chiba(n, m, radius_percent):
    """aeon 1.6.0 の _sakoe_chiba_bounding の書き写し。"""
    if n > m:
        return sakoe_chiba(m, n, radius_percent).T
    mat = np.zeros((n, m), dtype=np.bool_)
    max_size = max(n, m) + 1
    thickness = int(radius_percent * min(n, m))
    for step in range(max_size):
        xi = math.floor((step / max_size) * n)
        yi = math.floor((step / max_size) * m)
        mat[max(0, xi - thickness):min(n, xi + thickness + 1), yi] = True
    return mat


@njit(cache=True)
def dtw_one(x, y, bm):
    """aeon 1.6.0 の _dtw_cost_matrix の書き写し(1変量、二乗誤差の累積、最後の値)。"""
    n, m = len(x), len(y)
    c = np.full((n + 1, m + 1), np.inf)
    c[0, 0] = 0.0
    for i in range(n):
        for j in range(m):
            if bm[i, j]:
                d = (x[i] - y[j]) ** 2
                c[i + 1, j + 1] = d + min(c[i, j + 1], c[i + 1, j], c[i, j])
    return c[n, m]


@njit(parallel=True, cache=True)
def dtw_pairwise(X, bm):
    n = X.shape[0]
    D = np.zeros((n, n))
    for i in prange(n):
        for j in range(i + 1, n):
            D[i, j] = dtw_one(X[i], X[j], bm)
    for i in range(n):
        for j in range(i + 1, n):
            D[j, i] = D[i, j]
    return D


def euclid_pairwise(X):
    sq = (X ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))


def knn_eval(Dm, y, sp, PI):
    """1-NN のスコア(d0 − d1)で、観測と置換ごとの fold の AUC・bacc。S: (1, 繰り返し, n)。"""
    P = len(PI)
    Yall = np.vstack([y, y[PI]])
    S = np.full((1, max(r for r, *_ in sp) + 1, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for k, (r, f, tr, te) in enumerate(sp):
        Dte = Dm[np.ix_(te, tr)]
        Ytr = Yall[:, tr]
        dec = np.empty((P + 1, len(te)))
        for j in range(P + 1):
            dec[j] = Dte[:, Ytr[j] == 0].min(1) - Dte[:, Ytr[j] == 1].min(1)
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    return {'S': S, 'fold_auc': A[:, 0], 'auc': np.nanmean(A[:, 0]), 'bacc': np.nanmean(Bc[:, 0]),
            'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}


def check_port(log, bm):
    """段階44 の DTW・N(aeon)と一致するかを確かめる。"""
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    XN = np.load(os.path.join(D43, 'X_N.npy')).astype(float)
    y = m43.y.values
    sp0 = make_splits(y, m43.muniCd.values, 5, 20, 0)
    tm = np.load(os.path.join(D43, 'splits.npz'))['test_mask']
    same_split = all(np.array_equal(np.sort(te), np.flatnonzero(tm[k])) for k, (r, f, tr, te) in enumerate(sp0))
    r = knn_eval(dtw_pairwise(XN, bm), y, sp0, np.zeros((0, len(y)), int))
    z = np.load(os.path.join(O44, 'knn_dtw_N_final.npz'), allow_pickle=True)
    ref_S, ref_auc = z['S'], float(z['seed_auc'][0])
    dev = float(np.nanmax(np.abs(ref_S - r['S'])) / np.nanmax(np.abs(ref_S)))
    ok = same_split and abs(r['auc'] - ref_auc) < 5e-4 and dev < 1e-6
    log(f'  確認 段階43 の分割と make_splits(…, 0) の一致: {same_split}')
    log(f'  確認 DTW・N: 書き写し AUC {r["auc"]:.6f} / 段階44 {ref_auc:.6f}、スコアの最大相対差 {dev:.2e} → {"一致" if ok else "不一致"}')
    if not ok:
        raise SystemExit('書き写しが段階44 と一致しない。止めて記録する')
    return {'check_auc': r['auc'], 'ref_auc': ref_auc, 'max_rel_dev': dev}


def load_np_s_ref():
    saved = pickle.load(open(os.path.join(O65, 'partial_NP_S.pkl'), 'rb'))
    assert saved['tag']['n'] == 120 and saved['tag']['seeds'] == list(range(10, 20))
    return saved['out']


def run(log, out_dir, P, n_boot):
    bm = sakoe_chiba(59, 59, WINDOW)
    log(f'  帯の厚さ int({WINDOW} × 59) = {int(WINDOW * 59)}、帯の中のセル {int(bm.sum())} / {bm.size}')
    chk = check_port(log, bm)

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'\n  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = np.load(os.path.join(D63, 'NP_S_X.npy'))[:, 0, :].astype(float)
    log(f'  NP_S: 形 {X.shape}、0でない値の割合 {np.mean(X != 0):.3f}、全部0の件 {int((X != 0).sum(1).__eq__(0).sum())}')
    sp = make_splits(y, meta.muniCd.values, 5, 20, SPLIT_SEED0)
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([83, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    null65 = np.load(os.path.join(O65, 'null_NP_S.npy'))
    log(f'  確認 A065 の置換の数 {len(null65)}(この段階 {P})')

    t0 = time.time()
    Dd = dtw_pairwise(X, bm)
    De = euclid_pairwise(X)
    n_tie0 = int((Dd[np.triu_indices(len(y), 1)] == 0).sum())
    log(f'  距離: DTW の0のペア {n_tie0}(全部0の件どうしなど)  [{time.time() - t0:.1f}s]')

    t0 = time.time()
    rd = knn_eval(Dd, y, sp, PI)
    re = knn_eval(De, y, sp, PI[:0])
    log(f'  1-NN の評価  [{time.time() - t0:.1f}s]')
    a = rd['auc']
    null = rd['null'][:, 1]
    p = (int(np.sum(null >= a)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same

    def wb(S):
        C, Nn = s27.pair_sums(S, meta, sp)
        return (C * same).sum() / (Nn * same).sum(), (C * between).sum() / (Nn * between).sum()

    ref = load_np_s_ref()
    a_ref = np.mean([x['all_auc'] for x in ref['seed']])
    Wd, Bd = wb(rd['S'])
    We, Be = wb(re['S'])
    Wr, Br = wb(ref['S'])
    rows = [{'config': 'DTW_S', 'role': '主', 'method': '1-NN DTW(窓 0.1、aeon の定義の書き写し)', 'split_seed0': SPLIT_SEED0,
             'n_perm': P, 'auc': a, 'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
             'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'bacc': rd['bacc'],
             'p_bacc': (int(np.sum(rd['null'][:, 0] >= rd['bacc'])) + 1) / (P + 1), 'W_pooled': Wd, 'B_pooled': Bd},
            {'config': 'EUC_S', 'role': '参考(置換なし)', 'method': '1-NN ユークリッド', 'split_seed0': SPLIT_SEED0,
             'n_perm': 0, 'auc': re['auc'], 'bacc': re['bacc'], 'W_pooled': We, 'B_pooled': Be},
            {'config': 'NP_S(A065)', 'role': '参考(保存スコア)', 'method': 'MiniRocket 乱数10〜19', 'split_seed0': SPLIT_SEED0,
             'n_perm': 1000, 'auc': a_ref, 'W_pooled': Wr, 'B_pooled': Br}]
    sm = pd.DataFrame(rows)
    log('\n[まとめ]\n' + sm.drop(columns=['method']).round(4).to_string(index=False))

    res = {'DTW_S': {'S': np.repeat(rd['S'], 10, axis=0), 'seed': [{'all_auc': a}]},
           'EUC_S': {'S': np.repeat(re['S'], 10, axis=0), 'seed': [{'all_auc': re['auc']}]},
           'NP_S': ref}
    dd, _ = s39.diffs(res, [('DTW_S', 'NP_S'), ('EUC_S', 'NP_S'), ('DTW_S', 'EUC_S')], meta, sp, n_boot, '主 120件')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、DTW_S − NP_S 以外は参考)]\n' + dd.round(4).to_string(index=False))
    Sc = pd.DataFrame({'DTW_S': rd['S'].mean(axis=(0, 1)), 'EUC_S': re['S'].mean(axis=(0, 1)),
                       'NP_S': ref['S'].mean(axis=(0, 1))})
    cr = Sc.corr(method='spearman')
    log('\n[OOF スコア(繰り返しの平均)の Spearman 相関(記述)]\n' + cr.round(3).to_string())
    log(f'\n[記述] 多収・低収の NP_S の0でない日の数の平均: {(X[y == 1] != 0).sum(1).mean():.2f} / {(X[y == 0] != 0).sum(1).mean():.2f}')
    log(f'[記述] DTW の fold の AUC: 平均 {np.nanmean(rd["fold_auc"]):.4f}、SD {np.nanstd(rd["fold_auc"]):.4f}、'
        f'0.5 未満の fold {int((rd["fold_auc"] < 0.5).sum())} / {len(sp)}')

    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    pd.DataFrame([chk]).to_csv(os.path.join(out_dir, 'port_check.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(out_dir, 'null_DTW_S.npy'), rd['null'])
    np.savez(os.path.join(out_dir, 'scores.npz'), S_dtw=rd['S'], S_euc=re['S'], fold_auc=rd['fold_auc'])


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
    log(f'A070({args.part})  設定は plan_queue.md の Q-091')
    if args.part == 'trial':
        run(log, out_dir, 20, 100)
    else:
        run(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
