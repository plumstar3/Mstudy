"""
A098(AEXP-098): 弾性距離 MSM(Move-Split-Merge)を特徴量にして Ridge で分類(Q-120、計算の前に plan_queue.md に記入)。

  距離      MSM(帯の制約なし、numba で自作)。費用 c = 1 を、学習 fold の全ての日の値の標準偏差 s_tr で割った系列に当てる
            (= 元の尺度で c = s_tr)。sktime 1.2.0 の msm_distance と照合
  特徴量    全120件から学習 fold の各件への MSM 距離(n_train 列)
  分類      学習 fold だけで StandardScaler → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)。
            make_splits(y, muniCd, 5, 20, 0)。観測と置換1000回(市町村×年の中、default_rng([120, i]))を
            A039 の fold_job でまとめて解き sklearn と照合
  差        MSD_x − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ2000回

実行(rocket/ から、すべて venv_rocket):
  venv_rocket/Scripts/python auto/stages/A098/run_A098.py --part check   (sktime と照合、距離の広がり)
  venv_rocket/Scripts/python auto/stages/A098/run_A098.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A098/run_A098.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A098/(試運転は trial/)
"""
import argparse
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
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A098')
INPUTS = ['NP', 'N']          # NP が主
C_MSM = 1.0


# ---------------------------------------------------------------- MSM(numba、自作)
@njit(cache=False)
def _cost(new, a, b, c):
    if (a <= new <= b) or (a >= new >= b):
        return c
    return c + min(abs(new - a), abs(new - b))


@njit(cache=False)
def msm(x, y, c):
    n, m = len(x), len(y)
    D = np.empty((n, m))
    D[0, 0] = abs(x[0] - y[0])
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + _cost(x[i], x[i - 1], y[0], c)
    for j in range(1, m):
        D[0, j] = D[0, j - 1] + _cost(y[j], x[0], y[j - 1], c)
    for i in range(1, n):
        for j in range(1, m):
            d1 = D[i - 1, j - 1] + abs(x[i] - y[j])
            d2 = D[i - 1, j] + _cost(x[i], x[i - 1], y[j], c)
            d3 = D[i, j - 1] + _cost(y[j], x[i], y[j - 1], c)
            D[i, j] = min(d1, min(d2, d3))
    return D[n - 1, m - 1]


@njit(parallel=True, cache=False)
def msm_matrix(X, c):
    n = X.shape[0]
    M = np.zeros((n, n))
    for i in prange(n):
        for j in range(n):
            if j > i:
                M[i, j] = msm(X[i], X[j], c)
    return M + M.T


def load_X(k):
    X = np.load(os.path.join(D43, f'X_{k}.npy')).astype(float)
    return X[:, 0, :] if X.ndim == 3 else X


def dist_for_fold(X, tr):
    s = float(np.std(X[tr]))
    if not s > 0:
        raise SystemExit('学習 fold の値の標準偏差が0。止めて記録する')
    return msm_matrix(X / s, C_MSM), s


def part_check(log):
    from sktime.dists_kernels._numba_distances._distance import msm_distance
    import importlib.metadata as im
    log(f'  sktime {im.version("sktime")}')
    rng = np.random.default_rng(0)
    for k in INPUTS:
        X = load_X(k)
        s = float(np.std(X))
        t0 = time.time()
        M = msm_matrix(X / s, C_MSM)
        t1 = time.time() - t0
        dev = 0.0
        for i in range(0, 120, 7):
            for j in range(0, 120, 5):
                ref = msm_distance(X[i] / s, X[j] / s, c=C_MSM)
                dev = max(dev, abs(M[i, j] - ref))
        off = M[~np.eye(len(M), dtype=bool)]
        log(f'  {k}: s(全120件の目安){s:.5f}、sktime との最大絶対差(18 × 24 組){dev:.2e}、非対角 平均 {off.mean():.3f} '
            f'SD {off.std():.3f} 最小 {off.min():.3f} 最大 {off.max():.3f}  [{t1:.1f}s]')
        if dev > 1e-8:
            raise SystemExit(f'{k}: sktime と一致しない({dev:.2e})。止めて記録する')
    A = rng.normal(size=(6, 40))
    B = rng.normal(size=(5, 33))
    dev = max(abs(msm(A[i], B[j], 0.7) - msm_distance(A[i], B[j], c=0.7)) for i in range(6) for j in range(5))
    log(f'  乱数の系列(長さ 40 と 33、c 0.7): sktime との最大絶対差 {dev:.2e}')
    assert dev < 1e-8
    # 距離の公理の簡単な確認(対称・三角不等式)
    M = msm_matrix(load_X('NP') / float(np.std(load_X('NP'))), C_MSM)
    tri = (M[:, :, None] + M[None, :, :] - M[:, None, :]).min()   # M[i,k] + M[k,j] − M[i,j]
    log(f'  NP: 対称 {np.allclose(M, M.T)}、三角不等式の最小の余り {tri:.2e}(負なら破れ)')


# ---------------------------------------------------------------- 評価
def _fold(X, tr, te, y, ones, PI, n_check, a39):
    from sklearn.preprocessing import StandardScaler
    M, s = dist_for_fold(X, tr)
    F = M[:, tr]
    sd_off = M[np.ix_(tr, tr)][~np.eye(len(tr), dtype=bool)].std()
    sc = StandardScaler().fit(F[tr])
    Fs = sc.transform(F)
    return a39.fold_job(Fs[tr], Fs[te], tr, y, ones, PI, n_check) + (s, sd_off)


def run_config(nm, X, meta, sp, PI, log, out_dir, a39, s6, s13):
    from joblib import Parallel, delayed
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'P': len(PI), 'n': len(meta), 'c': C_MSM}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'  {nm}: 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    ones = np.ones(len(y))
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(_fold)(X, tr, te, y, ones, PI, 3, a39) for r, f, tr, te in sp)
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'{nm}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
    sds = [x[-1] for x in res]
    if max(sds) < 1e-9:
        raise SystemExit(f'{nm}: 距離がほぼ定数。止めて記録する')
    S = np.full((1, s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    Yall = np.vstack([y, y[PI]])
    for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res]),
           'alpha_at_min': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[0]) for x in res]),
           'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res]) if P else np.nan,
           'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in res),
           's_tr_mean': np.mean([x[-2] for x in res]), 'dist_offdiag_sd_min': min(sds),
           'fold_auc_sd': np.nanstd(A[:, 0])}
    log(f'  {nm}: 全体 AUC {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}・下限 '
        f'{row["alpha_at_min"]:.2f}(置換の上限 {row["alpha_at_max_perm"]:.2f})  s_tr 平均 {row["s_tr_mean"]:.5f}  '
        f'sklearn との最大相対差 {max_dev:.1e}  [{time.time() - t0:.0f}s]')
    out = {'S': S, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def _ext_fold(X, y, tr, te, s6):
    from sklearn.preprocessing import StandardScaler
    M, s = dist_for_fold(X, tr)
    F = M[:, tr]
    sc = StandardScaler().fit(F[tr])
    Fs = sc.transform(F)
    clf = s6.RidgeNTrain().fit(Fs[tr], y[tr])
    return clf.decision_function(Fs[te]), clf.alpha_ / len(tr)


def evaluate(log, out_dir, P, n_boot, do_ext):
    from joblib import Parallel, delayed
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
    s6.N_JOBS = s13.N_JOBS

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert np.array_equal(m43.field_id.values, meta.field_id.values) and np.array_equal(m43.year.values, meta.year.values)
    assert np.array_equal(np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :], load_X('NP'))
    log('  確認 段階43 と段階39 の件の順・NP の値が一致')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([120, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    res_all = {}
    for k in INPUTS:
        log(f'\n[MSD_{k}]')
        res_all[f'MSD_{k}'] = run_config(f'MSD_{k}', load_X(k), meta, sp, PI, log, out_dir, a39, s6, s13)

    ref = a39.load_ref(list(range(10)))
    res_all['NP'] = ref
    nref = ref['S'].shape[0]
    res_b = {k: ({'S': np.repeat(v['S'], nref, axis=0), 'seed': v['seed']} if k != 'NP' else v) for k, v in res_all.items()}
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in [f'MSD_{k}' for k in INPUTS] + ['NP']:
        a = np.mean([x['all_auc'] for x in res_all[nm]['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in res_all[nm]['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in res_all[nm]['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm != 'NP':
            null = res_all[nm]['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), res_all[nm]['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pairs = [(f'MSD_{k}', 'NP') for k in INPUTS]
    dd, boot = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({k: res_all[k]['S'].mean(axis=(0, 1)) for k in res_all})
    for nm, f in [('MT_NP', 'A093/scores_MT_NP.npy'), ('GAK_NP', 'A096/scores_GAK_NP.npy'), ('GAK_N', 'A096/scores_GAK_N.npy')]:
        pth = os.path.join(ROCKET_DIR, 'auto', 'outputs', f)
        if os.path.exists(pth):
            Sm[nm] = np.load(pth).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())

    if not do_ext:
        return
    # 拡張の評価(記述、置換なし)
    X225 = np.load(os.path.join(D92, 'NP_X225.npy')).astype(float)[:, 0, :]
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(m) == 225 and np.array_equal(m.field_id.values[:120], meta.field_id.values)
    assert np.array_equal(X225[:120], load_X('NP'))
    y2, src = m.y.values, m.src.values
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    t0 = time.time()
    out = Parallel(n_jobs=s13.N_JOBS)(delayed(_ext_fold)(X225, y2, tr, te, s6) for r, f, tr, te in sp2)
    a_all, a_m, a_h, amax = [], [], [], []
    for (r, f, tr, te), (dec, al) in zip(sp2, out):
        a_all.append(a39.auc_or_nan(y2[te], dec))
        for sub, lst in [('main120', a_m), ('hold105', a_h)]:
            kk = src[te] == sub
            lst.append(a39.auc_or_nan(y2[te][kk], dec[kk]) if kk.sum() > 1 else np.nan)
        amax.append(np.isclose(al, a39.BASE_ALPHAS[-1]))
    ext = pd.DataFrame([{'config': 'MSD_NP_ext', 'auc_ext_all': np.nanmean(a_all), 'auc_ext_main120': np.nanmean(a_m),
                         'auc_ext_hold105': np.nanmean(a_h), 'alpha_at_max': np.mean(amax)}])
    ext.to_csv(os.path.join(out_dir, 'ext.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[拡張の評価 MSD_NP_ext(225件、記述、置換なし。比べる相手 NP_ext 0.557)] [{time.time() - t0:.0f}s]\n'
        + ext.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='check', choices=['check', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A098({args.part})  設定は plan_queue.md の Q-120')
    if args.part == 'check':
        part_check(log)
    elif args.part == 'trial':
        evaluate(log, out_dir, 20, 100, False)
    else:
        evaluate(log, out_dir, 1000, 2000, True)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
