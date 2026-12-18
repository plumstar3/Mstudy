"""
A096(AEXP-096): Global Alignment Kernel(GAK)の SVM で分類(Q-118、計算の前に plan_queue.md に記入)。

  カーネル  局所 log κ(a, b) = −(a − b)²/(2σ²) − log(2 − exp(−(a − b)²/(2σ²)))、すべての整列の和を
            動的計画法(log 空間、帯なし)で。正規化 K(x, y) = exp(log k(x, y) − ½ log k(x, x) − ½ log k(y, y))。
            numba で自作し、tslearn 0.11.0 の cdist_gak と照合
  σ         学習 fold の全ての日の値の、全ての点の組の |a − b| の中央値 × √59(0 なら 0 を除いた中央値)
  分類      SVC(kernel='precomputed', C=1)、decision_function。make_splits(y, muniCd, 5, 20, 0)。
            観測と置換1000回(市町村×年の中、default_rng([118, i]))を同じカーネルで学習し直す
  差        GAK_x − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ2000回

実行(rocket/ から):
  auto/venv_auto/Scripts/python auto/stages/A096/run_A096.py --part check   (tslearn と照合、カーネルの広がり)
  venv_rocket/Scripts/python auto/stages/A096/run_A096.py --part trial      (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A096/run_A096.py --part main       (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A096/(試運転は trial/)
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
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A096')
INPUTS = ['NP', 'N']          # NP が主
C_SVM = 1.0


# ---------------------------------------------------------------- GAK(numba、自作)
@njit(cache=False)
def log_gak(x, y, inv2s2):
    n, m = len(x), len(y)
    C = np.full((n + 1, m + 1), -np.inf)
    C[0, 0] = 0.0
    for i in range(n):
        for j in range(m):
            d = (x[i] - y[j]) ** 2 * inv2s2
            lk = -d - np.log(2.0 - np.exp(-d))
            a, b, c = C[i, j + 1], C[i + 1, j], C[i, j]
            mx = max(a, max(b, c))
            C[i + 1, j + 1] = mx + np.log(np.exp(a - mx) + np.exp(b - mx) + np.exp(c - mx)) + lk
    return C[n, m]


@njit(parallel=True, cache=False)
def log_gak_matrix(X, sigma):
    n = X.shape[0]
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    L = np.zeros((n, n))
    for k in prange(n * (n + 1) // 2):
        # 上三角(対角を含む)の通し番号 → (i, j)
        i = int((np.sqrt(8.0 * k + 1.0) - 1.0) / 2.0)
        while i * (i + 1) // 2 > k:
            i -= 1
        while (i + 1) * (i + 2) // 2 <= k:
            i += 1
        j = k - i * (i + 1) // 2
        v = log_gak(X[i], X[j], inv2s2)
        L[i, j] = v
        L[j, i] = v
    return L


def norm_kernel(L):
    d = np.diag(L)
    return np.exp(L - 0.5 * d[:, None] - 0.5 * d[None, :])


def sigma_of(Xtr):
    from scipy.spatial.distance import pdist
    v = Xtr.reshape(-1, 1)
    dist = pdist(v)
    med = np.median(dist)
    if med == 0:
        med = np.median(dist[dist > 0])
    return float(med * np.sqrt(Xtr.shape[1]))


def load_X(k):
    X = np.load(os.path.join(D43, f'X_{k}.npy')).astype(float)
    return X[:, 0, :] if X.ndim == 3 else X


def part_check(log):
    from tslearn.metrics import cdist_gak
    import importlib.metadata as im
    log(f'  tslearn {im.version("tslearn")}')
    rng = np.random.default_rng(0)
    for k in INPUTS:
        X = load_X(k)
        s = sigma_of(X)
        t0 = time.time()
        K = norm_kernel(log_gak_matrix(X, s))
        t1 = time.time() - t0
        ref = cdist_gak(X[:, :, None], sigma=s)
        dev = np.abs(K - ref).max()
        off = K[~np.eye(len(K), dtype=bool)]
        log(f'  {k}: σ(全120件の目安){s:.5f}、tslearn との最大絶対差 {dev:.2e}、非対角 平均 {off.mean():.4f} SD {off.std():.4f} '
            f'最小 {off.min():.4f} 最大 {off.max():.4f}、固有値の最小 {np.linalg.eigvalsh(K).min():.2e}  [{t1:.1f}s]')
        if dev > 1e-8:
            raise SystemExit(f'{k}: tslearn と一致しない({dev:.2e})。止めて記録する')
    # 長さの違う乱数の系列でも照合
    A = rng.normal(size=(6, 40))
    Kr = norm_kernel(log_gak_matrix(A, 1.3))
    dev = np.abs(Kr - cdist_gak(A[:, :, None], sigma=1.3)).max()
    log(f'  乱数の系列(6 × 40、σ 1.3): tslearn との最大絶対差 {dev:.2e}')
    assert dev < 1e-8


# ---------------------------------------------------------------- 評価(venv_rocket)
def kernel_for_fold(X, tr):
    s = sigma_of(X[tr])
    K = norm_kernel(log_gak_matrix(X, s))
    return K, s


def _fold(K, tr, te, Yall):
    from sklearn.svm import SVC
    Ktr = K[np.ix_(tr, tr)]
    Kte = K[np.ix_(te, tr)]
    dec = np.empty((len(Yall), len(te)))
    nsv = 0
    for j in range(len(Yall)):
        clf = SVC(kernel='precomputed', C=C_SVM).fit(Ktr, Yall[j, tr])
        dec[j] = clf.decision_function(Kte)
        if j == 0:
            nsv = int(clf.n_support_.sum())
            assert list(clf.classes_) == [0, 1]
    return dec, nsv


def run_config(nm, X, meta, sp, PI, log, out_dir, a39, s6, s13):
    from joblib import Parallel, delayed
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'P': len(PI), 'n': len(meta), 'C': C_SVM}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'  {nm}: 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    Yall = np.vstack([y, y[PI]])
    t0 = time.time()
    Ks, sig, sd_off = [], [], []
    for r, f, tr, te in sp:
        K, s = kernel_for_fold(X, tr)
        Ktr = K[np.ix_(tr, tr)]
        sd_off.append(Ktr[~np.eye(len(tr), dtype=bool)].std())
        Ks.append(K)
        sig.append(s)
    log(f'  {nm}: カーネル {len(sp)} fold [{time.time() - t0:.0f}s]  σ {np.min(sig):.5f}〜{np.max(sig):.5f}、'
        f'学習 fold の非対角の SD {np.min(sd_off):.4f}〜{np.max(sd_off):.4f}')
    if max(sd_off) < 1e-6:
        raise SystemExit(f'{nm}: カーネルがほぼ定数(非対角の SD < 1e-6)。止めて記録する')
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(_fold)(K, tr, te, Yall) for K, (r, f, tr, te) in zip(Ks, sp))
    S = np.full((1, s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for k, ((r, f, tr, te), (dec, nsv)) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'n_sv_mean': np.mean([x[1] for x in res]), 'sigma_mean': np.mean(sig), 'kernel_offdiag_sd_mean': np.mean(sd_off),
           'fold_auc_sd': np.nanstd(A[:, 0]), 'alpha_at_max': np.nan}
    log(f'  {nm}: 全体 AUC {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  サポートベクター 平均 {row["n_sv_mean"]:.1f} / '
        f'{len(sp[0][2])}  [{time.time() - t0:.0f}s]')
    out = {'S': S, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def _ext_fold(X, y, tr, te):
    from sklearn.svm import SVC
    K, s = kernel_for_fold(X, tr)
    clf = SVC(kernel='precomputed', C=C_SVM).fit(K[np.ix_(tr, tr)], y[tr])
    return clf.decision_function(K[np.ix_(te, tr)])


def evaluate(log, out_dir, P, n_boot, do_ext):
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
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([118, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    res_all = {}
    for k in INPUTS:
        log(f'\n[GAK_{k}]')
        res_all[f'GAK_{k}'] = run_config(f'GAK_{k}', load_X(k), meta, sp, PI, log, out_dir, a39, s6, s13)

    ref = a39.load_ref(list(range(10)))
    res_all['NP'] = ref
    nref = ref['S'].shape[0]
    res_b = {k: ({'S': np.repeat(v['S'], nref, axis=0), 'seed': v['seed']} if k != 'NP' else v) for k, v in res_all.items()}
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in [f'GAK_{k}' for k in INPUTS] + ['NP']:
        a = np.mean([x['all_auc'] for x in res_all[nm]['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in res_all[nm]['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm != 'NP':
            null = res_all[nm]['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_sv_mean': res_all[nm]['seed'][0]['n_sv_mean'], 'sigma_mean': res_all[nm]['seed'][0]['sigma_mean'],
                      'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), res_all[nm]['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pairs = [(f'GAK_{k}', 'NP') for k in INPUTS]
    dd, boot = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({k: res_all[k]['S'].mean(axis=(0, 1)) for k in res_all})
    mt = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A093', 'scores_MT_NP.npy')
    if os.path.exists(mt):
        Sm['MT_NP'] = np.load(mt).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())

    if not do_ext:
        return
    # 拡張の評価(記述、置換なし)
    from joblib import Parallel, delayed
    X225 = np.load(os.path.join(D92, 'NP_X225.npy')).astype(float)[:, 0, :]
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(m) == 225 and np.array_equal(m.field_id.values[:120], meta.field_id.values)
    assert np.array_equal(X225[:120], load_X('NP'))
    y2, src = m.y.values, m.src.values
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    t0 = time.time()
    out = Parallel(n_jobs=4)(delayed(_ext_fold)(X225, y2, tr, te) for r, f, tr, te in sp2)
    a_all, a_m, a_h = [], [], []
    for (r, f, tr, te), dec in zip(sp2, out):
        a_all.append(a39.auc_or_nan(y2[te], dec))
        for sub, lst in [('main120', a_m), ('hold105', a_h)]:
            kk = src[te] == sub
            lst.append(a39.auc_or_nan(y2[te][kk], dec[kk]) if kk.sum() > 1 else np.nan)
    ext = pd.DataFrame([{'config': 'GAK_NP_ext', 'auc_ext_all': np.nanmean(a_all), 'auc_ext_main120': np.nanmean(a_m),
                         'auc_ext_hold105': np.nanmean(a_h)}])
    ext.to_csv(os.path.join(out_dir, 'ext.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[拡張の評価 GAK_NP_ext(225件、記述、置換なし。比べる相手 NP_ext 0.557)] [{time.time() - t0:.0f}s]\n'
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
    log(f'A096({args.part})  設定は plan_queue.md の Q-118')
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
