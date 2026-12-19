"""
A105(AEXP-105): 関数データの回帰(滑らかな係数関数のロジスティック回帰)(Q-126、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。外側の学習 fold の全ての値の SD で割る
  モデル    スコア = b + Σ_t x(t) β(t) / T、β(t) = Σ_k c_k φ_k(t)(3次 B スプライン K = 15、等間隔の節点)
            罰則つきロジスティック回帰: 損失の和 + (λ/2) cᵀ D2ᵀD2 c + (RIDGE/2)‖c‖²(切片は罰則なし)。自作の Newton 法
  λ の選択  λ ∈ logspace(−2, 4, 13) を学習 fold の中だけの内側の CV(StratifiedGroupKFold 4分割、groups = muniCd)の
            内側のテストの AUC の平均で選ぶ(同点は大きい λ)。置換でも内側の CV から全部やり直す
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([126, i]))
  差        FLR_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)
  記述      全120件で λ を内側の CV で選んで当てはめた β(t)、外側100 fold の β(t) の平均 ± SD、W1・W2・W3 の |β| の割合

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A105/run_A105.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A105/run_A105.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A105/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A105')
K_BASIS = 15
DEGREE = 3
LAMBDAS = np.logspace(-2, 4, 13)
RIDGE = 1e-3
N_INNER = 4
CONFIGS = [('FLR_NP', os.path.join(D39, 'NP_X.npy')), ('FLR_D', os.path.join(D41, 'D_full_X.npy'))]


# ---------------------------------------------------------------- 部品
def bspline_basis(T, K=K_BASIS, k=DEGREE):
    """t = 0..T-1 の上の3次 B スプライン K 個(端の節点を k+1 重にした等間隔の節点)。(T, K)"""
    from scipy.interpolate import BSpline
    n_inner = K - k + 1
    inner = np.linspace(0, T - 1, n_inner)
    knots = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
    t = np.arange(T, dtype=float)
    Phi = np.zeros((T, K))
    for j in range(K):
        c = np.zeros(K)
        c[j] = 1.0
        Phi[:, j] = BSpline(knots, c, k, extrapolate=False)(t)
    Phi = np.nan_to_num(Phi)
    Phi[-1] = 0.0
    Phi[-1, -1] = 1.0           # 右端の点(extrapolate=False で区間外扱いになる)は最後の基底が1
    return Phi


def penalty(K=K_BASIS):
    D2 = np.diff(np.eye(K), n=2, axis=0)
    return D2.T @ D2


def lr_newton(X, y, Pm, tol=1e-10, max_iter=200):
    """損失の和 + ½ cᵀ Pm c(切片は罰則なし)を Newton 法で最小化"""
    n, k = X.shape
    Xt = np.c_[X, np.ones(n)]
    th = np.zeros(k + 1)
    R = np.zeros((k + 1, k + 1))
    R[:k, :k] = Pm
    for _ in range(max_iter):
        z = Xt @ th
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xt.T @ (p - y) + R @ th
        H = (Xt.T * (p * (1 - p))) @ Xt + R
        H[-1, -1] += 1e-12
        step = np.linalg.solve(H, g)
        th -= step
        if np.max(np.abs(step)) < tol:
            break
    return th[:k], th[k]


def feats(X, Phi, tr):
    """X (n, T) を学習側 tr の全体の SD で割り、基底に射影した特徴 (n, K)"""
    sd = X[tr].std()
    sd = sd if sd > 0 else 1.0
    return (X / sd) @ Phi / X.shape[1]


def auc_fast(yt, d):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(yt, d) if len(np.unique(yt)) == 2 else np.nan


def choose_lambda(X, Phi, P2, tr, y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed)
    A = np.full((N_INNER, len(LAMBDAS)), np.nan)
    I = np.eye(P2.shape[0])
    for j, (itr, ite) in enumerate(sgk.split(np.zeros(len(tr)), y[tr], groups[tr])):
        a, b = tr[itr], tr[ite]
        Z = feats(X, Phi, a)
        for q, lam in enumerate(LAMBDAS):
            w, b0 = lr_newton(Z[a], y[a].astype(float), lam * P2 + RIDGE * I)
            A[j, q] = auc_fast(y[b], Z[b] @ w + b0)
    m = np.nanmean(A, axis=0)
    q = len(LAMBDAS) - 1 - int(np.nanargmax(m[::-1]))   # 同点は大きい λ
    return q, m


def fit_predict(X, Phi, P2, tr, te, y, lam):
    Z = feats(X, Phi, tr)
    w, b0 = lr_newton(Z[tr], y[tr].astype(float), lam * P2 + RIDGE * np.eye(P2.shape[0]))
    return Z[te] @ w + b0, w


def fold_job(X, Phi, P2, tr, te, Yall, groups, seed):
    """行0 = 観測、行 1.. = 置換。各行で内側の CV から全部やり直す"""
    m = Yall.shape[0]
    dec = np.full((m, len(te)), np.nan)
    qs = np.zeros(m, dtype=int)
    w0, inner0 = None, None
    for i in range(m):
        y = Yall[i]
        q, inner = choose_lambda(X, Phi, P2, tr, y, groups, seed)
        d, w = fit_predict(X, Phi, P2, tr, te, y, LAMBDAS[q])
        dec[i], qs[i] = d, q
        if i == 0:
            w0, inner0 = w, inner
    return dec, qs, w0, inner0


def check_sklearn(X, Phi, sp, y, log):
    """P = C⁻¹ × 単位行列のとき自作の Newton 法が sklearn の LogisticRegression(C) と一致するか"""
    from sklearn.linear_model import LogisticRegression
    dev = 0.0
    for r, f, tr, te in sp[:3]:
        Z = feats(X, Phi, tr)
        for C in [0.1, 1.0, 10.0]:
            w, b0 = lr_newton(Z[tr], y[tr].astype(float), np.eye(Z.shape[1]) / C)
            clf = LogisticRegression(C=C, tol=1e-12, max_iter=20000).fit(Z[tr], y[tr])
            d1, d2 = Z[te] @ w + b0, clf.decision_function(Z[te])
            dev = max(dev, float(np.max(np.abs(d1 - d2)) / max(1.0, np.max(np.abs(d2)))))
    log(f'  確認 LogisticRegression の決定関数との最大相対差 {dev:.1e}')
    if dev > 1e-4:
        raise SystemExit('sklearn と一致しない。止めて報告する')


def beta_curve(w, Phi):
    return Phi @ w


# ---------------------------------------------------------------- 評価
def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same_order = (len(m41) == 120 and np.array_equal(m41.field_id.values, meta.field_id.values)
                  and np.array_equal(m41.year.values, meta.year.values) and np.array_equal(m41.y.values, meta.y.values))
    log(f'  確認 段階41 の meta の順が段階39 と同じ: {same_order}')
    if not same_order:
        raise SystemExit('段階41 の meta の順が違う。止めて報告する')
    y = meta.y.values.astype(int)
    groups = meta.muniCd.to_numpy(dtype=str)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([126, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    P2 = penalty()
    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {'NP': ref}
    rows = []
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1))})
    W1, W2, W3 = np.arange(0, 14), np.arange(14, 34), np.arange(34, 59)   # t = 1〜14, 15〜34, 35〜59(0始まりの添字)

    for nm, path in CONFIGS:
        X = np.load(path).astype(np.float64)
        X = X.reshape(X.shape[0], -1)
        if X.shape != (120, 59):
            raise SystemExit(f'{nm} の形が (120, 59) でない: {X.shape}。止めて報告する')
        Phi = bspline_basis(X.shape[1])
        log(f'\n[{nm}] 入力 {X.shape}、有限でない値 {int((~np.isfinite(X)).sum())}、基底 {Phi.shape}(行和の範囲 '
            f'{Phi.sum(1).min():.6f}〜{Phi.sum(1).max():.6f})、λ の候補 {len(LAMBDAS)} 個')
        check_sklearn(X, Phi, sp, y, log)

        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        tag = {'P': P, 'n': 120, 'K': K_BASIS, 'L': list(LAMBDAS), 'ridge': RIDGE}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            res = pickle.load(open(part, 'rb'))['res']
            log('  途中結果を読み込んだ')
        else:
            t0 = time.time()
            res = Parallel(n_jobs=s13.N_JOBS)(
                delayed(fold_job)(X, Phi, P2, tr, te, Yall, groups, 1000 * r + f) for r, f, tr, te in sp)
            log(f'  計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
            pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

        S = np.full((1, s6.N_REPEATS, 120), np.nan)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for j, ((r, f, tr, te), (dec, qs, w0, inner)) in enumerate(zip(sp, res)):
            S[0, r, te] = dec[0]
            Yte = Yall[:, te]
            A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
            Bc[j] = a39.bacc_rows(dec, Yte)
        auc = np.nanmean(A[:, 0])
        null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
        p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        q_obs = Counter(int(x[1][0]) for x in res)
        q_null = Counter(int(q) for x in res for q in x[1][1:])
        log(f'  全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
        if P:
            log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        log('  選ばれた λ(観測、100 fold): ' + ', '.join(f'{LAMBDAS[q]:.3g}: {v}' for q, v in sorted(q_obs.items())))
        if P:
            tot = sum(q_null.values())
            log('  選ばれた λ(置換、割合): ' + ', '.join(f'{LAMBDAS[q]:.3g}: {v / tot:.3f}' for q, v in sorted(q_null.items())))
        inner = np.array([x[3] for x in res])
        log('  内側の AUC の平均(観測、100 fold の平均): ' + ', '.join(f'{lam:.3g}: {v:.3f}' for lam, v in zip(LAMBDAS, np.nanmean(inner, 0))))

        # β(t) の記述
        B_fold = np.array([beta_curve(x[2], Phi) for x in res])
        qa, inner_all = choose_lambda(X, Phi, P2, np.arange(120), y, groups, 126)
        _, w_all = fit_predict(X, Phi, P2, np.arange(120), np.arange(120), y, LAMBDAS[qa])
        b_all = beta_curve(w_all, Phi)
        ab = np.abs(b_all)
        share = [ab[W].sum() / ab.sum() for W in (W1, W2, W3)]
        log(f'  β(t)(全120件、λ = {LAMBDAS[qa]:.3g}): |β| の割合 W1 {share[0]:.3f} / W2 {share[1]:.3f} / W3 {share[2]:.3f}'
            f'(日数の割合 {14/59:.3f} / {20/59:.3f} / {25/59:.3f})')
        log('  β(t) 5日ごと(全120件 / 外側 fold の平均 ± SD): ' + '; '.join(
            f't{t + 1}: {b_all[t]:+.2f} / {B_fold[:, t].mean():+.2f}±{B_fold[:, t].std():.2f}' for t in range(0, 59, 5)))
        pd.DataFrame({'t': np.arange(1, 60), 'beta_all': b_all, 'beta_fold_mean': B_fold.mean(0),
                      'beta_fold_sd': B_fold.std(0)}).to_csv(os.path.join(out_dir, f'beta_{nm}.csv'), index=False, encoding='utf-8-sig')

        np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
        res_b[nm] = {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]}
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        rows.append({'config': nm, 'auc': auc, 'bacc': np.nanmean(Bc[:, 0]), 'n_perm': P,
                     'null_mean': np.nanmean(null[:, 1]) if P else np.nan,
                     'auc_null_q95': np.nanquantile(null[:, 1], .95) if P else np.nan,
                     'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'W_pooled': (C * same).sum() / (Nn * same).sum(),
                     'B_pooled': (C * between).sum() / (Nn * between).sum(),
                     'lambda_all': LAMBDAS[qa], 'share_W1': share[0], 'share_W2': share[1], 'share_W3': share[2]})
        Sm[nm] = S.mean(axis=(0, 1))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('FLR_NP', 'NP'), ('FLR_D', 'NP'), ('FLR_NP', 'FLR_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('CNN_NP', 'A104/scores_CNN_NP.npy')]:
        pth = os.path.join(ROCKET_DIR, 'auto', 'outputs', fpath)
        if os.path.exists(pth):
            Sm[nm] = np.load(pth).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())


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
    log(f'A105({args.part})  設定は plan_queue.md の Q-126')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
