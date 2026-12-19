"""
A107(AEXP-107): 生成モデル型の分類 — クラスごとの隠れマルコフモデル(HMM)の対数尤度比(Q-128、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。外側の学習 fold の全ての値の SD で割る
  モデル    1次元のガウス出力の HMM、状態数 K = 3。初期分布・遷移・平均・分散を Baum–Welch(自作の numpy、系列をまとめてベクトル化)
            学習 fold の多収の件だけ・低収の件だけで1つずつ当てはめる。初期値は決定的(平均 = 全件の平均 + SD × (−1, 0, +1))
            遷移・初期分布に疑似カウント 0.1、分散の下限 0.01、最大200回、増加 < 1e-6 × 件数 × 日数 で停止
  スコア    対数尤度(多収のモデル)− 対数尤度(低収のモデル)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([128, i]))。置換でも当てはめ直す
  差        HMM_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A107/run_A107.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A107/run_A107.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A107/(試運転は trial/)
"""
import argparse
import itertools
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A107')
K = 3
PSEUDO = 0.1
VAR_FLOOR = 0.01
MAX_ITER = 200
TOL = 1e-6
CONFIGS = [('HMM_NP', os.path.join(D39, 'NP_X.npy')), ('HMM_D', os.path.join(D41, 'D_full_X.npy'))]
LOG2PI = np.log(2 * np.pi)


# ---------------------------------------------------------------- HMM
def emis(X, mu, var):
    """B[n, t, k] = N(x_nt; mu_k, var_k) / exp(m[n, t])(桁落ちを避けるため各 (n, t) の最大の対数で割る)と m"""
    lb = -0.5 * (LOG2PI + np.log(var) + (X[:, :, None] - mu) ** 2 / var)
    m = lb.max(2)
    return np.exp(lb - m[:, :, None]), m


def forward(X, pi, A, mu, var):
    """スケーリングつきの前向き。返り値: 件ごとの対数尤度 (n,)、alpha (n, T, K)、c (n, T)、B(割った値)"""
    B, msh = emis(X, mu, var)
    n, T = X.shape
    al = np.empty((n, T, K))
    c = np.empty((n, T))
    a = pi * B[:, 0]
    c[:, 0] = a.sum(1)
    al[:, 0] = a / c[:, 0, None]
    for t in range(1, T):
        a = (al[:, t - 1] @ A) * B[:, t]
        c[:, t] = a.sum(1)
        al[:, t] = a / c[:, t, None]
    return np.log(c).sum(1) + msh.sum(1), al, c, B


def log_prior(pi, A):
    return PSEUDO * (np.log(pi).sum() + np.log(A).sum())


def init_params(Xall):
    m, s = Xall.mean(), Xall.std()
    mu = m + s * np.array([-1.0, 0.0, 1.0])
    var = np.full(K, max(Xall.var(), VAR_FLOOR))
    A = np.full((K, K), 0.1)
    np.fill_diagonal(A, 0.8)
    pi = np.full(K, 1.0 / K)
    return pi, A, mu, var


def fit_hmm(X, init, trace=False):
    """Baum–Welch(疑似カウントつきの MAP)。返り値: パラメータ、反復回数、目的関数の列"""
    pi, A, mu, var = (v.copy() for v in init)
    n, T = X.shape
    hist = []
    prev = -np.inf
    for it in range(MAX_ITER):
        ll, al, c, B = forward(X, pi, A, mu, var)
        obj = ll.sum() + log_prior(pi, A)
        hist.append(obj)
        if obj - prev < TOL * n * T:
            break
        prev = obj
        be = np.empty((n, T, K))
        be[:, -1] = 1.0
        for t in range(T - 2, -1, -1):
            be[:, t] = ((B[:, t + 1] * be[:, t + 1]) @ A.T) / c[:, t + 1, None]
        gam = al * be                                      # (n, T, K)、各 (n, t) で和1
        xi = np.zeros((K, K))
        for t in range(1, T):
            xi += np.einsum('ni,ij,nj->ij', al[:, t - 1], A, B[:, t] * be[:, t] / c[:, t, None])
        pi = gam[:, 0].sum(0) + PSEUDO
        pi = pi / pi.sum()
        A = xi + PSEUDO
        A = A / A.sum(1, keepdims=True)
        w = gam.reshape(-1, K)
        x = X.reshape(-1)
        sw = w.sum(0)
        mu = (w * x[:, None]).sum(0) / np.maximum(sw, 1e-12)
        var = (w * (x[:, None] - mu) ** 2).sum(0) / np.maximum(sw, 1e-12)
        var = np.maximum(var, VAR_FLOOR)
    return (pi, A, mu, var), len(hist), np.array(hist)


def score(Xte, m1, m0):
    return forward(Xte, *m1)[0] - forward(Xte, *m0)[0]


def check_bruteforce(log):
    """T = 5・K = 3 で前向きの対数尤度を全経路の総当たりと比べる"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 5))
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K), size=K)
    mu = rng.normal(size=K)
    var = rng.uniform(0.3, 2.0, size=K)
    ll, *_ = forward(X, pi, A, mu, var)
    Bs, msh = emis(X, mu, var)
    B = Bs * np.exp(msh)[:, :, None]
    dev = 0.0
    for i in range(X.shape[0]):
        tot = 0.0
        for path in itertools.product(range(K), repeat=X.shape[1]):
            p = pi[path[0]] * B[i, 0, path[0]]
            for t in range(1, X.shape[1]):
                p *= A[path[t - 1], path[t]] * B[i, t, path[t]]
            tot += p
        dev = max(dev, abs(np.log(tot) - ll[i]) / abs(np.log(tot)))
    log(f'  確認 (a) 前向きの対数尤度と全経路の総当たりの最大相対差 {dev:.1e}')
    if dev > 1e-10:
        raise SystemExit('前向きの計算が総当たりと一致しない。止めて報告する')


def check_monotone(X, sp, y, log, nm):
    """確認 (b): EM の目的関数が反復で下がらない(最初の5 fold の両クラス)"""
    worst = 0.0
    for r, f, tr, te in sp[:5]:
        Xs = X / X[tr].std()
        init = init_params(Xs[tr])
        for cl in (0, 1):
            Xc = Xs[tr][y[tr] == cl]
            _, _, h = fit_hmm(Xc, init)
            d = np.diff(h)
            worst = min(worst, d.min() / (Xc.size) if len(d) else 0.0)
    log(f'  確認 (b) [{nm}] EM の目的関数の1反復の最小の変化(件数 × 日数あたり) {worst:.2e}')
    if worst < -1e-6:
        raise SystemExit('EM の目的関数が下がった。止めて報告する')


def fold_job(X, tr, te, Yall):
    """行0 = 観測、行 1.. = 置換。各行で両クラスの HMM を当てはめ直す"""
    Xs = X / X[tr].std()
    init = init_params(Xs[tr])
    m = Yall.shape[0]
    dec = np.full((m, len(te)), np.nan)
    iters = np.zeros((m, 2), dtype=int)
    for i in range(m):
        y = Yall[i]
        m0, i0, _ = fit_hmm(Xs[tr][y[tr] == 0], init)
        m1, i1, _ = fit_hmm(Xs[tr][y[tr] == 1], init)
        dec[i] = score(Xs[te], m1, m0)
        iters[i] = (i0, i1)
    return dec, iters


def describe_params(prm, label):
    pi, A, mu, var = prm
    w, v = np.linalg.eig(A.T)
    st = np.real(v[:, np.argmin(np.abs(w - 1))])
    st = st / st.sum()
    o = np.argsort(mu)
    rows = []
    for k in o:
        rows.append({'model': label, 'state_mean': mu[k], 'state_sd': np.sqrt(var[k]), 'stationary': st[k],
                     **{f'to_state{j}': A[k, o[j]] for j in range(K)}})
    return rows


# ---------------------------------------------------------------- 評価
def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27

    check_bruteforce(log)
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same_order = (len(m41) == 120 and np.array_equal(m41.field_id.values, meta.field_id.values)
                  and np.array_equal(m41.year.values, meta.year.values) and np.array_equal(m41.y.values, meta.y.values))
    log(f'  確認 (c) 段階41 の meta の順が段階39 と同じ: {same_order}')
    if not same_order:
        raise SystemExit('段階41 の meta の順が違う。止めて報告する')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([128, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {'NP': ref}
    rows, prm_rows = [], []
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1))})

    for nm, path in CONFIGS:
        X = np.load(path).astype(np.float64)
        X = X.reshape(X.shape[0], -1)
        if X.shape != (120, 59) or not np.isfinite(X).all():
            raise SystemExit(f'{nm} の形が (120, 59) でないか有限でない値がある: {X.shape}。止めて報告する')
        log(f'\n[{nm}] 入力 {X.shape}、0 の割合 {np.mean(X == 0):.3f}、K = {K}、疑似カウント {PSEUDO}、分散の下限 {VAR_FLOOR}')
        check_monotone(X, sp, y, log, nm)

        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        tag = {'P': P, 'n': 120, 'K': K, 'pseudo': PSEUDO, 'floor': VAR_FLOOR, 'max_iter': MAX_ITER, 'tol': TOL}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            res = pickle.load(open(part, 'rb'))['res']
            log('  途中結果を読み込んだ')
        else:
            t0 = time.time()
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(X, tr, te, Yall) for r, f, tr, te in sp)
            log(f'  計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
            pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

        S = np.full((1, s6.N_REPEATS, 120), np.nan)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for j, ((r, f, tr, te), (dec, iters)) in enumerate(zip(sp, res)):
            S[0, r, te] = dec[0]
            Yte = Yall[:, te]
            A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
            Bc[j] = a39.bacc_rows(dec, Yte)
        auc = np.nanmean(A[:, 0])
        null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
        p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        it_obs = np.array([x[1][0] for x in res])
        it_all = np.concatenate([x[1].reshape(-1) for x in res])
        log(f'  全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
        if P:
            log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        log(f'  EM の反復回数(観測): 中央値 {np.median(it_obs):.0f}、範囲 {it_obs.min()}〜{it_obs.max()}、上限 {MAX_ITER} に達した割合 '
            f'{np.mean(it_obs >= MAX_ITER):.3f}(置換込み {np.mean(it_all >= MAX_ITER):.3f})')

        # 全120件でのクラスごとのパラメータ(記述)
        Xs = X / X.std()
        init = init_params(Xs)
        for cl, lab in ((1, '多収'), (0, '低収')):
            prm, nit, _ = fit_hmm(Xs[y == cl], init)
            prm_rows += [{'config': nm, **r_, 'iters': nit} for r_ in describe_params(prm, lab)]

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
                     'em_iter_median': float(np.median(it_obs)), 'em_hit_max': float(np.mean(it_all >= MAX_ITER))})
        Sm[nm] = S.mean(axis=(0, 1))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    pr = pd.DataFrame(prm_rows)
    pr.to_csv(os.path.join(out_dir, 'hmm_params_all120.csv'), index=False, encoding='utf-8-sig')
    log('\n[全120件のクラスごとの HMM(尺度をそろえた単位、状態は平均の小さい順、to_state は遷移確率)]\n' + pr.round(3).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('HMM_NP', 'NP'), ('HMM_D', 'NP'), ('HMM_NP', 'HMM_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('CNN_NP', 'A104/scores_CNN_NP.npy')]:
        pth = os.path.join(ROCKET_DIR, 'auto', 'outputs', fpath)
        if os.path.exists(pth):
            Sm[nm] = np.load(pth).mean(axis=(0, 1))
    cs = Sm.corr(method='spearman')
    cs.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + cs.round(3).to_string())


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
    log(f'A107({args.part})  設定は plan_queue.md の Q-128')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
