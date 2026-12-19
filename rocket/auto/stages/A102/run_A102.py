"""
A102(AEXP-102): tsfresh の NP の特徴を内側の CV で少数に絞る器(Q-123、探索(事後)、計算の前に plan_queue.md に記入)。

  特徴量    A097 で作った tsfresh の NP の特徴量(auto/data/A097/Z_NP.npy、777列、件ごとにラベルなしで計算済み)
  器        外側の学習 fold の中で、(1) 有限でない値を学習側の列の中央値で埋める(A097 と同じ)、(2) f_classif(ANOVA F、
            定数の列は0)で上位 k 個、(3) StandardScaler → LogisticRegression(L2、C = 1)。
            k ∈ {1, 3, 5, 10, 20, 50} は学習 fold の中だけの内側の CV(StratifiedGroupKFold 4分割、groups = muniCd、
            乱数は外側の (繰り返し, fold) で決める)で、内側のテストの AUC の平均が最大のもの(同点は小さい k)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([123, i]))でも内側の CV・選択を
            全部やり直す(選択込みの帰無)。LR は自作の Newton 法で解き、sklearn の LogisticRegression と照合する
  差        TFS_NP − NP(段階39 の保存スコア)、参考に TFS_NP − TF_NP(A097)を市町村単位のクラスターブートストラップ

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A102/run_A102.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A102/run_A102.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A102/(試運転は trial/)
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
D97 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A097')
O97 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A097')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A102')
K_GRID = [1, 3, 5, 10, 20, 50]
N_INNER = 4
C_LR = 1.0


# ---------------------------------------------------------------- 部品
def impute_stats(Z, idx):
    Ztr = np.where(np.isfinite(Z[idx]), Z[idx], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')        # 全部が有限でない列(0で埋める)の警告。並列の子プロセスでも消す
        med = np.nanmedian(Ztr, axis=0)
    return np.where(np.isfinite(med), med, 0.0)


def fill(Z, med):
    return np.where(np.isfinite(Z), Z, med[None, :])


def f_scores(X, y):
    """sklearn の f_classif と同じ ANOVA F(2群)。定数の列・計算できない列は0"""
    m1, m0 = X[y == 1], X[y == 0]
    n1, n0 = len(m1), len(m0)
    mu, mu1, mu0 = X.mean(0), m1.mean(0), m0.mean(0)
    ssb = n1 * (mu1 - mu) ** 2 + n0 * (mu0 - mu) ** 2
    ssw = ((m1 - mu1) ** 2).sum(0) + ((m0 - mu0) ** 2).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        F = ssb / (ssw / (n1 + n0 - 2))
    return np.where(np.isfinite(F), F, 0.0)


def top_k_order(F):
    """F の大きい順(同点は列の番号の小さい順)"""
    return np.lexsort((np.arange(len(F)), -F))


def scale_fit(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def lr_newton(X, y, C=C_LR, tol=1e-10, max_iter=100):
    """L2 のロジスティック回帰(sklearn の LogisticRegression(C) と同じ目的関数、切片は罰則なし)"""
    n, k = X.shape
    Xt = np.c_[X, np.ones(n)]
    th = np.zeros(k + 1)
    reg = np.r_[np.ones(k), 0.0]
    for _ in range(max_iter):
        z = Xt @ th
        p = 1.0 / (1.0 + np.exp(-z))
        g = C * Xt.T @ (p - y) + reg * th
        H = C * (Xt.T * (p * (1 - p))) @ Xt + np.diag(reg)
        H[-1, -1] += 1e-12
        step = np.linalg.solve(H, g)
        th -= step
        if np.max(np.abs(step)) < tol:
            break
    return th[:k], th[k]


def fit_predict(Z, tr, te, y, k, order=None):
    """学習側 tr で埋め・選択・標準化・LR を当てはめ、te の決定関数を返す"""
    med = impute_stats(Z, tr)
    Xtr, Xte = fill(Z[tr], med), fill(Z[te], med)
    if order is None:
        order = top_k_order(f_scores(Xtr, y[tr]))
    sel = order[:k]
    mu, sd = scale_fit(Xtr[:, sel])
    w, b = lr_newton((Xtr[:, sel] - mu) / sd, y[tr].astype(float))
    return ((Xte[:, sel] - mu) / sd) @ w + b, sel


def auc_fast(yt, d):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(yt, d) if len(np.unique(yt)) == 2 else np.nan


def choose_k(Z, tr, y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed)
    A = np.full((N_INNER, len(K_GRID)), np.nan)
    for j, (itr, ite) in enumerate(sgk.split(np.zeros(len(tr)), y[tr], groups[tr])):
        a, b = tr[itr], tr[ite]
        med = impute_stats(Z, a)
        Xa, Xb = fill(Z[a], med), fill(Z[b], med)
        order = top_k_order(f_scores(Xa, y[a]))
        for q, k in enumerate(K_GRID):
            sel = order[:k]
            mu, sd = scale_fit(Xa[:, sel])
            w, b0 = lr_newton((Xa[:, sel] - mu) / sd, y[a].astype(float))
            A[j, q] = auc_fast(y[b], ((Xb[:, sel] - mu) / sd) @ w + b0)
    m = np.nanmean(A, axis=0)
    return K_GRID[int(np.nanargmax(m))], m          # nanargmax は同点で最初(小さい k)


def fold_job(Z, tr, te, Yall, groups, seed):
    """行0 = 観測、行 1.. = 置換。各行で内側の CV から全部やり直す"""
    m = Yall.shape[0]
    dec = np.full((m, len(te)), np.nan)
    ks = np.zeros(m, dtype=int)
    sel0, inner0 = None, None
    for i in range(m):
        y = Yall[i]
        k, inner = choose_k(Z, tr, y, groups, seed)
        d, sel = fit_predict(Z, tr, te, y, k)
        dec[i], ks[i] = d, k
        if i == 0:
            sel0, inner0 = sel, inner
    return dec, ks, sel0, inner0


def check_sklearn(Z, sp, y, log):
    """自作の Newton 法と f_classif を sklearn と照合(観測のラベル、最初の3 fold・全 k)"""
    from sklearn.feature_selection import f_classif
    from sklearn.linear_model import LogisticRegression
    dev_lr, dev_f = 0.0, 0.0
    for r, f, tr, te in sp[:3]:
        med = impute_stats(Z, tr)
        Xtr, Xte = fill(Z[tr], med), fill(Z[te], med)
        Fm = f_scores(Xtr, y[tr])
        with np.errstate(all='ignore'):
            Fs, _ = f_classif(Xtr, y[tr])
        Fs = np.where(np.isfinite(Fs), Fs, 0.0)
        dev_f = max(dev_f, float(np.max(np.abs(Fm - Fs) / np.maximum(1.0, np.abs(Fs)))))
        for k in K_GRID:
            d, sel = fit_predict(Z, tr, te, y, k)
            mu, sd = scale_fit(Xtr[:, sel])
            clf = LogisticRegression(C=C_LR, tol=1e-12, max_iter=10000).fit((Xtr[:, sel] - mu) / sd, y[tr])
            d2 = clf.decision_function((Xte[:, sel] - mu) / sd)
            dev_lr = max(dev_lr, float(np.max(np.abs(d - d2)) / max(1.0, np.max(np.abs(d2)))))
    log(f'  確認 f_classif との最大相対差 {dev_f:.1e}、LogisticRegression の決定関数との最大相対差 {dev_lr:.1e}')
    if dev_f > 1e-6 or dev_lr > 1e-4:
        raise SystemExit('sklearn と一致しない。止めて報告する')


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
    Z = np.load(os.path.join(D97, 'Z_NP.npy')).astype(np.float64)
    if Z.shape[0] != 120:
        raise SystemExit('Z_NP の行数が120でない。止めて報告する')
    cols = pd.read_csv(os.path.join(D97, 'columns_NP.csv'), encoding='utf-8-sig').iloc[:, 0].tolist()
    assert len(cols) == Z.shape[1]
    log(f'  特徴量 {Z.shape}、有限でない値 {int((~np.isfinite(Z)).sum())} 個、k の候補 {K_GRID}、内側 {N_INNER} 分割')
    y = meta.y.values.astype(int)
    groups = meta.muniCd.to_numpy(dtype=str)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([123, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    check_sklearn(Z, sp, y, log)

    part = os.path.join(out_dir, 'partial_TFS_NP.pkl')
    tag = {'P': P, 'n': 120, 'dim': Z.shape[1], 'K': K_GRID}
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
        res = pickle.load(open(part, 'rb'))['res']
        log('  途中結果を読み込んだ')
    else:
        t0 = time.time()
        res = Parallel(n_jobs=s13.N_JOBS)(
            delayed(fold_job)(Z, tr, te, Yall, groups, 1000 * r + f) for r, f, tr, te in sp)
        log(f'  計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
        pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

    S = np.full((1, s6.N_REPEATS, 120), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for j, ((r, f, tr, te), (dec, ks, sel, inner)) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
        Bc[j] = a39.bacc_rows(dec, Yte)
    auc = np.nanmean(A[:, 0])
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
    p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    k_obs = Counter(int(x[1][0]) for x in res)
    k_null = Counter(int(k) for x in res for k in x[1][1:])
    feat = Counter(int(c) for x in res for c in x[2])
    log(f'\n[TFS_NP] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
    if P:
        log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
    log(f'  選ばれた k(観測、100 fold): {dict(sorted(k_obs.items()))}')
    if P:
        tot = sum(k_null.values())
        log(f'  選ばれた k(置換、割合): ' + ', '.join(f'{k}: {v / tot:.3f}' for k, v in sorted(k_null.items())))
    log('  外側の fold で選ばれた特徴の頻度の上位10(観測、100 fold 中の回数):')
    for c, v in feat.most_common(10):
        log(f'    {v:3d}  {cols[c]}')
    sm = pd.DataFrame([{'config': 'TFS_NP', 'auc': auc, 'bacc': np.nanmean(Bc[:, 0]), 'n_perm': P,
                        'null_mean': np.nanmean(null[:, 1]) if P else np.nan,
                        'auc_null_q95': np.nanquantile(null[:, 1], .95) if P else np.nan,
                        'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05}])
    np.save(os.path.join(out_dir, 'scores_TFS_NP.npy'), S)
    np.save(os.path.join(out_dir, 'null_TFS_NP.npy'), null)
    pd.DataFrame({'k': list(k_obs.keys()), 'n_fold': list(k_obs.values())}).sort_values('k').to_csv(
        os.path.join(out_dir, 'k_observed.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'feature': cols[c], 'n_fold': v} for c, v in feat.most_common()]).to_csv(
        os.path.join(out_dir, 'selected_features.csv'), index=False, encoding='utf-8-sig')
    inner = np.array([x[3] for x in res])
    log('  内側の AUC の平均(観測、100 fold の平均): ' + ', '.join(f'k={k}: {v:.3f}' for k, v in zip(K_GRID, np.nanmean(inner, 0))))

    # 差
    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S97 = np.load(os.path.join(O97, 'scores_TF_NP.npy'))
    a97 = float(pd.read_csv(os.path.join(O97, 'summary.csv'), encoding='utf-8-sig').set_index('config').loc['TF_NP', 'auc'])
    res_b = {'NP': ref, 'TFS_NP': {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]},
             'TF_NP': {'S': np.repeat(S97, nref, axis=0), 'seed': [{'all_auc': a97}]}}
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(res_b['TFS_NP']['S'], meta, sp)
    sm['W_pooled'] = (C * same).sum() / (Nn * same).sum()
    sm['B_pooled'] = (C * between).sum() / (Nn * between).sum()
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('TFS_NP', 'NP'), ('TFS_NP', 'TF_NP')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({'TFS_NP': S.mean(axis=(0, 1)), 'NP': ref['S'].mean(axis=(0, 1)), 'TF_NP': S97.mean(axis=(0, 1))})
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy')]:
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
    log(f'A102({args.part})  設定は plan_queue.md の Q-123(探索(事後))')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
