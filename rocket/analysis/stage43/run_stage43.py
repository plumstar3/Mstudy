"""
段階43: 分類器パネル — 帰納バイアスの異なる手法で同じ入力を比べる(EXP-052、D-023、探索)。

入力 4つ(R・D・N は段階41の full、NP は段階40の NP_full、各 120 × 59)を、系統の違う分類器
(基準・大域特徴・区間・シェイプレット・辞書・畳み込み・距離)で、段階39〜42と同じ分割・置換で評価する。
参照は sktime 1.2.0 の MiniRocket の保存済みの結果(新しく計算しない)。

2つの環境を使う:
  venv_rocket: --part export(入力・分割・置換・参照の書き出し)、--part post(参照との差のブートストラップと図)
  venv_aeon  : --part trial(所要時間の見積もり)、--part main(本番)、--part interp(QUANT の区間重要度・RDST の形)

実行(リポジトリのルートから):
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage43\\run_stage43.py --part export
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage43\\run_stage43.py --part trial
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage43\\run_stage43.py --part main
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage43\\run_stage43.py --part interp
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage43\\run_stage43.py --part post
出力: rocket/outputs/stage43/、書き出し: rocket/data/processed/stage43/
"""
import os

for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, ROCKET_DIR)
DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
OUT_MAIN = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
INPUTS = ['R', 'D', 'N', 'NP']
INAME = {'R': '生の値 R = θ', 'D': '一階差分 D = Δθ', 'N': '減少方向のみ N = min(Δθ, 0)', 'NP': '雨の直後の減少 NP(N_post)'}
N_JOBS = 20
SEEDS_MAIN = [0, 1, 2]
P_FULL = 200
BUDGET_H = 16.0
WIN = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}

# 手法: key → (系統, 表示名, 乱数を使うか, 計算の種類, スコアの種類, 内部の正規化)
#   計算の種類: const / lr / cached(変換はラベルを使わないので fold ごとに1回、分類器だけ置換ごとに学習し直す)
#               refit(変換がラベルを使う、または分けられないので、置換ごとに全体を学習し直す)/ dist(距離行列を1回)
METHODS = {
    'dummy': ('基準', 'DummyClassifier(prior)', False, 'const', 'predict_proba(定数)', 'なし'),
    'sumlr': ('基準', '要約7個 + LogisticRegression', False, 'lr', 'decision_function', '特徴量の StandardScaler'),
    'catch22': ('大域特徴', 'Catch22Classifier', True, 'cached', 'predict_proba(RandomForest)',
                'catch22 の外れ値の2特徴の計算だけ系列を z 正規化(outlier_norm=True)。catch24 で系列の平均・SD も入る'),
    'quant': ('区間', 'QUANTClassifier', True, 'cached', 'predict_proba(ExtraTrees)',
              'なし(区間の分位点。奇数番目の分位点は区間の平均を引く)'),
    'drcif': ('区間', 'DrCIFClassifier', True, 'refit', 'predict_proba(木の投票)', 'なし(区間の要約統計・catch22)'),
    'rdst': ('シェイプレット', 'RDSTClassifier', True, 'refit', 'decision_function(内部の Ridge)',
             'シェイプレットごとに確率0.8で部分系列を z 正規化(proba_normalization=0.8)。特徴量は StandardScaler'),
    'weasel2': ('辞書', 'WEASEL_V2', True, 'refit', 'decision_function(内部の Ridge)',
                'SFA の記号化(窓の平均除去なし norm_options=False、一階差分も使う)'),
    'minirocket': ('畳み込み', 'MiniRocket(aeon 版、参照と同じ構成)', True, 'cached', 'decision_function(Ridge)',
                   'なし(特徴量の StandardScaler(with_mean=False))'),
    'mrhydra': ('畳み込み', 'MultiRocketHydraClassifier', True, 'cached', 'decision_function(内部の Ridge)',
                'なし(MultiRocket は一階差分も使う。特徴量は StandardScaler・Hydra は SparseScaler)'),
    'knn_euc': ('距離', '1-NN(ユークリッド)', False, 'dist', '距離の差(低収まで − 多収まで)', 'なし'),
    'knn_dtw': ('距離', '1-NN(DTW、窓 0.1)', False, 'dist', '距離の差(低収まで − 多収まで)', 'なし'),
}
PANEL = [m for m in METHODS if m != 'dummy']   # 比較の数に数える10手法


def open_log(path, append=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, 'a' if append else 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()
    return log, fh


# ====================================================================== venv_rocket: 書き出し
def part_export(log):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
    import pickle
    import run_stage41 as s41
    from src.evaluation import make_splits, permute_within
    s40, s38, s13, s6 = s41.s40, s41.s38, s41.s13, s41.s6
    s27 = s38.s27
    log('\n==== export(venv_rocket): 入力・分割・置換・参照の書き出し ====')
    os.makedirs(DATA, exist_ok=True)
    D41, D40, O41, O39 = s41.NEW_DATA, s40.NEW_DATA, s41.OUT_MAIN, s40.O39
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40)
    y = meta.y.values.astype(int)
    src = {'R': os.path.join(D41, 'R_full_X.npy'), 'D': os.path.join(D41, 'D_full_X.npy'),
           'N': os.path.join(D41, 'N_full_X.npy'), 'NP': os.path.join(D40, 'NP_full_X.npy')}
    for k, p in src.items():
        X = np.load(p)
        assert X.shape == (120, 1, 59) and np.isfinite(X).all()
        np.save(os.path.join(DATA, f'X_{k}.npy'), X[:, 0, :])
        log(f'  X_{k}.npy ← {os.path.relpath(p, ROCKET_DIR)}  {X[:, 0, :].shape}')
    cols = ['field_id', 'year', 'muniCd', 'muniyear', 'y', 'flower_source']
    meta[cols].to_csv(os.path.join(DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    log(f'  meta.csv({len(meta)} 件、多収 {int(y.sum())} / 低収 {int((1 - y).sum())}、列 {cols})')
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '120件')
    tm = np.zeros((len(sp), len(y)), bool)
    for j, (r, f, tr, te) in enumerate(sp):
        tm[j, te] = True
        assert np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(y)))
    np.savez(os.path.join(DATA, 'splits.npz'), test_mask=tm, repeat=np.array([s[0] for s in sp]),
             fold=np.array([s[1] for s in sp]))
    log(f'  splits.npz: test_mask {tm.shape}(make_splits(y, muniCd, 5, 20, 0)、学習 = テスト以外)、各件は各繰り返しでちょうど1回テスト: '
        f'{bool((tm.reshape(20, 5, -1).sum(1) == 1).all())}')
    Ym = s13.perm_sets(s27.KEY, meta, 1000)[0].astype(int)
    my = meta.muniyear.to_numpy(dtype=str)
    ok_same = all(np.array_equal(Ym[i], permute_within(y, my, np.random.default_rng([0, i]))) for i in range(5))
    ok_cnt = all((pd.Series(Ym[i]).groupby(my).sum().values == pd.Series(y).groupby(my).sum().values).all() for i in range(1000))
    np.save(os.path.join(DATA, 'perms.npy'), Ym)
    log(f'  perms.npy: {Ym.shape}(段階41と同じ s13.perm_sets、default_rng([0, i])、市町村×年の中で並べ替え)。'
        f'最初の5回が permute_within と一致 {ok_same}、全1000回で市町村×年ごとの多収の数が保たれる {ok_cnt}')
    assert ok_same and ok_cnt
    # ---- 確認: 書き出した分割・置換で段階41の D_full の帰無分布の最初の5回が再現するか(sktime の MiniRocket、乱数0〜9)
    chk = os.path.join(OUT_MAIN, 'export_check')
    os.makedirs(chk, exist_ok=True)
    s6.N_JOBS = s13.N_JOBS
    s27.OUT_DIR = chk
    sp2 = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in
           zip(np.load(os.path.join(DATA, 'splits.npz'))['repeat'], np.load(os.path.join(DATA, 'splits.npz'))['fold'], tm)]
    assert all(np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) for a, b in zip(sp, sp2))
    out = s27.run_input('D_full', np.load(src['D']), meta, sp2, list(range(10)), 5, log)
    ref_null = np.load(os.path.join(O41, 'null_D_full.npy'))
    my_null = np.load(os.path.join(chk, 'null_D_full.npy'))
    ok_null = np.allclose(my_null[:5], ref_null[:5], rtol=0, atol=1e-12)
    ps41 = pd.read_csv(os.path.join(O41, 'per_seed.csv'), encoding='utf-8-sig')
    o = ps41[ps41.config == 'D_full'].set_index('seed').all_auc
    m = pd.DataFrame(out['seed']).set_index('seed').all_auc
    ok_auc = np.allclose(m.values, o.reindex(m.index).values, rtol=0, atol=1e-12)
    log(f'  確認 書き出した分割で D_full の乱数ごとの全体 AUC が段階41と一致 {ok_auc}、書き出した置換の最初の5回の帰無分布'
        f'(AUC・bacc、乱数10通りの平均)が段階41の null_D_full.npy と一致 {ok_null}')
    assert ok_auc and ok_null
    # ---- 参照(sktime の MiniRocket の保存済み)
    sm41 = pd.read_csv(os.path.join(O41, 'auc_summary.csv'), encoding='utf-8-sig').set_index('config')
    refsrc = {'R': (os.path.join(O41, 'partial_R_full.pkl'), 'R_full', os.path.join(O41, 'null_R_full.npy')),
              'D': (os.path.join(O41, 'partial_D_full.pkl'), 'D_full', os.path.join(O41, 'null_D_full.npy')),
              'N': (os.path.join(O41, 'partial_N_full.pkl'), 'N_full', os.path.join(O41, 'null_N_full.npy')),
              'NP': (os.path.join(O39, 'partial_NP.pkl'), 'NP_full', os.path.join(O39, 'null_NP.npy'))}
    rows = []
    for k, (pk, cfg, nf) in refsrc.items():
        with open(pk, 'rb') as fh:
            sv = pickle.load(fh)
        o = sv['out']
        S = o['S']
        ps = pd.DataFrame(o['seed'])
        # S から fold の AUC を計算し直して、保存された全体 AUC と一致するか
        from sklearn.metrics import roc_auc_score
        rec = [np.mean([roc_auc_score(y[te], S[si, r, te]) for r, f, tr, te in sp]) for si in range(S.shape[0])]
        ok = np.allclose(rec, ps.all_auc.values, atol=1e-12)
        r = sm41.loc[cfg]
        log(f'  参照 {k}: {os.path.relpath(pk, ROCKET_DIR)}(S {S.shape}、乱数 {list(ps.seed)})、S から計算し直した全体 AUC が保存値と一致 {ok}、'
            f'全体 AUC {ps.all_auc.mean():.4f}(auc_summary {r.auc:.4f}、p {r.p_auc:.4f})')
        assert ok and np.isclose(ps.all_auc.mean(), r.auc)
        np.savez(os.path.join(DATA, f'ref_{k}.npz'), S=S, seed=ps.seed.values, all_auc=ps.all_auc.values,
                 all_bacc=ps.all_bacc.values, null=np.load(nf))
        rows.append({'input': k, 'method': 'ref_sktime_mr', 'config41': cfg, 'auc': r.auc, 'seed_min': r.seed_min, 'seed_max': r.seed_max,
                     'bacc': r.bacc, 'auc_null_q95': r.auc_null_q95, 'p': r.p_auc, 'bacc_null_q95': r.bacc_null_q95, 'p_bacc': r.p_bacc,
                     'n_perm': int(r.n_perm), 'n_seeds': int(r.n_seeds), 'alpha_at_max': r.alpha_at_max,
                     'source': os.path.relpath(pk, ROCKET_DIR)})
    pd.DataFrame(rows).to_csv(os.path.join(DATA, 'ref_summary.csv'), index=False, encoding='utf-8-sig')
    log('  ref_summary.csv・ref_{R,D,N,NP}.npz を保存')


# ====================================================================== venv_aeon: 共通
def load_data():
    meta = pd.read_csv(os.path.join(DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    y = meta.y.values.astype(int)
    X = {k: np.ascontiguousarray(np.load(os.path.join(DATA, f'X_{k}.npy'))[:, None, :]) for k in INPUTS}
    z = np.load(os.path.join(DATA, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in zip(z['repeat'], z['fold'], z['test_mask'])]
    Yp = np.load(os.path.join(DATA, 'perms.npy')).astype(int)
    return meta, y, X, sp, Yp


def summary_features(X):
    x = X[:, 0, :]
    return np.c_[x.mean(1), x.std(1), x.min(1), x.max(1), np.median(x, 1),
                 np.where(x > 0, x, 0).sum(1), np.where(x < 0, x, 0).sum(1)]


def pairwise(X, kind):
    from aeon.distances import pairwise_distance
    if kind == 'knn_euc':
        return pairwise_distance(X, method='euclidean')
    return pairwise_distance(X, method='dtw', window=0.1)


def _ridge_ntrain(n):
    from sklearn.linear_model import RidgeClassifierCV
    return RidgeClassifierCV(alphas=np.logspace(-3, 3, 10) * n)


def fold_task(method, seed, X, tr, te, Ylab, pre=None):
    """1つの fold・1つの乱数で、ラベルの行 Ylab (L, n) ごとのテストのスコアと予測(L, n_te)を返す。
    行0 は観測ラベル。戻り値: scores, preds, info(時間・alpha・確認)。"""
    import torch
    torch.set_num_threads(1)
    from sklearn.base import clone
    L = Ylab.shape[0]
    S = np.zeros((L, len(te)))
    Pd = np.zeros((L, len(te)), bool)
    info = {'t_fixed': 0.0, 't_label': 0.0, 'check': True, 'alpha_at_max': np.nan}
    t0 = time.perf_counter()
    if method == 'dummy':
        from sklearn.dummy import DummyClassifier
        for i in range(L):
            c = DummyClassifier(strategy='prior').fit(X[tr, 0, :], Ylab[i, tr])
            S[i], Pd[i] = c.predict_proba(X[te, 0, :])[:, 1], c.predict(X[te, 0, :]) == 1
        info['t_fixed'] = time.perf_counter() - t0
        return S, Pd, info
    if method == 'sumlr':
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        F = pre
        for i in range(L):
            t1 = time.perf_counter()
            c = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(F[tr], Ylab[i, tr])
            S[i], Pd[i] = c.decision_function(F[te]), c.predict(F[te]) == 1
            if i == 0:
                info['t_fixed'] = time.perf_counter() - t1
        info['t_label'] = (time.perf_counter() - t0 - info['t_fixed']) / max(L - 1, 1)
        return S, Pd, info
    if method in ('knn_euc', 'knn_dtw'):
        Dm = pre
        Dte = Dm[np.ix_(te, tr)]
        for i in range(L):
            yl = Ylab[i, tr]
            d0, d1 = Dte[:, yl == 0].min(1), Dte[:, yl == 1].min(1)
            S[i] = d0 - d1
            Pd[i] = S[i] > 0
        if Ylab.shape[0] and pre is not None and seed == 'check':
            pass
        info['t_fixed'] = time.perf_counter() - t0
        return S, Pd, info
    if METHODS[method][3] == 'cached':
        y0 = Ylab[0, tr]
        if method == 'catch22':
            from aeon.classification.feature_based import Catch22Classifier
            clf = Catch22Classifier(random_state=seed, n_jobs=1).fit(X[tr], y0)
            Ftr, Fte = clf._transformer.transform(X[tr]), clf._transformer.transform(X[te])
            est0, kind = clf.estimator_, 'proba'
            ref_s = clf.predict_proba(X[te])[:, 1]
        elif method == 'quant':
            from aeon.classification.interval_based import QUANTClassifier
            clf = QUANTClassifier(random_state=seed).fit(X[tr], y0)
            Ftr, Fte = clf.transformer_.transform(X[tr]), clf.transformer_.transform(X[te])
            est0, kind = clf.estimator_, 'proba'
            ref_s = clf.predict_proba(X[te])[:, 1]
        elif method == 'mrhydra':
            from aeon.classification.convolution_based import MultiRocketHydraClassifier
            clf = MultiRocketHydraClassifier(random_state=seed, n_jobs=1).fit(X[tr], y0)

            def tf(Z):
                a = clf._scale_hydra.transform(clf._transform_hydra.transform(Z))
                b = clf._scale_multirocket.transform(clf._transform_multirocket.transform(Z))
                return np.concatenate((a, b), axis=1)
            Ftr, Fte = tf(X[tr]), tf(X[te])
            est0, kind = clf.classifier, 'dec'
            ref_s = clf.classifier.decision_function(Fte)
            info['check'] = bool(np.array_equal(clf.predict(X[te]) == 1, ref_s > 0))
        elif method == 'minirocket':
            from aeon.transformations.collection.convolution_based import MiniRocket
            from sklearn.preprocessing import StandardScaler
            mr = MiniRocket(random_state=seed, n_jobs=1).fit(X[tr])
            sc = StandardScaler(with_mean=False).fit(mr.transform(X[tr]))
            Ftr, Fte = sc.transform(mr.transform(X[tr])), sc.transform(mr.transform(X[te]))
            est0, kind, ref_s = _ridge_ntrain(len(tr)), 'dec', None
        else:
            raise ValueError(method)
        info['t_fixed'] = time.perf_counter() - t0
        t1 = time.perf_counter()
        for i in range(L):
            c = clone(est0).fit(Ftr, Ylab[i, tr])
            if kind == 'proba':
                pr = c.predict_proba(Fte)
                S[i], Pd[i] = pr[:, 1], c.predict(Fte) == 1
            else:
                S[i], Pd[i] = c.decision_function(Fte), c.predict(Fte) == 1
            if i == 0 and method == 'minirocket':
                info['alpha_at_max'] = float(np.isclose(c.alpha_ / len(tr), 1e3))
        if ref_s is not None:
            info['check'] = info['check'] and bool(np.allclose(S[0], ref_s, atol=1e-9))
        info['t_label'] = (time.perf_counter() - t1) / L
        return S, Pd, info
    # ---- refit
    for i in range(L):
        t1 = time.perf_counter()
        yl = Ylab[i, tr]
        if method == 'drcif':
            from aeon.classification.interval_based import DrCIFClassifier
            c = DrCIFClassifier(random_state=seed, n_jobs=1).fit(X[tr], yl)
            S[i] = c.predict_proba(X[te])[:, 1]
            Pd[i] = c.predict(X[te]) == 1
        elif method == 'rdst':
            from aeon.classification.shapelet_based import RDSTClassifier
            c = RDSTClassifier(random_state=seed, n_jobs=1).fit(X[tr], yl)
            S[i] = c.estimator_.decision_function(c.transformer_.transform(X[te]))
            Pd[i] = c.predict(X[te]) == 1
            if i == 0:
                info['check'] = bool(np.array_equal(Pd[0], S[0] > 0))
        elif method == 'weasel2':
            from aeon.classification.dictionary_based import WEASEL_V2
            c = WEASEL_V2(random_state=seed, n_jobs=1).fit(X[tr], yl)
            S[i] = c.clf.decision_function(c.transform.transform(X[te]).astype(np.float32, copy=False))
            Pd[i] = c.predict(X[te]) == 1
            if i == 0:
                info['check'] = bool(np.array_equal(Pd[0], S[0] > 0))
        else:
            raise ValueError(method)
        if i == 0:
            info['t_fixed'] = time.perf_counter() - t1
    info['t_label'] = (time.perf_counter() - t0 - info['t_fixed']) / max(L - 1, 1) if L > 1 else info['t_fixed']
    return S, Pd, info


def precompute(method, X):
    if method == 'sumlr':
        return summary_features(X)
    if method in ('knn_euc', 'knn_dtw'):
        return pairwise(X, method)
    return None


def fold_metrics(S, Pd, Yte):
    """S, Pd, Yte: (L, n_te)。行ごとの AUC と bacc。"""
    from sklearn.metrics import roc_auc_score
    L = S.shape[0]
    auc, bacc = np.full(L, np.nan), np.full(L, np.nan)
    for i in range(L):
        yt = Yte[i]
        if 0 < yt.sum() < len(yt):
            auc[i] = roc_auc_score(yt, S[i])
        pos = yt == 1
        rec = [Pd[i][pos].mean() if pos.any() else np.nan, (~Pd[i][~pos]).mean() if (~pos).any() else np.nan]
        bacc[i] = np.nanmean(rec)
    return auc, bacc


def run_config(method, k, X, y, sp, Yp, seeds, P, log, n_folds=None, tag_dir=None):
    """1つの手法・1つの入力。戻り値は dict(観測の S、乱数ごとの全体 AUC・bacc、帰無分布(乱数平均)、時間)。"""
    from joblib import Parallel, delayed
    spx = sp if n_folds is None else sp[:n_folds]
    Ylab = np.vstack([y[None, :], Yp[:P]]) if P else y[None, :]
    pre = precompute(method, X)
    seeds_eff = seeds if METHODS[method][2] else [0]
    t0 = time.time()
    tasks = [(s, j) for s in seeds_eff for j in range(len(spx))]
    res = Parallel(n_jobs=N_JOBS, batch_size=1)(
        delayed(fold_task)(method, s, X, spx[j][2], spx[j][3], Ylab, pre) for s, j in tasks)
    wall = time.time() - t0
    nS = len(seeds_eff)
    Sobs = np.full((nS, 20, len(y)), np.nan)
    auc = np.full((nS, len(spx), 1 + P), np.nan)
    bacc = np.full((nS, len(spx), 1 + P), np.nan)
    infos = []
    for (s, j), (S, Pd, info) in zip(tasks, res):
        si = seeds_eff.index(s)
        r, f, tr, te = spx[j]
        Sobs[si, r, te] = S[0]
        a, b = fold_metrics(S, Pd, Ylab[:, te])
        auc[si, j], bacc[si, j] = a, b
        infos.append(info)
    seed_auc = np.nanmean(auc[:, :, 0], axis=1)
    seed_bacc = np.nanmean(bacc[:, :, 0], axis=1)
    null = None
    if P:
        null = np.c_[np.nanmean(np.nanmean(bacc[:, :, 1:], axis=1), axis=0), np.nanmean(np.nanmean(auc[:, :, 1:], axis=1), axis=0)]
    return {'method': method, 'input': k, 'seeds': seeds_eff, 'P': P, 'S': Sobs, 'fold_auc': auc[:, :, 0], 'fold_bacc': bacc[:, :, 0],
            'seed_auc': seed_auc, 'seed_bacc': seed_bacc, 'null': null, 'wall': wall,
            't_fixed': np.array([i['t_fixed'] for i in infos]), 't_label': np.array([i['t_label'] for i in infos]),
            'check_all': bool(all(i['check'] for i in infos)),
            'alpha_at_max': np.nanmean([i['alpha_at_max'] for i in infos]) if method == 'minirocket' else np.nan}


# ====================================================================== venv_aeon: 試運転と計画
def check_against_aeon(method, X, y, sp, log):
    """1-NN と MiniRocket は aeon の分類器と直接比べる(ほかの手法は fold_task の中で比べている)。"""
    r, f, tr, te = sp[0]
    if method in ('knn_euc', 'knn_dtw'):
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
        kw = {'distance': 'euclidean'} if method == 'knn_euc' else {'distance': 'dtw', 'distance_params': {'window': 0.1}}
        c = KNeighborsTimeSeriesClassifier(n_neighbors=1, **kw).fit(X[tr], y[tr])
        S, Pd, _ = fold_task(method, 0, X, tr, te, y[None, :], pairwise(X, method))
        agree = np.mean((c.predict(X[te]) == 1) == Pd[0])
        ties = int(np.sum(S[0] == 0))
        return f'aeon の 1-NN の predict と一致する割合 {agree:.3f}(距離の差が0の同点 {ties} 件)', agree >= (1 - ties / len(te)) - 1e-12
    if method == 'minirocket':
        from aeon.classification.convolution_based import MiniRocketClassifier
        from aeon.transformations.collection.convolution_based import MiniRocket
        mr = MiniRocket(random_state=0, n_jobs=1).fit(X[tr])
        c = MiniRocketClassifier(random_state=0, n_jobs=1).fit(X[tr], y[tr])
        same = np.allclose(mr.transform(X[te]), c.pipeline_.steps[0][1].transform(X[te])) if hasattr(c, 'pipeline_') else None
        return f'MiniRocket 変換が MiniRocketClassifier の中の変換と一致 {same}(分類器は参照に合わせて RidgeClassifierCV(alpha × n_train))', True
    return '', True


def part_trial(log, out_dir):
    meta, y, X, sp, Yp = load_data()
    log('\n==== 試運転(venv_aeon): 所要時間の見積もり ====')
    log(f'  1つの手法・1つの入力につき、乱数0・先頭20 fold、ラベルは観測 + 置換(cached・dist・lr は5回、refit は2回)')
    rows = []
    for m in METHODS:
        for k in INPUTS:
            Pt = 2 if METHODS[m][3] == 'refit' else 5
            try:
                o = run_config(m, k, X[k], y, sp, Yp, [0], Pt, log, n_folds=20)
            except Exception as e:  # noqa: BLE001
                log(f'  {m} {k}: エラー {type(e).__name__}: {e}')
                rows.append({'method': m, 'input': k, 'error': f'{type(e).__name__}: {e}'})
                continue
            tf, tl = o['t_fixed'].mean(), o['t_label'].mean()
            cpu = (o['t_fixed'].sum() + o['t_label'].sum() * Pt)
            eff = o['wall'] / (cpu / min(N_JOBS, 20)) if cpu > 0 else 1.0
            rows.append({'method': m, 'input': k, 'kind': METHODS[m][3], 'trial_wall_s': o['wall'], 't_fixed_s': tf, 't_label_s': tl,
                         'wall_over_cpu_per_job': eff, 'check': o['check_all'], 'trial_auc_20folds': np.nanmean(o['fold_auc'])})
            log(f'  {m:10s} {k:2s}: 試運転 {o["wall"]:.1f} 秒、1 fold の固定 {tf:.3f} 秒・ラベル1つ {tl:.4f} 秒、確認 {o["check_all"]}')
        msg, ok = check_against_aeon(m, X['D'], y, sp, log)
        if msg:
            log(f'  確認 {m}: {msg}')
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(out_dir, 'trial_timing.csv'), index=False, encoding='utf-8-sig')
    plan = make_plan(tr, log)
    with open(os.path.join(OUT_MAIN, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    log(f'  計画を {os.path.relpath(os.path.join(OUT_MAIN, "plan.json"), ROCKET_DIR)} に保存')


def est_hours(tr, m, P, n_seeds):
    """本番の見積もり(時間): 各入力で n_seeds × 100 fold の(固定 + P × ラベル1つ)の CPU 時間 ÷ 並列数 × 試運転の効率。"""
    g = tr[tr.method == m]
    tot = 0.0
    for _, r in g.iterrows():
        cpu = n_seeds * 100 * (r.t_fixed_s + P * r.t_label_s)
        tot += cpu / N_JOBS * max(r.wall_over_cpu_per_job, 1.0)
    return tot / 3600


def make_plan(tr, log):
    """所要時間の規則(D-023): 合計 ≤ 16時間ならすべて置換200回・乱数3通り。
    超えるときは遅い手法から順に (1) 置換100回・乱数3通り → 全手法を試しても超えるなら
    (2) 遅い手法から順に置換100回・乱数1通り → それでも超えるなら (3) 遅い手法から順に置換なし(乱数3通りで記述のみ)。"""
    ok = tr[~tr.get('error', pd.Series([np.nan] * len(tr))).notna()] if 'error' in tr else tr
    methods = [m for m in METHODS if m in set(ok.method)]
    plan = {m: {'P': P_FULL, 'seeds': SEEDS_MAIN if METHODS[m][2] else [0]} for m in methods}

    def h(m, p):
        ns = len(p['seeds'])
        return est_hours(ok, m, p['P'], ns)
    tot = lambda: sum(h(m, plan[m]) for m in methods)  # noqa: E731
    log('\n  [見積もり(置換200回・乱数3通り、乱数を使わない手法は1通り)]')
    for m in methods:
        log(f'    {m:10s} {h(m, plan[m]):7.2f} 時間')
    log(f'    合計 {tot():.2f} 時間(上限 {BUDGET_H} 時間)。ほかに interp(QUANT 120件 × 乱数5 × (1 + 置換50)、RDST 4回)と post がある')
    order = sorted(methods, key=lambda m: -h(m, plan[m]))
    steps = [('P100_s3', {'P': 100}), ('P100_s1', {'P': 100, 'seeds': [0]}), ('noperm', {'P': 0})]
    changed = []
    for name, upd in steps:
        for m in order:
            if tot() <= BUDGET_H:
                break
            if name == 'P100_s1' and not METHODS[m][2]:
                continue
            if name == 'noperm':
                plan[m] = {'P': 0, 'seeds': SEEDS_MAIN if METHODS[m][2] else [0]}
            else:
                plan[m] = {**plan[m], **upd}
            changed.append(f'{m} → {name}')
            log(f'    規則: {m} を {name} に(合計 {tot():.2f} 時間)')
    # 減らしすぎの戻し: 速い手法から順に、置換200回・元の乱数の数に戻しても16時間以内なら戻す
    for m in sorted(methods, key=lambda m: h(m, {'P': P_FULL, 'seeds': SEEDS_MAIN if METHODS[m][2] else [0]})):
        full = {'P': P_FULL, 'seeds': SEEDS_MAIN if METHODS[m][2] else [0]}
        if plan[m] == full:
            continue
        old = plan[m]
        plan[m] = full
        if tot() <= BUDGET_H:
            changed.append(f'{m} → 置換200回に戻す')
            log(f'    戻し: {m} を置換200回・乱数 {full["seeds"]} に戻す(合計 {tot():.2f} 時間)')
        else:
            plan[m] = old
    for m in methods:
        plan[m]['est_hours'] = round(h(m, plan[m]), 3)
    plan['_total_est_hours'] = round(tot(), 3)
    plan['_changed'] = changed
    log(f'  決定: 合計の見積もり {tot():.2f} 時間。変更 {changed if changed else "なし(すべて置換200回)"}')
    for m in methods:
        log(f'    {m:10s} 置換 {plan[m]["P"]} 回・乱数 {plan[m]["seeds"]}・見積もり {plan[m]["est_hours"]:.2f} 時間')
    return plan


# ====================================================================== venv_aeon: 本番
def part_main(log, out_dir):
    meta, y, X, sp, Yp = load_data()
    with open(os.path.join(OUT_MAIN, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    run_dir = os.path.join(out_dir, 'runs')
    os.makedirs(run_dir, exist_ok=True)
    log(f'\n==== 本番(venv_aeon) 計画 {os.path.relpath(os.path.join(OUT_MAIN, "plan.json"), ROCKET_DIR)}(見積もり合計 '
        f'{plan["_total_est_hours"]} 時間) ====')
    tim, failed = [], {}
    t_all = time.time()
    for m in METHODS:
        if m not in plan:
            failed[m] = '試運転でエラー'
            continue
        P, seeds = plan[m]['P'], plan[m]['seeds']
        for k in INPUTS:
            f = os.path.join(run_dir, f'{m}_{k}.npz')
            tag = json.dumps({'P': P, 'seeds': seeds})
            if os.path.exists(f) and str(np.load(f, allow_pickle=True)['tag']) == tag:
                z = np.load(f, allow_pickle=True)
                log(f'  {m} {k}: 途中結果を読み込んだ(AUC {np.mean(z["seed_auc"]):.4f})')
                tim.append({'method': m, 'input': k, 'P': P, 'n_seeds': len(seeds), 'wall_s': float(z['wall']), 'reused': True})
                continue
            try:
                o = run_config(m, k, X[k], y, sp, Yp, seeds, P, log)
            except Exception as e:  # noqa: BLE001
                log(f'  {m} {k}: エラーで止まった {type(e).__name__}: {e}。この手法を除いて続ける')
                failed[m] = f'{type(e).__name__}: {e}'
                break
            np.savez(f, tag=tag, S=o['S'], fold_auc=o['fold_auc'], fold_bacc=o['fold_bacc'], seed_auc=o['seed_auc'],
                     seed_bacc=o['seed_bacc'], null=o['null'] if o['null'] is not None else np.empty((0, 2)),
                     seeds=np.array(o['seeds']), wall=o['wall'], check_all=o['check_all'], alpha_at_max=o['alpha_at_max'])
            tim.append({'method': m, 'input': k, 'P': P, 'n_seeds': len(o['seeds']), 'wall_s': o['wall'], 'reused': False})
            pt = ''
            if P:
                nl = o['null'][:, 1]
                p = (1 + np.sum(nl >= o['seed_auc'].mean())) / (1 + P)
                pt = f'、95%点 {np.nanquantile(nl, .95):.4f}、p {p:.4f}'
            log(f'  {m:10s} {k:2s}: AUC {o["seed_auc"].mean():.4f}(乱数 {np.round(o["seed_auc"], 4).tolist()})、bacc '
                f'{o["seed_bacc"].mean():.4f}{pt}、確認 {o["check_all"]}  [{o["wall"]:.0f} 秒、累計 {(time.time() - t_all) / 3600:.2f} 時間]')
            if not o['check_all']:
                log(f'  注意 {m} {k}: aeon の分類器の出力との一致の確認が False の fold がある')
    pd.DataFrame(tim).to_csv(os.path.join(out_dir, 'timing.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(out_dir, 'failed.json'), 'w', encoding='utf-8') as fh:
        json.dump(failed, fh, ensure_ascii=False, indent=1)
    summarize_main(log, out_dir, plan, failed)
    log(f'\n本番の合計 {(time.time() - t_all) / 3600:.2f} 時間')


def summarize_main(log, out_dir, plan, failed):
    run_dir = os.path.join(out_dir, 'runs')
    ref = pd.read_csv(os.path.join(DATA, 'ref_summary.csv'), encoding='utf-8-sig')
    rows = []
    for k in INPUTS:
        r = ref[ref.input == k].iloc[0]
        rows.append({'input': k, 'method': 'ref_sktime_mr', 'family': '参照', 'name': 'MiniRocket(sktime 1.2.0、保存済み)',
                     'auc': r.auc, 'seed_min': r.seed_min, 'seed_max': r.seed_max, 'bacc': r.bacc, 'null_mean': np.nan,
                     'auc_null_q95': r.auc_null_q95, 'p': r.p, 'p_lt_005': r.p < 0.05, 'bacc_null_q95': r.bacc_null_q95,
                     'p_bacc': r.p_bacc, 'n_perm': r.n_perm, 'n_seeds': r.n_seeds, 'score_type': 'decision_function(Ridge)',
                     'internal_norm': 'なし(特徴量の StandardScaler(with_mean=False))', 'alpha_at_max': r.alpha_at_max, 'check': True})
        for m in METHODS:
            f = os.path.join(run_dir, f'{m}_{k}.npz')
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=True)
            fam, nm, _, _, st, nrm = METHODS[m]
            null = z['null']
            P = len(null)
            a, b = float(np.mean(z['seed_auc'])), float(np.mean(z['seed_bacc']))
            row = {'input': k, 'method': m, 'family': fam, 'name': nm, 'auc': a, 'seed_min': float(np.min(z['seed_auc'])),
                   'seed_max': float(np.max(z['seed_auc'])), 'bacc': b, 'n_perm': P, 'n_seeds': len(z['seeds']), 'score_type': st,
                   'internal_norm': nrm, 'alpha_at_max': float(z['alpha_at_max']), 'check': bool(z['check_all'])}
            if P:
                row.update({'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                            'p': (1 + np.sum(null[:, 1] >= a)) / (1 + P), 'bacc_null_q95': np.nanquantile(null[:, 0], .95),
                            'p_bacc': (1 + np.sum(null[:, 0] >= b)) / (1 + P)})
                row['p_lt_005'] = row['p'] < 0.05
            rows.append(row)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ(p は補正前、置換は市町村×年の中)]')
    log(sm[['input', 'method', 'auc', 'seed_min', 'seed_max', 'bacc', 'auc_null_q95', 'p', 'n_perm', 'n_seeds']].round(4).to_string(index=False))
    pm = sm[sm.method.isin(PANEL) & (sm.n_perm > 0)]
    log(f'\n  置換ありで計算した p の数(参照・Dummy を除く): {len(pm)}、うち補正前 p < 0.05: {int((pm.p < 0.05).sum())}'
        f'({", ".join(pm.method[pm.p < 0.05] + "_" + pm.input[pm.p < 0.05])})')
    if failed:
        log(f'  止まった手法: {failed}')


# ====================================================================== venv_aeon: 解釈(QUANT・RDST)
def quant_map(clf, n_feat):
    """QUANT の特徴量の列 → (表現, 区間の始め a, 終わり b(半開))。表現 0 = 生、1 = 一階差分(幅5の移動平均)、
    2 = 二階差分、3 = DFT の絶対値。"""
    rows = []
    for rep, iv in enumerate(clf.transformer_.intervals_):
        for a, b in iv.tolist():
            n = b - a
            q = 1 if n == 1 else 1 + (n - 1) // clf.quantile_divisor
            for j in range(q):
                rows.append((rep, a, b, j))
    mp = pd.DataFrame(rows, columns=['rep', 'a', 'b', 'q'])
    assert len(mp) == n_feat, (len(mp), n_feat)
    return mp


def day_range(rep, a, b, T=59):
    """表現の添字の区間 [a, b) → 開花後の日 t(列 c = t − 1)の範囲(両端を含む)。
    生: 添字 j = 日 j + 1。一階差分: 添字 j は日 j + 1 と j + 2 の差(移動平均の ±2 は無視)。二階差分: 日 j + 1〜j + 3。"""
    lo = a + 1
    hi = b + {0: 0, 1: 1, 2: 2}[rep]
    return lo, min(hi, T)


def quant_curve(imp, mp, T=59):
    curve = np.zeros((3, T))
    for (rep, a, b), g in mp.assign(imp=imp).groupby(['rep', 'a', 'b']):
        if rep == 3:
            continue
        lo, hi = day_range(rep, a, b, T)
        curve[rep, lo - 1:hi] += g.imp.sum() / (hi - lo + 1)
    dft = imp[mp.rep.values == 3].sum()
    return curve, dft


def part_interp(log, out_dir):
    from joblib import Parallel, delayed
    meta, y, X, sp, Yp = load_data()
    log('\n==== 解釈(venv_aeon、記述のみ) ====')
    t0 = time.time()
    # ---------------- QUANT
    log('\n[QUANT の区間重要度: 全120件で学習(乱数0〜4)、帰無は置換 i = 0〜49(各乱数0〜4の平均)]')

    def fit_q(k, yl, seed):
        import torch
        torch.set_num_threads(1)
        from aeon.classification.interval_based import QUANTClassifier
        c = QUANTClassifier(random_state=seed).fit(X[k], yl)
        imp = c.estimator_.feature_importances_
        mp = quant_map(c, len(imp))
        cv, dft = quant_curve(imp, mp)
        return cv, dft, imp, mp
    rows, nrows, wrows, ivrows = [], [], [], []
    curves = {}
    for k in INPUTS:
        obs = Parallel(n_jobs=N_JOBS)(delayed(fit_q)(k, y, s) for s in range(5))
        cv = np.mean([o[0] for o in obs], axis=0)
        dft = np.mean([o[1] for o in obs])
        imp = np.mean([o[2] for o in obs], axis=0)
        mp = obs[0][3]
        g = mp.assign(imp=imp).groupby(['rep', 'a', 'b']).imp.sum().reset_index()
        for _, r in g.iterrows():
            lo, hi = day_range(int(r.rep), int(r.a), int(r.b)) if r.rep != 3 else (np.nan, np.nan)
            ivrows.append({'input': k, 'rep': ['生', '一階差分(平滑)', '二階差分', 'DFT'][int(r.rep)], 'a': int(r.a), 'b': int(r.b),
                           't_from': lo, 't_to': hi, 'importance': r.imp})
        nul = Parallel(n_jobs=N_JOBS)(delayed(fit_q)(k, Yp[i], s) for i in range(50) for s in range(5))
        ncv = np.array([np.mean([nul[i * 5 + s][0] for s in range(5)], axis=0) for i in range(50)])   # (50, 3, 59)
        ndft = np.array([np.mean([nul[i * 5 + s][1] for s in range(5)]) for i in range(50)])
        tot_obs = cv.sum(0)
        tot_null = ncv.sum(1)                                                                       # (50, 59)
        q95 = np.quantile(tot_null, .95, axis=0)
        curves[k] = (tot_obs, q95, np.mean(tot_null, axis=0), cv)
        for t in range(59):
            rows.append({'input': k, 't': t + 1, 'importance': tot_obs[t], 'raw': cv[0, t], 'diff1': cv[1, t], 'diff2': cv[2, t],
                         'null_mean': tot_null[:, t].mean(), 'null_q95': q95[t], 'above_null_q95': tot_obs[t] > q95[t]})
            for i in range(50):
                nrows.append({'input': k, 'perm': i, 't': t + 1, 'importance': tot_null[i, t]})
        located = tot_obs.sum()
        sh = {w: tot_obs[a - 1:b].sum() / located for w, (a, b) in WIN.items()}
        nsh = {w: tot_null[:, a - 1:b].sum(1) / tot_null.sum(1) for w, (a, b) in WIN.items()}
        for w, (a, b) in WIN.items():
            wrows.append({'input': k, 'window': w, 't_from': a, 't_to': b, 'n_days': b - a + 1, 'day_share': (b - a + 1) / 59,
                          'share_obs': sh[w], 'share_null_mean': nsh[w].mean(), 'share_null_q025': np.quantile(nsh[w], .025),
                          'share_null_q975': np.quantile(nsh[w], .975), 'frac_null_ge_obs': np.mean(nsh[w] >= sh[w])})
        wrows.append({'input': k, 'window': 'DFT(時間の位置なし)', 'share_obs': dft / imp.sum(),
                      'share_null_mean': np.mean(ndft / (ndft + tot_null.sum(1))), 'share_null_q025': np.nan, 'share_null_q975': np.nan})
        days_above = [t + 1 for t in range(59) if tot_obs[t] > q95[t]]
        log(f'  {k}: 窓ごとの割合(時間の位置のある重要度の中) ' + '、'.join(f'{w} {sh[w]:.3f}(帰無 {nsh[w].mean():.3f})' for w in WIN)
            + f'、DFT の割合 {dft / imp.sum():.3f}、帰無の95%点を上回る日 {days_above}  [{time.time() - t0:.0f} 秒]')
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'quant_importance.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(nrows).to_csv(os.path.join(out_dir, 'quant_importance_null.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(wrows).to_csv(os.path.join(out_dir, 'quant_window_share.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(ivrows).to_csv(os.path.join(out_dir, 'quant_intervals.csv'), index=False, encoding='utf-8-sig')
    log('  [窓ごとの割合]\n' + pd.DataFrame(wrows).round(4).to_string(index=False))
    # ---------------- RDST
    log('\n[RDST: 全120件で学習(乱数0)、Ridge の係数の絶対値(3つの特徴量の最大)が大きいシェイプレット上位10個]')
    from aeon.classification.shapelet_based import RDSTClassifier
    srows, mrows = [], []
    for k in INPUTS:
        c = RDSTClassifier(random_state=0, n_jobs=1).fit(X[k], y)
        vals, starts, lens, dils, thr, norm, means, stds, cls = c.transformer_.shapelets_
        Ft = c.transformer_.transform(X[k])
        coef = c.estimator_[-1].coef_.ravel().reshape(-1, 3)
        score = np.abs(coef).max(1)
        top = np.argsort(-score)[:10]
        log(f'  {k}: シェイプレット {len(lens)} 個(長さ {sorted(set(lens.tolist()))}、dilation {sorted(set(dils.tolist()))[:12]}…)、'
            f'学習データでの正解率 {np.mean(c.predict(X[k]) == y):.3f}')
        for rank, j in enumerate(top):
            L, d = int(lens[j]), int(dils[j])
            fm = Ft[:, 3 * j:3 * j + 3]
            pos = fm[:, 1].astype(int)
            span = (L - 1) * d
            rec = {'input': k, 'rank': rank + 1, 'shapelet': int(j), 'length': L, 'dilation': d, 'span_days': span + 1,
                   'normalised': bool(norm[j]), 'threshold': float(thr[j]), 'class_of_source': int(cls[j]),
                   'source_start_t': int(starts[j]) + 1,
                   'coef_min': coef[j, 0], 'coef_argmin': coef[j, 1], 'coef_so': coef[j, 2], 'abs_coef_max': score[j],
                   'values': ' '.join(f'{v:.5f}' for v in vals[j, 0, :L])}
            for nm_, col in [('min', 0), ('argmin', 1), ('so', 2)]:
                rec[f'{nm_}_mean_hi'] = fm[y == 1, col].mean()
                rec[f'{nm_}_mean_lo'] = fm[y == 0, col].mean()
            rec['match_start_t_median_hi'] = np.median(pos[y == 1]) + 1
            rec['match_start_t_median_lo'] = np.median(pos[y == 0]) + 1
            rec['match_center_t_median_hi'] = np.median(pos[y == 1] + span / 2) + 1
            rec['match_center_t_median_lo'] = np.median(pos[y == 0] + span / 2) + 1
            srows.append(rec)
            for i in range(len(y)):
                mrows.append({'input': k, 'rank': rank + 1, 'shapelet': int(j), 'i': i, 'y': int(y[i]), 'min_dist': fm[i, 0],
                              'match_start_t': int(pos[i]) + 1, 'match_center_t': pos[i] + span / 2 + 1, 'so': fm[i, 2]})
            log(f'    {rank + 1:2d}. #{j} 長さ {L}・dilation {d}(幅 {span + 1} 日)・z 正規化 {bool(norm[j])}、|係数| {score[j]:.3f}'
                f'(min {coef[j, 0]:+.3f} / 位置 {coef[j, 1]:+.3f} / 出現数 {coef[j, 2]:+.3f})、最小距離 多収 {rec["min_mean_hi"]:.4f}・低収 '
                f'{rec["min_mean_lo"]:.4f}、出現数 {rec["so_mean_hi"]:.2f}・{rec["so_mean_lo"]:.2f}、一致の中心の中央値 多収 '
                f'{rec["match_center_t_median_hi"]:.1f}・低収 {rec["match_center_t_median_lo"]:.1f} 日')
    pd.DataFrame(srows).to_csv(os.path.join(out_dir, 'rdst_shapelets.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(mrows).to_csv(os.path.join(out_dir, 'rdst_matches.csv'), index=False, encoding='utf-8-sig')
    plot_quant(curves, out_dir)
    plot_rdst(pd.DataFrame(srows), pd.DataFrame(mrows), out_dir)
    log(f'\n解釈の合計 {time.time() - t0:.0f} 秒')


def _mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    return plt


INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_HI, C_LO, C_RED = '#2a78d6', '#eb6834', '#e34948'


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def plot_quant(curves, out_dir):
    plt = _mpl()
    O40 = os.path.join(ROCKET_DIR, 'outputs', 'stage40')
    O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
    s41 = pd.read_csv(os.path.join(O41, 'sliding_curve.csv'), encoding='utf-8-sig')
    s40 = pd.read_csv(os.path.join(O40, 'sliding_curve.csv'), encoding='utf-8-sig')
    fig, axs = plt.subplots(4, 2, figsize=(14, 13), sharex=True)
    t = np.arange(1, 60)
    for i, k in enumerate(INPUTS):
        obs, q95, nmean, cv = curves[k]
        ax = axs[i, 0]
        ax.fill_between(t, 0, q95, color='#d8d6cf', alpha=0.7, lw=0, label='置換50回の95%点まで')
        ax.plot(t, nmean, color=MUTED, lw=1, ls='--', label='置換の平均')
        ax.plot(t, obs, color=C_HI, lw=2, label='実データ(乱数0〜4の平均)')
        for w, (a, b) in WIN.items():
            ax.axvline(b + 0.5, color=MUTED, lw=0.6, ls=':')
        ax.set_title(f'{INAME[k]}: QUANT の日ごとの重要度(生・差分・二階差分の区間)', loc='left', fontsize=10, color=INK)
        ax.set_ylabel('重要度 / 区間の日数 の和')
        style(ax)
        ax = axs[i, 1]
        if k == 'NP':
            g = s40[s40.config.str.startswith('SB_')].copy()
            src = '段階40'
        else:
            g = s41[(s41.input == k) & s41.config.str.contains('_SB_')].copy()
            src = '段階41'
        g = g.sort_values('t_center')
        ax.plot(g.t_center, -g.diff_vs_full, 'o-', color=C_LO, ms=4)
        ax.fill_between(g.t_center, -g.diff_q975, -g.diff_q025, color=C_LO, alpha=0.12, lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        for w, (a, b) in WIN.items():
            ax.axvline(b + 0.5, color=MUTED, lw=0.6, ls=':')
        ax.set_title(f'{src}: その15日を消したときの AUC の低下(full − B、MiniRocket、帯 = 95%区間)', loc='left', fontsize=10, color=INK)
        ax.set_ylabel('AUC の低下')
        style(ax)
    axs[0, 0].legend(frameon=False, fontsize=8.5)
    axs[-1, 0].set_xlabel('開花後の日数 t')
    axs[-1, 1].set_xlabel('窓の中心(開花後の日数)')
    fig.suptitle('段階43: QUANT の区間重要度(左)と、段階40・41の MiniRocket のスライディング窓(右)。点線 = W1・W2・W3 の境目',
                 fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out_dir, 'fig_quant_importance.png'), dpi=150)
    plt.close(fig)


def plot_rdst(sh, mt, out_dir):
    plt = _mpl()
    for k in INPUTS:
        g = sh[sh.input == k].sort_values('rank').head(5)
        fig, axs = plt.subplots(2, 5, figsize=(17, 6.4))
        for j, (_, r) in enumerate(g.iterrows()):
            v = np.array([float(x) for x in r['values'].split()])
            off = np.arange(len(v)) * r.dilation
            ax = axs[0, j]
            ax.plot(off, v, 'o-', color=INK, ms=3)
            ax.set_title(f'{r["rank"]}位 #{r.shapelet}: 長さ {r.length}・d {r.dilation}\nz正規化 {r.normalised}、|係数| {r.abs_coef_max:.2f}',
                         loc='left', fontsize=9, color=INK)
            ax.set_xlabel('シェイプレットの中の日(dilation 込み)')
            style(ax)
            ax = axs[1, j]
            m = mt[(mt.input == k) & (mt.shapelet == r.shapelet)]
            bins = np.arange(0.5, 60.5, 3)
            ax.hist(m[m.y == 1].match_center_t, bins=bins, color=C_HI, alpha=0.6, label='多収')
            ax.hist(m[m.y == 0].match_center_t, bins=bins, color=C_LO, alpha=0.6, label='低収')
            for w, (a, b) in WIN.items():
                ax.axvline(b + 0.5, color=MUTED, lw=0.6, ls=':')
            ax.set_title(f'最小距離 多収 {r.min_mean_hi:.3f}・低収 {r.min_mean_lo:.3f}\n出現数 多収 {r.so_mean_hi:.1f}・低収 {r.so_mean_lo:.1f}',
                         loc='left', fontsize=9, color=INK)
            ax.set_xlabel('最もよく一致した位置の中心(開花後の日)')
            style(ax)
        axs[1, 0].legend(frameon=False, fontsize=8.5)
        axs[0, 0].set_ylabel('値')
        axs[1, 0].set_ylabel('件数')
        fig.suptitle(f'段階43: RDST が選んだ形の上位5個({INAME[k]}、全120件・乱数0、記述のみ)', fontsize=12, color=INK, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(os.path.join(out_dir, f'fig_rdst_{k}.png'), dpi=150)
        plt.close(fig)


# ====================================================================== venv_rocket: 差と図
def part_post(log, out_dir):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
    import run_stage41 as s41
    global s27
    s27 = s41.s38.s27
    log('\n==== post(venv_rocket): 参照との差(市町村単位のクラスターブートストラップ2000回)と図 ====')
    meta = pd.read_csv(os.path.join(DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    z = np.load(os.path.join(DATA, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in zip(z['repeat'], z['fold'], z['test_mask'])]
    res, pairs = {}, []
    for k in INPUTS:
        rz = np.load(os.path.join(DATA, f'ref_{k}.npz'))
        res[f'ref_{k}'] = {'S': rz['S'], 'seed': [{'all_auc': a} for a in rz['all_auc']]}
        for m in METHODS:
            f = os.path.join(out_dir, 'runs', f'{m}_{k}.npz')
            if not os.path.exists(f):
                continue
            q = np.load(f, allow_pickle=True)
            S = q['S']
            if m in ('dummy',):
                S = S + 0.0
            res[f'{m}_{k}'] = {'S': S, 'seed': [{'all_auc': a} for a in q['seed_auc']]}
            if m != 'dummy':
                pairs.append((f'{m}_{k}', f'ref_{k}'))
    dd, boot = diffs_seed_norm(res, pairs, meta, sp, 2000, '120件')
    dd['input'] = dd.comparison.str.split(' − ').str[0].str.rsplit('_', n=1).str[1]
    dd['method'] = dd.comparison.str.split(' − ').str[0].str.rsplit('_', n=1).str[0]
    dd['ci_contains_0'] = (dd.boot_q025 <= 0) & (dd.boot_q975 >= 0)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(dd[['input', 'method', 'point_fold_mean', 'point_pooled_pairs', 'boot_q025', 'boot_q975', 'ci_contains_0']].round(4).to_string(index=False))
    sm = pd.read_csv(os.path.join(out_dir, 'auc_summary.csv'), encoding='utf-8-sig')
    plot_heat(sm, dd, out_dir)


def diffs_seed_norm(res, pairs, meta, sp, n_boot, tag):
    """段階39の diffs と同じだが、乱数の数が手法で違う(参照10・手法3または1)ので、
    pair_sums の C と N を各手法の乱数の数で割って乱数1つあたりにそろえる
    (段階38で乱数によらないスコアを10通り並べて重みをそろえたのと同じ趣旨。ペアの AUC は C/N の比なので点推定は変わらない)。"""
    names = sorted({x for p in pairs for x in p})
    Cs, N0 = {}, None
    for nm in names:
        S = res[nm]['S']
        C, Nn = s27.pair_sums(S, meta, sp)
        C, Nn = C / S.shape[0], Nn / S.shape[0]
        N0 = Nn if N0 is None else N0
        assert np.allclose(Nn, N0)
        Cs[nm] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    fm = {nm: np.mean([x['all_auc'] for x in res[nm]['seed']]) for nm in names}
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        rows.append({'set': tag, 'comparison': f'{a} − {b}', 'point_fold_mean': fm[a] - fm[b],
                     'point_pooled_pairs': pooled[a] - pooled[b], 'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975),
                     'boot_frac_pos': (d > 0).mean(), 'n_boot': n_boot})
    return pd.DataFrame(rows), boot.assign(set=tag)


def plot_heat(sm, dd, out_dir):
    plt = _mpl()
    order = ['ref_sktime_mr'] + [m for m in METHODS if m in set(sm.method)]
    lab = {'ref_sktime_mr': '参照: MiniRocket(sktime)', **{m: f'{METHODS[m][0]}: {METHODS[m][1]}' for m in METHODS}}
    A = np.full((len(order), len(INPUTS)), np.nan)
    Pm = np.full_like(A, np.nan)
    NP_ = np.zeros_like(A)
    for i, m in enumerate(order):
        for j, k in enumerate(INPUTS):
            r = sm[(sm.method == m) & (sm.input == k)]
            if len(r):
                A[i, j] = r.auc.iloc[0]
                Pm[i, j] = r.p.iloc[0] if 'p' in r and pd.notna(r.p.iloc[0]) else np.nan
                NP_[i, j] = r.n_perm.iloc[0]
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(order) + 1.8))
    im = ax.imshow(A, cmap='RdBu_r', vmin=0.3, vmax=0.7, aspect='auto')
    for i in range(len(order)):
        for j in range(len(INPUTS)):
            if np.isnan(A[i, j]):
                continue
            mark = '*' if (pd.notna(Pm[i, j]) and Pm[i, j] < 0.05) else ''
            ptxt = f'p={Pm[i, j]:.3f}' if pd.notna(Pm[i, j]) else '置換なし'
            ax.text(j, i, f'{A[i, j]:.3f}{mark}\n{ptxt}', ha='center', va='center', fontsize=8,
                    color='white' if abs(A[i, j] - 0.5) > 0.12 else INK)
    ax.set_xticks(range(len(INPUTS)), [INAME[k].replace(' ', '\n', 1) for k in INPUTS], fontsize=8.5)
    ax.set_yticks(range(len(order)), [lab[m] for m in order], fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label='全体 AUC')
    ax.set_title('段階43: 入力 × 手法の全体 AUC(* = 補正前 p < 0.05、置換は市町村×年の中)', loc='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_auc_heatmap.png'), dpi=150)
    plt.close(fig)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['export', 'trial', 'plan', 'main', 'interp', 'post'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    log, fh = open_log(os.path.join(OUT_MAIN, 'run_log.txt'), append=True)
    t0 = time.time()
    log(f'\n######## 段階43 --part {args.part}  {time.strftime("%Y-%m-%d %H:%M:%S")}  Python {sys.version.split()[0]}  '
        f'({sys.executable})  並列数 {N_JOBS}')
    if args.part == 'export':
        part_export(log)
    elif args.part == 'trial':
        part_trial(log, out_dir)
    elif args.part == 'plan':
        # 試運転の時間(trial/trial_timing.csv)から計画だけを作り直す(試運転はやり直さない)
        log('\n==== 計画の作り直し(試運転の時間から。戻しの手順を加えた版) ====')
        tr = pd.read_csv(os.path.join(OUT_MAIN, 'trial', 'trial_timing.csv'), encoding='utf-8-sig')
        plan = make_plan(tr, log)
        with open(os.path.join(OUT_MAIN, 'plan.json'), 'w', encoding='utf-8') as fh2:
            json.dump(plan, fh2, ensure_ascii=False, indent=1)
    elif args.part == 'main':
        part_main(log, out_dir)
    elif args.part == 'interp':
        part_interp(log, out_dir)
    elif args.part == 'post':
        part_post(log, out_dir)
    log(f'--part {args.part} の時間 {time.time() - t0:.0f} 秒')
    fh.close()


if __name__ == '__main__':
    main()
