"""
A116(AEXP-116): 再帰定量化解析(RQA)の特徴量(Q-137、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。(120, 59)
  再帰行列  遅れ埋め込み m ∈ {1, 3}・遅れ 1、最大値ノルム。ε_i = r × SD_i(件ごとの系列の SD)、r ∈ {0.1, 0.3}。
            R_ij = 1(‖v_i − v_j‖∞ ≤ ε_i)、主対角線は0
  特徴量    各 (m, r) で RR・DET・L_mean・L_max・ENTR・LAM・TT・V_max の8個 = 32個(線の最小の長さ 2)
  分類器    StandardScaler(学習 fold で fit)→ LogisticRegression(C = 1)。固定(A110・A115 と同じ器)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([137, i]))
  差        RQA_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A116/run_A116.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A116/run_A116.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A116/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A116')
CONFIGS = [('RQA_NP', os.path.join(D39, 'NP_X.npy')), ('RQA_D', os.path.join(D41, 'D_full_X.npy'))]
MS = (1, 3)
RS = (0.1, 0.3)
LMIN = 2
METRICS = ['RR', 'DET', 'Lmean', 'Lmax', 'ENTR', 'LAM', 'TT', 'Vmax']
FEAT_NAMES = [f'm{m}_r{r}_{k}' for m in MS for r in RS for k in METRICS]


# ---------------------------------------------------------------- 再帰行列と線
def embed(x, m):
    n = len(x) - (m - 1)
    return np.stack([x[k:k + n] for k in range(m)], 1)


def recurrence(x, m, r):
    v = embed(x, m)
    eps = r * x.std()
    d = np.max(np.abs(v[:, None, :] - v[None, :, :]), axis=2)
    R = (d <= eps).astype(np.int8)
    np.fill_diagonal(R, 0)
    return R


def runs(b):
    """0/1 の1次元配列の連続する1の長さ(numpy の連長)"""
    b = np.concatenate([[0], np.asarray(b, dtype=np.int8), [0]])
    dd = np.diff(b)
    return np.flatnonzero(dd == -1) - np.flatnonzero(dd == 1)


def lines_vec(R):
    n = R.shape[0]
    diag = np.concatenate([runs(np.diagonal(R, k)) for k in range(1, n)] or [np.zeros(0, int)])
    vert = np.concatenate([runs(R[:, j]) for j in range(n)])
    return diag.astype(int), vert.astype(int)


def lines_loop(R):
    """独立な実装: 純粋な Python の2重ループ"""
    n = R.shape[0]
    diag, vert = [], []
    for k in range(1, n):
        c = 0
        for i in range(n - k):
            if R[i, i + k]:
                c += 1
            else:
                if c:
                    diag.append(c)
                c = 0
        if c:
            diag.append(c)
    for j in range(n):
        c = 0
        for i in range(n):
            if R[i, j]:
                c += 1
            else:
                if c:
                    vert.append(c)
                c = 0
        if c:
            vert.append(c)
    return sorted(diag), sorted(vert)


def rqa(R):
    n = R.shape[0]
    diag, vert = lines_vec(R)
    n_up = int(np.triu(R, 1).sum())
    n_all = int(R.sum())
    RR = n_all / (n * (n - 1))
    dl = diag[diag >= LMIN]
    vl = vert[vert >= LMIN]
    DET = dl.sum() / n_up if n_up else 0.0
    Lmean = dl.mean() if len(dl) else 0.0
    Lmax = diag.max() if len(diag) else 0
    if len(dl):
        _, c = np.unique(dl, return_counts=True)
        p = c / c.sum()
        ENTR = float(-(p * np.log(p)).sum())
    else:
        ENTR = 0.0
    LAM = vl.sum() / n_all if n_all else 0.0
    TT = vl.mean() if len(vl) else 0.0
    Vmax = vert.max() if len(vert) else 0
    return [RR, DET, Lmean, Lmax, ENTR, LAM, TT, Vmax]


def rqa_features(X, log, name):
    n = X.shape[0]
    F = np.zeros((n, len(FEAT_NAMES)))
    ok_b = ok_c = True
    col = 0
    for m in MS:
        for r in RS:
            for i in range(n):
                R = recurrence(X[i], m, r)
                ok_c &= bool(np.array_equal(R, R.T)) and bool(np.all(np.diag(R) == 0))
                dv, vv = lines_vec(R)
                dl, vl = lines_loop(R)
                ok_b &= (sorted(dv.tolist()) == dl and sorted(vv.tolist()) == vl)
                ok_b &= (int(dv.sum()) == int(np.triu(R, 1).sum()) and int(vv.sum()) == int(R.sum()))
                F[i, col:col + 8] = rqa(R)
            col += 8
    ok_c &= bool(np.all((F[:, 0::8] >= 0) & (F[:, 0::8] <= 1)))
    ok_c &= bool(np.all((F[:, 1::8] >= 0) & (F[:, 1::8] <= 1) & (F[:, 5::8] >= 0) & (F[:, 5::8] <= 1)))
    log(f'  [{name}] 確認 (b) 線の数え方が numpy の連長と純粋な Python のループで全件・全4通り一致(線の長さの和 = 点の数も): {ok_b}')
    log(f'  [{name}] 確認 (c) 再帰行列が対称・対角0、RR・DET・LAM が [0, 1]: {ok_c}')
    if not (ok_b and ok_c):
        raise SystemExit('RQA の確認が合わない。止めて報告する')
    return F


# ---------------------------------------------------------------- 評価
def fold_job(F, tr, te, Yall):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F[tr])
    Ztr, Zte = np.nan_to_num(sc.transform(F[tr])), np.nan_to_num(sc.transform(F[te]))
    dec = np.zeros((Yall.shape[0], len(te)))
    for i in range(Yall.shape[0]):
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, Yall[i][tr])
        dec[i] = clf.decision_function(Zte)
    return dec


def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok_a = (len(meta) == 120 and int(meta.y.sum()) == 61 and len(m41) == 120
            and np.array_equal(m41.field_id.values, meta.field_id.values)
            and np.array_equal(m41.year.values, meta.year.values) and np.array_equal(m41.y.values, meta.y.values))
    log(f'  確認 (a) 件数 120・多収 61・段階41 の meta の順が段階39 と同じ: {ok_a}')
    if not ok_a:
        raise SystemExit('件数・クラス・meta の順が想定と違う。止めて報告する')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([137, i])) for i in range(P)]).reshape(P, 120)
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {'NP': ref}
    rows = []
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1))})

    for nm, path in CONFIGS:
        X = np.load(path).astype(np.float64)
        X = X.reshape(X.shape[0], -1)
        if X.shape != (120, 59) or not np.all(np.isfinite(X)) or np.any(X.std(1) == 0):
            raise SystemExit(f'{nm} の形・値が想定と違う: {X.shape}。止めて報告する')
        F = rqa_features(X, log, nm)
        fd = pd.DataFrame(F, columns=FEAT_NAMES)
        fd.insert(0, 'field_id', meta.field_id.values)
        fd.insert(1, 'year', meta.year.values)
        fd.to_csv(os.path.join(out_dir, f'features_{nm}.csv'), index=False, encoding='utf-8-sig')
        desc = pd.DataFrame(F, columns=FEAT_NAMES).describe().T
        log(f'  [{nm}] 特徴量の要約(ラベルなし)\n' + desc[['mean', 'std', 'min', 'max']].round(4).to_string())
        n_const = int(np.sum(F.std(0) == 0))
        log(f'  [{nm}] 全120件で一定の列: {n_const} / {F.shape[1]}')
        Fv = F[:, F.std(0) > 0]
        cm = np.corrcoef(Fv, rowvar=False)
        off = np.abs(cm[np.triu_indices_from(cm, 1)])
        log(f'  [{nm}] 特徴量どうしの |相関|(一定の列を除く): 中央値 {np.nanmedian(off):.3f}、0.9 超 {int(np.sum(off > 0.9))} / {len(off)} 組')

        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        tag = {'P': P, 'n': 120, 'feats': FEAT_NAMES}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            res = pickle.load(open(part, 'rb'))['res']
            log(f'  [{nm}] 途中結果を読み込んだ')
        else:
            t0 = time.time()
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(F, tr, te, Yall) for r, f, tr, te in sp)
            log(f'  [{nm}] 計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
            pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

        S = np.full((1, s6.N_REPEATS, 120), np.nan)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for j, ((r, f, tr, te), dec) in enumerate(zip(sp, res)):
            S[0, r, te] = dec[0]
            Yte = Yall[:, te]
            A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
            Bc[j] = a39.bacc_rows(dec, Yte)
        auc = np.nanmean(A[:, 0])
        null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
        p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        log(f'  [{nm}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
        if P:
            log(f'  [{nm}] 帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
        res_b[nm] = {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]}
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        rows.append({'config': nm, 'auc': auc, 'bacc': np.nanmean(Bc[:, 0]), 'n_perm': P,
                     'null_mean': np.nanmean(null[:, 1]) if P else np.nan,
                     'auc_null_q95': np.nanquantile(null[:, 1], .95) if P else np.nan,
                     'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'W_pooled': (C * same).sum() / (Nn * same).sum(),
                     'B_pooled': (C * between).sum() / (Nn * between).sum()})
        Sm[nm] = S.mean(axis=(0, 1))

        # 参考: 全120件で学習した LR の標準化係数(記述)
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        Z = np.nan_to_num(StandardScaler().fit_transform(F))
        coef = LogisticRegression(C=1.0, max_iter=5000).fit(Z, y).coef_[0]
        cf = pd.DataFrame({'feature': FEAT_NAMES, 'coef_std': coef}).sort_values('coef_std', key=np.abs, ascending=False)
        cf.to_csv(os.path.join(out_dir, f'coef_all120_{nm}.csv'), index=False, encoding='utf-8-sig')
        log(f'  [{nm}] 参考: 全120件の LR の標準化係数(|係数| の大きい順、上位8)\n' + cf.head(8).round(3).to_string(index=False))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('RQA_NP', 'NP'), ('RQA_D', 'NP'), ('RQA_NP', 'RQA_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('HMM_NP', 'A107/scores_HMM_NP.npy'),
                      ('MIL_GB', 'A108/scores_MIL_GB.npy'), ('TDA_NP', 'A110/scores_TDA_NP.npy'),
                      ('OP_NP', 'A115/scores_OP_NP.npy')]:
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
    log(f'A116({args.part})  設定は plan_queue.md の Q-137')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
