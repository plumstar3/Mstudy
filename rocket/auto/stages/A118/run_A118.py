"""
A118(AEXP-118): 可視グラフ(visibility graph)の次数の特徴量(Q-139、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。(120, 59)
  グラフ    系列 x と −x のそれぞれに、自然可視グラフ NVG と水平可視グラフ HVG。4通り
            NVG: i < j が辺 ⇔ i < n < j のすべてで (直線の値) − x_n > EPS
            HVG: i < j が辺 ⇔ i < n < j のすべてで min(x_i, x_j) − x_n > EPS
            EPS = 1e-10(値は 1e-3 程度の大きさ。浮動小数点の丸めで境目が揺れないように、ほぼ同じ値は「見えない」とする)
  特徴量    各4通りで12個 = 48個: 次数の平均・SD・最大・エントロピー、局所クラスター係数の平均、
            次数 ≤2・3・4・5・6〜7・≥8 の割合、k_out と k_in の分布の KL
  分類器    StandardScaler(学習 fold で fit)→ LogisticRegression(C = 1)。固定(A110・A115・A116 と同じ器)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([139, i]))
  差        VG_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A118/run_A118.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A118/run_A118.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A118/(試運転は trial/)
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
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A118')
CONFIGS = [('VG_NP', os.path.join(D39, 'NP_X.npy')), ('VG_D', os.path.join(D41, 'D_full_X.npy'))]
EPS = 1e-10
SIGNS = [('pos', 1.0), ('neg', -1.0)]
GRAPHS = ['NVG', 'HVG']
METRICS = ['kmean', 'ksd', 'kmax', 'kent', 'clust', 'f_le2', 'f_3', 'f_4', 'f_5', 'f_6_7', 'f_ge8', 'kl_outin']
FEAT_NAMES = [f'{s}_{g}_{k}' for s, _ in SIGNS for g in GRAPHS for k in METRICS]


# ---------------------------------------------------------------- 可視グラフ
def adj_vec(x, kind):
    """ベクトル化した実装: 各 i について (j, n) の行列で条件を一度に判定"""
    n = len(x)
    A = np.zeros((n, n), dtype=np.int8)
    idx = np.arange(n)
    for i in range(n - 1):
        js = idx[i + 1:]
        if kind == 'NVG':
            # 直線 i→j の n での値 − x_n = (s_j − s_n)(n − i)、s = (x − x_i)/(t − i)
            s = (x[js] - x[i]) / (js - i)
            M = (s[:, None] - s[None, :]) * (js - i)[None, :]
        else:
            M = np.minimum(x[i], x[js])[:, None] - x[js][None, :]
        between = js[None, :] < js[:, None]          # n が i と j の間
        ok = np.all((M > EPS) | ~between, axis=1)
        A[i, js[ok]] = 1
    return A | A.T


def adj_loop(x, kind):
    """独立な実装: 純粋な Python の3重ループ(直線の式をそのまま使う)"""
    n = len(x)
    A = np.zeros((n, n), dtype=np.int8)
    xs = [float(v) for v in x]
    for i in range(n):
        for j in range(i + 1, n):
            vis = True
            for m in range(i + 1, j):
                if kind == 'NVG':
                    line = xs[i] + (xs[j] - xs[i]) * (m - i) / (j - i)
                    if not (line - xs[m] > EPS):
                        vis = False
                        break
                else:
                    if not (min(xs[i], xs[j]) - xs[m] > EPS):
                        vis = False
                        break
            if vis:
                A[i, j] = A[j, i] = 1
    return A


def graph_feats(A):
    n = A.shape[0]
    k = A.sum(1).astype(float)
    k_out = np.triu(A, 1).sum(1)
    k_in = np.tril(A, -1).sum(1)
    _, c = np.unique(k, return_counts=True)
    p = c / c.sum()
    kent = float(-(p * np.log(p)).sum())
    Af = A.astype(float)
    tri = np.diag(Af @ Af @ Af) / 2
    denom = k * (k - 1) / 2
    clust = np.where(denom > 0, tri / np.where(denom > 0, denom, 1), 0.0).mean()
    fr = [np.mean(k <= 2), np.mean(k == 3), np.mean(k == 4), np.mean(k == 5),
          np.mean((k >= 6) & (k <= 7)), np.mean(k >= 8)]
    kmx = int(max(k_out.max(), k_in.max()))
    po = np.bincount(k_out, minlength=kmx + 1) + 0.5
    pi = np.bincount(k_in, minlength=kmx + 1) + 0.5
    po, pi = po / po.sum(), pi / pi.sum()
    kl = float((po * np.log(po / pi)).sum())
    return [k.mean(), k.std(), k.max(), kent, clust] + fr + [kl], k_out, k_in, k


def vg_features(X, log, name):
    n = X.shape[0]
    F = np.zeros((n, len(FEAT_NAMES)))
    ok_b = ok_c = True
    n_edges = {}
    for si, (sn, sg) in enumerate(SIGNS):
        for gi, g in enumerate(GRAPHS):
            col = (si * len(GRAPHS) + gi) * len(METRICS)
            ne = []
            for i in range(n):
                x = sg * X[i]
                A = adj_vec(x, g)
                ok_b &= bool(np.array_equal(A, adj_loop(x, g)))
                ok_c &= bool(np.array_equal(A, A.T)) and bool(np.all(np.diag(A) == 0))
                ok_c &= bool(np.all(np.diagonal(A, 1) == 1))
                if g == 'HVG':
                    An = adj_vec(x, 'NVG')
                    ok_c &= bool(np.all(An[A == 1] == 1))
                f, ko, ki, k = graph_feats(A)
                ok_c &= bool(np.array_equal(ko + ki, k.astype(int)))
                F[i, col:col + len(METRICS)] = f
                ne.append(int(A.sum() // 2))
            n_edges[f'{sn}_{g}'] = (np.mean(ne), np.min(ne), np.max(ne))
    log(f'  [{name}] 確認 (b) 隣接行列がベクトル化と純粋な Python の3重ループで全件・全4通り一致: {ok_b}')
    log(f'  [{name}] 確認 (c) 対称・対角0・隣り合う日は辺、HVG ⊆ NVG、k_out + k_in = 次数: {ok_c}')
    for kk, v in n_edges.items():
        log(f'  [{name}] 辺の数 {kk}: 平均 {v[0]:.1f}(最小 {v[1]}、最大 {v[2]})')
    if not (ok_b and ok_c):
        raise SystemExit('可視グラフの確認が合わない。止めて報告する')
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
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([139, i])) for i in range(P)]).reshape(P, 120)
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
        t0 = time.time()
        F = vg_features(X, log, nm)
        log(f'  [{nm}] 特徴量の計算 {time.time() - t0:.0f} 秒')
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
    dd, _ = s39.diffs(res_b, [('VG_NP', 'NP'), ('VG_D', 'NP'), ('VG_NP', 'VG_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('HMM_NP', 'A107/scores_HMM_NP.npy'),
                      ('MIL_GB', 'A108/scores_MIL_GB.npy'), ('TDA_NP', 'A110/scores_TDA_NP.npy'),
                      ('OP_NP', 'A115/scores_OP_NP.npy'), ('RQA_NP', 'A116/scores_RQA_NP.npy')]:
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
    log(f'A118({args.part})  設定は plan_queue.md の Q-139')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
