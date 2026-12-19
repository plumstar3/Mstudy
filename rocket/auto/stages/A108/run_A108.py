"""
A108(AEXP-108): 雨のイベントを1件ずつのインスタンスにした多インスタンス学習(MIL)(Q-129、事前に決定、計算の前に plan_queue.md に記入)。

  インスタンス  段階39 の day_table のイベント(NP の日が1日以上ある雨のイベント)。特徴量7個:
                上昇量 r、雨の後 j = 1・2・3 日目の減少 d1・d2・d3(無ければ0)、NP の日数、t_end、雨の日の続いた日数
  学習          袋(圃場×年)のラベルをすべてのインスタンスに付け、重み 1 / (袋のインスタンスの数) で学習
                MIL_GB(主): HistGradientBoostingClassifier(max_iter=100, lr=0.05, max_depth=3, min_samples_leaf=20, early_stopping=False)
                MIL_LR(副): StandardScaler → LogisticRegression(C = 1)
  袋のスコア    袋のインスタンスの決定関数の平均(イベントが無い袋は0)
  評価          make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([129, i]))。置換でも学習し直す
  差            MIL_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A108/run_A108.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A108/run_A108.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A108/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'                     # 並列のプロセスの中で HGB のスレッドを増やさない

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
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A108')
FEATS = ['rise', 'd1', 'd2', 'd3', 'n_post', 't_end', 'rain_len']
CONFIGS = ['MIL_GB', 'MIL_LR']


def make_model(nm):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if nm == 'MIL_GB':
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                              l2_regularization=0.0, early_stopping=False, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def fit_w(model, F, yi, w):
    if hasattr(model, 'steps'):
        model.fit(F, yi, logisticregression__sample_weight=w)
    else:
        model.fit(F, yi, sample_weight=w)
    return model


def build_instances(log):
    D, E, NP, RISE, meta = s39.day_table(log)          # 確認 (a) は day_table の中の assert
    n = len(meta)
    key = {(f, y): i for i, (f, y) in enumerate(zip(meta.field_id, meta.year))}
    bag = np.array([key[(f, y)] for f, y in zip(E.field_id, E.year)])
    F = np.zeros((len(E), len(FEATS)))
    F[:, 0] = E.rise.values
    for _, r in D.iterrows():
        F[int(r.ev), int(r.j)] = r.d                    # 列 1〜3 = j 1〜3
    F[:, 4] = E.n_post_days.values
    F[:, 5] = E.t_end.values
    F[:, 6] = (E.t_end - E.t_start + 1).values
    # 確認 (b): d1〜d3 を日に戻すと NP
    rb = np.zeros_like(NP)
    for e in range(len(E)):
        for j in range(1, 4):
            t = int(E.t_end.iloc[e]) + j
            if 1 <= t <= 59 and F[e, j] != 0:
                rb[bag[e], t - 1] += F[e, j]
    ok_b = np.allclose(rb, NP, rtol=0, atol=1e-12)
    log(f'  確認 (b) 特徴量 d1〜d3 を日に戻すと NP と一致: {ok_b}')
    if not ok_b:
        raise SystemExit('d1〜d3 が NP と一致しない。止めて報告する')
    return F, bag, E, meta


def fold_job(nm, F, bag, tr, te, Yall):
    warnings.filterwarnings('ignore')                   # 子プロセスの scipy の警告(結果には関係しない)
    trm = np.isin(bag, tr)
    tem = np.isin(bag, te)
    Ftr, btr = F[trm], bag[trm]
    Fte, bte = F[tem], bag[tem]
    cnt = np.bincount(btr, minlength=bag.max() + 1)
    w = 1.0 / cnt[btr]
    pos = {b: k for k, b in enumerate(te)}
    idx = np.array([pos[b] for b in bte], dtype=int)
    ncnt = np.bincount(idx, minlength=len(te))
    m = Yall.shape[0]
    dec = np.zeros((m, len(te)))
    for i in range(m):
        yi = Yall[i][btr]
        model = fit_w(make_model(nm), Ftr, yi, w)
        s = model.decision_function(Fte)
        tot = np.bincount(idx, weights=s, minlength=len(te))
        dec[i] = np.where(ncnt > 0, tot / np.maximum(ncnt, 1), 0.0)
    return dec


def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    F, bag, E, meta = build_instances(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (c) 件数 120・多収 61: True')
    y = meta.y.values.astype(int)
    nev = np.bincount(bag, minlength=120)
    log(f'  イベント(インスタンス){len(E)} 個。袋ごと: 平均 {nev.mean():.2f}、範囲 {nev.min()}〜{nev.max()}、0個の袋 {int((nev == 0).sum())}')
    log('  特徴量の要約(ラベルなし)\n' + pd.DataFrame(F, columns=FEATS).describe().round(4).to_string())
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([129, i])) for i in range(P)]).reshape(P, 120)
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

    for nm in CONFIGS:
        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        tag = {'P': P, 'n': 120, 'feats': FEATS, 'n_inst': len(E)}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            res = pickle.load(open(part, 'rb'))['res']
            log(f'\n[{nm}] 途中結果を読み込んだ')
        else:
            t0 = time.time()
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(nm, F, bag, tr, te, Yall) for r, f, tr, te in sp)
            log(f'\n[{nm}] 計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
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
        log(f'  全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
        if P:
            log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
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

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 参考: 全120件で学習した MIL_GB の置換重要度(インスタンス単位、学習データの上、記述)
    from sklearn.inspection import permutation_importance
    w = 1.0 / nev[bag]
    gb = fit_w(make_model('MIL_GB'), F, y[bag], w)
    pim = permutation_importance(gb, F, y[bag], scoring='roc_auc', n_repeats=20, random_state=0, sample_weight=w)
    imp = pd.DataFrame({'feature': FEATS, 'importance_mean': pim.importances_mean, 'importance_sd': pim.importances_std})
    imp.to_csv(os.path.join(out_dir, 'perm_importance_all120.csv'), index=False, encoding='utf-8-sig')
    log('\n[参考: 全120件の MIL_GB の置換重要度(学習データの上、インスタンスの AUC の低下)]\n' + imp.round(4).to_string(index=False))

    dd, _ = s39.diffs(res_b, [('MIL_GB', 'NP'), ('MIL_LR', 'NP'), ('MIL_GB', 'MIL_LR')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('HMM_NP', 'A107/scores_HMM_NP.npy')]:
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
    log(f'A108({args.part})  設定は plan_queue.md の Q-129')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
