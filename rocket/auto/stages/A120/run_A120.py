"""
A120(AEXP-120): A108 の多インスタンス学習 MIL_GB に、イベントの前後の文脈の特徴量4個を加える(Q-141、探索(事後)、計算の前に plan_queue.md に記入)。

  インスタンス  A108 と同じ(段階39 の day_table のイベント、NP の日が1日以上ある雨のイベント)
  特徴量        A108 の7個(rise, d1, d2, d3, n_post, t_end, rain_len)
                + gap_prev  = t_start − 前のイベントの t_end − 1(最初のイベントは max(t_start, 1) − 1。試運転で窓の前に始まるイベントがあり直した)
                + gap_next  = 次のイベントの t_start − t_end − 1(最後のイベントは 59 − t_end)
                + dsum_prev = 前のイベントの d1 + d2 + d3(無ければ0)
                + dsum_next = 次のイベントの d1 + d2 + d3(無ければ0)
  学習          A108 の MIL_GB と同じ(HistGradientBoosting 設定固定、重み 1 / 袋のインスタンスの数、袋は決定関数の平均)
  評価          make_splits(y, muniCd, 5, 20, 0)。置換1000回は A108 と同じ default_rng([129, i])
  差            MIL_GBC − NP(段階39 の保存スコア、主)、MIL_GBC − MIL_GB(A108 の保存スコア、記述)
  参考          MIL_GB(A108 の null)と MIL_GBC の同時の帰無の最大値による single-step max-T

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A120/run_A120.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A120/run_A120.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A120/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A108'))
import run_A039 as a39  # noqa: E402
import run_A108 as a108  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A120')
OUT_A108 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A108')
FEATS = a108.FEATS + ['gap_prev', 'gap_next', 'dsum_prev', 'dsum_next']


def make_gb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                          l2_regularization=0.0, early_stopping=False, random_state=0)


def context_vec(F7, bag, E):
    """ベクトル化(pandas の並べ替え)で4列を作る"""
    df = pd.DataFrame({'bag': bag, 'ts': E.t_start.values, 'te': E.t_end.values,
                       'ds': F7[:, 1:4].sum(axis=1), 'i': np.arange(len(bag))})
    df = df.sort_values(['bag', 'ts']).reset_index(drop=True)
    first = df.bag != df.bag.shift(1)
    last = df.bag != df.bag.shift(-1)
    gp = np.where(first, np.maximum(df.ts, 1) - 1, df.ts - df.te.shift(1) - 1)
    gn = np.where(last, 59 - df.te, df.ts.shift(-1) - df.te - 1)
    dp = np.where(first, 0.0, df.ds.shift(1))
    dn = np.where(last, 0.0, df.ds.shift(-1))
    C = np.zeros((len(bag), 4))
    C[df.i.values] = np.c_[gp, gn, dp, dn]
    return C


def context_loop(F7, bag, E):
    """確認用の独立な実装: 件ごとに辞書でイベントを集め、純 Python で前後をたどる"""
    ts = [int(v) for v in E.t_start.values]
    te = [int(v) for v in E.t_end.values]
    by = {}
    for e in range(len(bag)):
        by.setdefault(int(bag[e]), []).append(e)
    C = [[0.0] * 4 for _ in range(len(bag))]
    for b, evs in by.items():
        evs = sorted(evs, key=lambda e: ts[e])
        for k, e in enumerate(evs):
            if k == 0:
                gp, dp = max(ts[e], 1) - 1, 0.0
            else:
                q = evs[k - 1]
                gp, dp = ts[e] - te[q] - 1, float(F7[q, 1] + F7[q, 2] + F7[q, 3])
            if k == len(evs) - 1:
                gn, dn = 59 - te[e], 0.0
            else:
                q = evs[k + 1]
                gn, dn = ts[q] - te[e] - 1, float(F7[q, 1] + F7[q, 2] + F7[q, 3])
            C[e] = [gp, gn, dp, dn]
    return np.array(C, dtype=float)


def build(log):
    F7, bag, E, meta = a108.build_instances(log)       # 確認 (b) は中の assert
    C = context_vec(F7, bag, E)
    C2 = context_loop(F7, bag, E)
    ok_c1 = np.allclose(C, C2, rtol=0, atol=1e-12)
    ok_c2 = bool((C[:, :2] >= 0).all())
    # 各件で gap_next(k) = gap_prev(k + 1)
    ok_c3 = True
    for b in np.unique(bag):
        idx = np.flatnonzero(bag == b)
        idx = idx[np.argsort(E.t_start.values[idx])]
        if not np.array_equal(C[idx[:-1], 1], C[idx[1:], 0]):
            ok_c3 = False
    log(f'  確認 (c) 2つの実装の4列が一致 {ok_c1}、gap ≥ 0 {ok_c2}、gap_next(k) = gap_prev(k+1) {ok_c3}')
    if not (ok_c1 and ok_c2 and ok_c3):
        raise SystemExit('文脈の特徴量の確認が通らない。止めて報告する')
    return np.c_[F7, C], bag, E, meta


def fold_job(F, bag, tr, te, Yall):
    warnings.filterwarnings('ignore')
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
        model = make_gb().fit(Ftr, Yall[i][btr], sample_weight=w)
        s = model.decision_function(Fte)
        tot = np.bincount(idx, weights=s, minlength=len(te))
        dec[i] = np.where(ncnt > 0, tot / np.maximum(ncnt, 1), 0.0)
    return dec


def run_cfg(nm, F, bag, sp, Yall, out_dir, log, tag):
    from joblib import Parallel, delayed
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
        log(f'\n[{nm}] 途中結果を読み込んだ')
        return pickle.load(open(part, 'rb'))['res']
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(F, bag, tr, te, Yall) for r, f, tr, te in sp)
    log(f'\n[{nm}] 計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
    pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))
    return res


def collect(res, sp, Yall, P):
    S = np.full((1, s6.N_REPEATS, 120), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for j, ((r, f, tr, te), dec) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
        Bc[j] = a39.bacc_rows(dec, Yte)
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
    return S, np.nanmean(A[:, 0]), np.nanmean(Bc[:, 0]), null


def evaluate(log, out_dir, P, n_boot):
    F, bag, E, meta = build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 件数 120・多収 61: True')
    y = meta.y.values.astype(int)
    log('  加えた特徴量の要約(ラベルなし)\n' + pd.DataFrame(F[:, 7:], columns=FEATS[7:]).describe().round(4).to_string())
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([129, i])) for i in range(P)]).reshape(P, 120)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]

    # 確認 (d): A108 の MIL_GB(7特徴)を同じコードで観測だけ再計算し、保存値と一致
    sm108 = pd.read_csv(os.path.join(OUT_A108, 'summary.csv'))
    auc108 = float(sm108.loc[sm108.config == 'MIL_GB', 'auc'].iloc[0])
    res7 = run_cfg('MIL_GB_recheck', F[:, :7], bag, sp, y[None, :], out_dir, log, {'P': 0, 'n': 120, 'f': 7})
    _, auc7, _, _ = collect(res7, sp, y[None, :], 0)
    ok_d = abs(auc7 - auc108) < 1e-9
    log(f'  確認 (d) MIL_GB の再計算 {auc7:.6f}、A108 の保存値 {auc108:.6f}、一致 {ok_d}')
    if not ok_d:
        raise SystemExit('A108 の MIL_GB が再現しない。止めて報告する')

    nm = 'MIL_GBC'
    res = run_cfg(nm, F, bag, sp, Yall, out_dir, log, {'P': P, 'n': 120, 'feats': FEATS, 'n_inst': len(E)})
    S, auc, bacc, null = collect(res, sp, Yall, P)
    p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    log(f'  全体 AUC {auc:.4f}  bacc {bacc:.4f}')
    log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
    np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S108 = np.load(os.path.join(OUT_A108, 'scores_MIL_GB.npy'))
    res_b = {'NP': ref,
             nm: {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]},
             'MIL_GB': {'S': np.repeat(S108, nref, axis=0), 'seed': [{'all_auc': auc108}]}}
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
    row = {'config': nm, 'auc': auc, 'bacc': bacc, 'n_perm': P,
           'null_mean': np.nanmean(null[:, 1]) if P else np.nan,
           'auc_null_q95': np.nanquantile(null[:, 1], .95) if P else np.nan,
           'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
           'W_pooled': (C * same).sum() / (Nn * same).sum(),
           'B_pooled': (C * between).sum() / (Nn * between).sum()}

    # 参考: 同じ置換の MIL_GB の帰無と合わせた single-step max-T(置換の p としては数えない)
    if P == 1000:
        n108 = np.load(os.path.join(OUT_A108, 'null_MIL_GB.npy'))
        mx = np.maximum(n108[:, 1], null[:, 1])
        row['p_maxT_2'] = (int(np.sum(mx >= auc)) + 1) / (P + 1)
        row['null_corr_with_MIL_GB'] = float(np.corrcoef(n108[:, 1], null[:, 1])[0, 1])
        log(f'  参考 max-T(MIL_GB・MIL_GBC): p {row["p_maxT_2"]:.4f}、帰無の AUC の相関 {row["null_corr_with_MIL_GB"]:.3f}')
    sm = pd.DataFrame([row])
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 参考: 全120件で学習した MIL_GBC の置換重要度(学習データの上、記述)
    from sklearn.inspection import permutation_importance
    nev = np.bincount(bag, minlength=120)
    w = 1.0 / nev[bag]
    gb = make_gb().fit(F, y[bag], sample_weight=w)
    pim = permutation_importance(gb, F, y[bag], scoring='roc_auc', n_repeats=20, random_state=0, sample_weight=w)
    imp = pd.DataFrame({'feature': FEATS, 'importance_mean': pim.importances_mean, 'importance_sd': pim.importances_std})
    imp.to_csv(os.path.join(out_dir, 'perm_importance_all120.csv'), index=False, encoding='utf-8-sig')
    log('\n[参考: 全120件の MIL_GBC の置換重要度(学習データの上)]\n' + imp.round(4).to_string(index=False))

    dd, _ = s39.diffs(res_b, [(nm, 'NP'), (nm, 'MIL_GB')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GB': S108.mean(axis=(0, 1)), nm: S.mean(axis=(0, 1))})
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
    log(f'A120({args.part})  設定は plan_queue.md の Q-141')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
