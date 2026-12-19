"""
A117(AEXP-117): 層の中のペアの差から学ぶランキング(RankRLS)(Q-138、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。(120, 1, 59)
  特徴量    段階6 の fold_features('minirocket', seed, X, sp)(学習 fold で MiniRocket と StandardScaler(with_mean=False))。乱数 0〜9
  学習      学習 fold の同じ市町村×年の中の (多収 i, 低収 j) の全組の差 d = z_i − z_j に、目標 1・切片なしの Ridge。
            双対で解く(G = A K Aᵀ)。alpha は BASE_ALPHAS × 組の数 から、組の効率的な LOO 誤差(sklearn の RidgeCV と同じ)で選ぶ
  スコア    テストの件ごとに z·w(テストでは層を使わない)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([138, i]))。置換では組を作り直す
  差        PW_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A117/run_A117.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A117/run_A117.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A117/(試運転は trial/)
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
from joblib import Parallel, delayed  # noqa: E402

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
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A117')
CONFIGS = [('PW_NP', os.path.join(D39, 'NP_X.npy')), ('PW_D', os.path.join(D41, 'D_full_X.npy'))]
BASE_ALPHAS = np.asarray(s6.BASE_ALPHAS)


# ---------------------------------------------------------------- 組と双対の Ridge
def make_pairs(y_tr, g_tr):
    """同じ層の中の (多収, 低収) の全組。並びは層の名前 → 多収の位置 → 低収の位置の順(置換で数は変わらない)。"""
    I, J = [], []
    for k in sorted(set(g_tr)):
        idx = np.flatnonzero(g_tr == k)
        hi = idx[y_tr[idx] == 1]
        lo = idx[y_tr[idx] == 0]
        for i in hi:
            for j in lo:
                I.append(i)
                J.append(j)
    return np.asarray(I, int), np.asarray(J, int)


def rankrls_batch(K, Kt, IJ, alphas):
    """IJ: 行ごとの (I, J)(組の数はすべて同じ)。戻り値: 決定関数 (m, n_te)、alpha (m,)、あいまいな行 (m,)。"""
    I = np.stack([x[0] for x in IJ])
    J = np.stack([x[1] for x in IJ])
    m, npair = I.shape
    G = (K[I[:, :, None], I[:, None, :]] - K[I[:, :, None], J[:, None, :]]
         - K[J[:, :, None], I[:, None, :]] + K[J[:, :, None], J[:, None, :]])
    ev, Q = np.linalg.eigh(G)
    QTt = Q.sum(1)                      # Qᵀ 1  (m, npair)
    Q2 = Q ** 2
    scores, coefs = [], []
    for a in alphas:
        wv = 1.0 / (ev + a)
        c = np.einsum('mij,mj->mi', Q, wv * QTt)
        dg = np.einsum('mij,mj->mi', Q2, wv)
        scores.append(-((c / dg) ** 2).mean(1))
        coefs.append(c)
    scores = np.stack(scores, 1)
    best = scores.argmax(1)
    srt = np.sort(scores, 1)
    unsure = np.abs(srt[:, -1] - srt[:, -2]) <= 1e-9 * np.abs(srt[:, -1])
    c = np.stack(coefs, 1)[np.arange(m), best]               # (m, npair)
    KtI = Kt[:, I].transpose(1, 0, 2)                         # (m, n_te, npair)
    KtJ = Kt[:, J].transpose(1, 0, 2)
    dec = np.einsum('mtk,mk->mt', KtI - KtJ, c)
    return dec, alphas[best], unsure


def sk_fit(Ftr, Fte, I, J, alphas):
    from sklearn.linear_model import Ridge, RidgeCV
    D = Ftr[I] - Ftr[J]
    t = np.ones(len(I))
    a = RidgeCV(alphas=alphas, fit_intercept=False).fit(D, t).alpha_
    w = Ridge(alpha=a, fit_intercept=False).fit(D, t).coef_
    return Fte @ w, a


def fold_job(Ftr, Fte, tr, g, Yall, n_check):
    g_tr = g[tr]
    IJ = [make_pairs(Yall[i][tr], g_tr) for i in range(Yall.shape[0])]
    npair = len(IJ[0][0])
    assert npair > 0 and all(len(x[0]) == npair for x in IJ)
    alphas = BASE_ALPHAS * npair
    K = Ftr @ Ftr.T
    Kt = Fte @ Ftr.T
    parts = [rankrls_batch(K, Kt, IJ[i:i + 100], alphas) for i in range(0, len(IJ), 100)]
    dec, al, unsure = (np.concatenate([p_[k] for p_ in parts]) for k in range(3))
    max_dev, al_ok = 0.0, True
    for j in range(min(n_check, len(IJ))):
        d_sk, a_sk = sk_fit(Ftr, Fte, IJ[j][0], IJ[j][1], alphas)
        max_dev = max(max_dev, float(np.abs(d_sk - dec[j]).max() / (np.abs(d_sk).max() + 1e-12)))
        al_ok &= bool(np.isclose(a_sk, al[j]))
    redo = np.flatnonzero(unsure)
    for j in redo:
        dec[j], al[j] = sk_fit(Ftr, Fte, IJ[j][0], IJ[j][1], alphas)
    return dec, al / npair, max_dev, al_ok, len(redo), npair


# ---------------------------------------------------------------- 評価
def run_config(nm, X, meta, sp, seeds, PI, g, log, out_dir):
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'seeds': seeds, 'P': len(PI), 'n': len(meta)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values.astype(int)
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, seed_rows = [], []
    for si, seed in enumerate(seeds):
        t0 = time.time()
        feats = s6.fold_features('minirocket', seed, X, sp)
        n_check = 3 if si == 0 else 1
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(Ftr, Fte, tr, g, Yall, n_check)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        del feats
        max_dev = max(x[2] for x in res)
        al_ok = all(x[3] for x in res)
        n_redo = sum(x[4] for x in res)
        npairs = [x[5] for x in res]
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'{nm} 乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
            S[si, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
            Bc[k] = a39.bacc_rows(dec, Yte)
        alpha_max = np.mean([np.isclose(x[1][0], BASE_ALPHAS[-1]) for x in res])
        alpha_min = np.mean([np.isclose(x[1][0], BASE_ALPHAS[0]) for x in res])
        alpha_max_perm = np.mean([np.isclose(x[1][1:], BASE_ALPHAS[-1]).mean() for x in res]) if P else np.nan
        row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': alpha_max, 'alpha_at_min': alpha_min, 'alpha_at_max_perm': alpha_max_perm,
               'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': n_redo,
               'n_pair_min': min(npairs), 'n_pair_max': max(npairs)}
        seed_rows.append(row)
        nulls.append(np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2)))
        log(f'    {nm} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  alpha 上限 {alpha_max:.2f} 下限 {alpha_min:.2f}'
            f'(置換の上限 {alpha_max_perm:.2f})  組の数 {min(npairs)}〜{max(npairs)}  sklearn との最大相対差 {max_dev:.1e}・'
            f'学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    null = np.mean(np.stack(nulls), 0)
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    out = {'S': S, 'seed': seed_rows, 'null': null}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def evaluate(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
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
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([138, i])) for i in range(P)]).reshape(P, 120)
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    log(f'  確認 (c) 置換は市町村×年の中だけで並べ替える(全 {P} 回): {ok_g}')
    if not ok_g:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')
    I, J = make_pairs(y, g)
    log(f'  記述: 全120件の層の中の (多収, 低収) の組 {len(I)} 組(層 {len(set(g))} 個)')

    ref = a39.load_ref(seeds)
    res_b = {'NP': ref}
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    C, Nn = s27.pair_sums(ref['S'], meta, sp)
    rows.append({'config': 'NP(段階39、保存値)', 'auc': np.mean([r['all_auc'] for r in ref['seed']]),
                 'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()})
    seed_all = []
    for nm, path in CONFIGS:
        X = np.load(path).astype(np.float64)
        if X.shape != (120, 1, 59) or not np.all(np.isfinite(X)):
            raise SystemExit(f'{nm} の形・値が想定と違う: {X.shape}。止めて報告する')
        log(f'\n[{nm}]')
        out = run_config(nm, X, meta, sp, seeds, PI, g, log, out_dir)
        res_b[nm] = out
        seed_all += out['seed']
        auc = float(np.mean([r['all_auc'] for r in out['seed']]))
        null = out['null']
        p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1) if P else np.nan
        lo, hi = a39.wilson(p, P) if P else (np.nan, np.nan)
        C, Nn = s27.pair_sums(out['S'], meta, sp)
        rows.append({'config': nm, 'auc': auc, 'seed_min': min(r['all_auc'] for r in out['seed']),
                     'seed_max': max(r['all_auc'] for r in out['seed']),
                     'bacc_ref': float(np.mean([r['all_bacc'] for r in out['seed']])), 'n_perm': P,
                     'null_mean': float(np.nanmean(null[:, 1])) if P else np.nan,
                     'auc_null_q95': float(np.nanquantile(null[:, 1], .95)) if P else np.nan,
                     'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05 if P else np.nan,
                     'W_pooled': (C * same).sum() / (Nn * same).sum(),
                     'B_pooled': (C * between).sum() / (Nn * between).sum(),
                     'alpha_at_max': float(np.mean([r['alpha_at_max'] for r in out['seed']])),
                     'alpha_at_min': float(np.mean([r['alpha_at_min'] for r in out['seed']]))})
        if P:
            log(f'  [{nm}] 全体 AUC {auc:.4f}、帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、'
                f'p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'scores_{nm}.npy'), out['S'])
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(seed_all).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ](W・B は記述、bacc はしきい値0 で参考)\n' + sm.round(4).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('PW_NP', 'NP'), ('PW_D', 'NP'), ('PW_NP', 'PW_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({nm: res_b[nm]['S'].mean(axis=(0, 1)) for nm in ['NP', 'PW_NP', 'PW_D']})
    for nm, fpath in [('MIL_GB', 'A108/scores_MIL_GB.npy'), ('TDA_NP', 'A110/scores_TDA_NP.npy')]:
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
    log(f'A117({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-138')
    if args.part == 'trial':
        evaluate(log, out_dir, [0], 20, 100)
    else:
        evaluate(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
