"""
A095(AEXP-095): パス・シグネチャの特徴量で分類(Q-117、計算の前に plan_queue.md に記入)。

  経路      x_k = 100 · Σ_{j ≤ k} v_j(x_0 = 0 を先頭に、60点)、時間 t_k = k / 59、lead-lag で (t, x_lead, x_lag)
  窓        元の60点の添字で二分: 全体・半分2つ・4分の1 4つ(境の点は両方に入れる)= 7窓
  特徴量    窓ごとに深さ4の打ち切りシグネチャ(先頭の1を除く 3 + 9 + 27 + 81 = 120 次元)→ 840 次元。
            区分線形の経路として Chen の恒等式で numpy で計算(自作)。ラベルは使わない
  分類      学習 fold だけで StandardScaler → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)。
            make_splits(y, muniCd, 5, 20, 0)。観測と置換1000回(市町村×年の中、default_rng([117, i]))を
            A039 の fold_job でまとめて解き sklearn と照合
  差        SIG_x − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ2000回

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A095/run_A095.py --part features   (特徴量を作って保存)
  auto/venv_auto/Scripts/python auto/stages/A095/run_A095.py --part check   (esig 1.0.0 と照合)
  venv_rocket/Scripts/python auto/stages/A095/run_A095.py --part trial      (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A095/run_A095.py --part main       (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A095/(試運転は trial/)、特徴量は rocket/auto/data/A095/
"""
import argparse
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
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A095')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A095')
INPUTS = ['NP', 'D']          # NP が主
SCALE = 100.0
DEPTH = 4
WINDOWS = [(0, 59), (0, 29), (29, 59), (0, 14), (14, 29), (29, 44), (44, 59)]   # 60点の添字、両端を含む


# ---------------------------------------------------------------- シグネチャ(numpy、自作)
def signature(paths, depth=DEPTH):
    """paths: (n, L, d) の区分線形の経路。先頭の1を除く深さ depth までのシグネチャ (n, d + d² + … + d^depth)。
    線分の増分 a のシグネチャ exp(a) = (1, a, a⊗a/2!, …) を Chen の恒等式で順に掛ける。並びは語の辞書順(行優先)"""
    assert depth == 4
    n, L, d = paths.shape
    inc = np.diff(paths, axis=1)
    S1 = np.zeros((n, d))
    S2 = np.zeros((n, d, d))
    S3 = np.zeros((n, d, d, d))
    S4 = np.zeros((n, d, d, d, d))
    for s in range(L - 1):
        a = inc[:, s]
        E2 = np.einsum('ni,nj->nij', a, a) / 2
        E3 = np.einsum('nij,nk->nijk', E2, a) / 3
        E4 = np.einsum('nijk,nl->nijkl', E3, a) / 4
        S4 = (S4 + np.einsum('nijk,nl->nijkl', S3, a) + np.einsum('nij,nkl->nijkl', S2, E2)
              + np.einsum('ni,njkl->nijkl', S1, E3) + E4)
        S3 = S3 + np.einsum('nij,nk->nijk', S2, a) + np.einsum('ni,njk->nijk', S1, E2) + E3
        S2 = S2 + np.einsum('ni,nj->nij', S1, a) + E2
        S1 = S1 + a
    return np.concatenate([S1.reshape(n, -1), S2.reshape(n, -1), S3.reshape(n, -1), S4.reshape(n, -1)], axis=1)


def lead_lag(t, x):
    """t, x: (n, m)。(t, x_lead, x_lag) の 2m − 1 点の経路 (n, 2m − 1, 3)"""
    n, m = x.shape
    P = np.zeros((n, 2 * m - 1, 3))
    P[:, 0::2, 0] = t
    P[:, 0::2, 1] = x
    P[:, 0::2, 2] = x
    P[:, 1::2, 0] = t[:, 1:]
    P[:, 1::2, 1] = x[:, 1:]
    P[:, 1::2, 2] = x[:, :-1]
    return P


def base_path(V):
    """V: (n, 59) の入力 → t (n, 60)、x (n, 60)(x_0 = 0、累積和 × SCALE)"""
    n, T = V.shape
    assert T == 59
    x = np.concatenate([np.zeros((n, 1)), np.cumsum(V, axis=1)], axis=1) * SCALE
    t = np.tile(np.arange(T + 1) / T, (n, 1))
    return t, x


def features(V):
    t, x = base_path(V)
    out = [signature(lead_lag(t[:, a:b + 1], x[:, a:b + 1])) for a, b in WINDOWS]
    return np.concatenate(out, axis=1)


def load_X(k):
    X = np.load(os.path.join(D43, f'X_{k}.npy')).astype(float)
    return X[:, 0, :] if X.ndim == 3 else X


def part_features(log):
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(m43) == 120 and int(m43.y.sum()) == 61 and not (m43.field_id == 515).any()
    assert np.array_equal(m43.field_id.values, m39.field_id.values) and np.array_equal(m43.year.values, m39.year.values)
    assert np.array_equal(np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :], load_X('NP'))
    log('  確認 段階43 と段階39 の件の順・NP の値が一致')
    # 自己確認(ラベルなし): 1次元の経路では深さ k の項 = Δ^k / k!、深さ2の対称部分 = Δ⊗Δ/2(シャッフル積)
    rng = np.random.default_rng(0)
    Pt = rng.normal(size=(5, 30, 3))
    sg = signature(Pt)
    D = Pt[:, -1] - Pt[:, 0]
    S1, S2 = sg[:, :3], sg[:, 3:12].reshape(5, 3, 3)
    assert np.allclose(S1, D) and np.allclose(S2 + S2.transpose(0, 2, 1), np.einsum('ni,nj->nij', D, D))
    p1 = rng.normal(size=(4, 20, 1))
    s1 = signature(p1)
    dd = (p1[:, -1, 0] - p1[:, 0, 0])
    assert np.allclose(s1, np.c_[dd, dd ** 2 / 2, dd ** 3 / 6, dd ** 4 / 24])
    log('  確認 シグネチャの恒等式(深さ1 = 増分、深さ2 の対称部分、1次元の Δ^k/k!)')
    os.makedirs(NEW_DATA, exist_ok=True)
    for k in INPUTS:
        t0 = time.time()
        Z = features(load_X(k))
        assert Z.shape == (120, 840) and np.isfinite(Z).all()
        np.save(os.path.join(NEW_DATA, f'Z_{k}.npy'), Z)
        sd = Z.std(0)
        log(f'  {k}: 特徴量 {Z.shape}、標準偏差 0 の列 {int((sd < 1e-12).sum())}、|値| の最大 {np.abs(Z).max():.3g}  '
            f'[{time.time() - t0:.1f}s]')
    X225 = np.load(os.path.join(D92, 'NP_X225.npy')).astype(float)
    m225 = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert X225.shape == (225, 1, 59) and np.array_equal(X225[:120, 0], load_X('NP'))
    Z225 = features(X225[:, 0, :])
    assert np.allclose(Z225[:120], np.load(os.path.join(NEW_DATA, 'Z_NP.npy')))
    np.save(os.path.join(NEW_DATA, 'Z_NP225.npy'), Z225)
    m225.to_csv(os.path.join(NEW_DATA, 'meta225.csv'), index=False, encoding='utf-8-sig')
    log(f'  NP 225件: 特徴量 {Z225.shape}')


def part_check(log):
    import esig
    import importlib.metadata as im
    log(f'  esig {im.version("esig")}、roughpy {im.version("roughpy")}')
    for k in INPUTS:
        Z = np.load(os.path.join(NEW_DATA, f'Z_{k}.npy'))
        t, x = base_path(load_X(k))
        worst = 0.0
        for w, (a, b) in enumerate(WINDOWS):
            P = lead_lag(t[:, a:b + 1], x[:, a:b + 1])
            mine = Z[:, w * 120:(w + 1) * 120]
            ref = np.array([np.asarray(esig.stream2sig(P[i], DEPTH), dtype=float)[1:] for i in range(len(P))])
            assert ref.shape == mine.shape, (ref.shape, mine.shape)
            rel = np.abs(ref - mine).max() / max(np.abs(ref).max(), 1e-12)
            worst = max(worst, rel)
        log(f'  {k}: esig との最大相対差(7窓・120件){worst:.2e}')
        if worst > 1e-8:
            raise SystemExit(f'{k}: esig と一致しない({worst:.2e})。止めて記録する')


# ---------------------------------------------------------------- 評価(venv_rocket)
def _fold(Z, tr, te, y, ones, PI, n_check, a39):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Z[tr])
    return a39.fold_job(sc.transform(Z[tr]), sc.transform(Z[te]), tr, y, ones, PI, n_check)


def run_config(nm, Z, meta, sp, PI, log, out_dir, a39, s6, s13):
    from joblib import Parallel, delayed
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'P': len(PI), 'n': len(meta), 'dim': Z.shape[1]}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'  {nm}: 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    ones = np.ones(len(y))
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(_fold)(Z, tr, te, y, ones, PI, 3, a39) for r, f, tr, te in sp)
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'{nm}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
    S = np.full((1, s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    Yall = np.vstack([y, y[PI]])
    for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res]),
           'alpha_at_min': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[0]) for x in res]),
           'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res]) if P else np.nan,
           'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in res),
           'fold_auc_sd': np.nanstd(A[:, 0])}
    log(f'  {nm}: 全体 AUC {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}・下限 '
        f'{row["alpha_at_min"]:.2f}(置換の上限 {row["alpha_at_max_perm"]:.2f})  sklearn との最大相対差 {max_dev:.1e}  '
        f'[{time.time() - t0:.0f}s]')
    out = {'S': S, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def _ext_fold(Z, y, tr, te, s6):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Z[tr])
    clf = s6.RidgeNTrain().fit(sc.transform(Z[tr]), y[tr])
    return clf.decision_function(sc.transform(Z[te])), clf.alpha_ / len(tr)


def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
    s6.N_JOBS = s13.N_JOBS

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([117, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    res_all = {}
    for k in INPUTS:
        Z = np.load(os.path.join(NEW_DATA, f'Z_{k}.npy')).astype(np.float64)
        assert Z.shape == (120, 840)
        log(f'\n[SIG_{k}](特徴量 {Z.shape})')
        res_all[f'SIG_{k}'] = run_config(f'SIG_{k}', Z, meta, sp, PI, log, out_dir, a39, s6, s13)

    ref = a39.load_ref(list(range(10)))
    res_all['NP'] = ref
    nref = ref['S'].shape[0]
    res_b = {k: ({'S': np.repeat(v['S'], nref, axis=0), 'seed': v['seed']} if k != 'NP' else v) for k, v in res_all.items()}
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in [f'SIG_{k}' for k in INPUTS] + ['NP']:
        a = np.mean([x['all_auc'] for x in res_all[nm]['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in res_all[nm]['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in res_all[nm]['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm != 'NP':
            null = res_all[nm]['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), res_all[nm]['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pairs = [(f'SIG_{k}', 'NP') for k in INPUTS]
    dd, boot = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({k: res_all[k]['S'].mean(axis=(0, 1)) for k in res_all})
    mt = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A093', 'scores_MT_NP.npy')
    if os.path.exists(mt):
        Sm['MT_NP'] = np.load(mt).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())

    # 拡張の評価(記述、置換なし)
    Z225 = np.load(os.path.join(NEW_DATA, 'Z_NP225.npy')).astype(np.float64)
    m = pd.read_csv(os.path.join(NEW_DATA, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(m) == 225 and np.array_equal(m.field_id.values[:120], meta.field_id.values)
    y2, src = m.y.values, m.src.values
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    out = Parallel(n_jobs=s13.N_JOBS)(delayed(_ext_fold)(Z225, y2, tr, te, s6) for r, f, tr, te in sp2)
    a_all, a_m, a_h, amax = [], [], [], []
    for (r, f, tr, te), (dec, al) in zip(sp2, out):
        a_all.append(a39.auc_or_nan(y2[te], dec))
        for sub, lst in [('main120', a_m), ('hold105', a_h)]:
            kk = src[te] == sub
            lst.append(a39.auc_or_nan(y2[te][kk], dec[kk]) if kk.sum() > 1 else np.nan)
        amax.append(np.isclose(al, a39.BASE_ALPHAS[-1]))
    ext = pd.DataFrame([{'config': 'SIG_NP_ext', 'auc_ext_all': np.nanmean(a_all), 'auc_ext_main120': np.nanmean(a_m),
                         'auc_ext_hold105': np.nanmean(a_h), 'alpha_at_max': np.mean(amax)}])
    ext.to_csv(os.path.join(out_dir, 'ext.csv'), index=False, encoding='utf-8-sig')
    log('\n[拡張の評価 SIG_NP_ext(225件、記述、置換なし。比べる相手 NP_ext 0.557)]\n' + ext.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='features', choices=['features', 'check', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A095({args.part})  設定は plan_queue.md の Q-117')
    if args.part == 'features':
        part_features(log)
    elif args.part == 'check':
        part_check(log)
    elif args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
