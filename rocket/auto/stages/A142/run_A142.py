"""
A142(AEXP-142): 地域内のペアで学ぶ目的を低次元の特徴量で(Q-164、事前に決定。
計算の前に plan_queue.md と leaderboard.md に記入)。

  特徴量  A120 の雨のイベントの特徴量11個の件ごとの平均 + イベントの数(12個)。イベントの無い件は0
  PW12    学習 fold の同じ市町村×年の (多収 i, 低収 j) の組の x_i − x_j をラベル1、逆を0 にして
          切片なしの LogisticRegression(L2、C = 1)。StandardScaler は学習 fold の件で fit
  PT12    同じ12個で件ごとの LogisticRegression(L2、C = 1、切片あり)(対照)
  主      120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([164, i])(2設定で共通)
  拡張    225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1164, i])
  差      主: PW12 − PT12(判定)、PW12 − NP(段階39 乱数0〜9)、PW12 − MIL_GBC(A120)
          拡張: PW12_x − PT12_x、PW12_x − MIL_GBC_x(A128)
          記述: PW12 − PT12 の W の差・B の差の区間(同じブートストラップの重み)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A142/run_A142.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A142/run_A142.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A142/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys  # noqa: E402
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120', 'A128', 'A130', 'A138'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
import run_A138 as a138  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s6, s13, s27 = a39.s39, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A142')
FEAT_NAMES = [f'mean_{c}' for c in a120.FEATS] + ['n_events']


def case_features(F, bag, n):
    """ベクトル化: bincount で件ごとの平均とイベントの数"""
    cnt = np.bincount(bag, minlength=n).astype(float)
    S = np.vstack([np.bincount(bag, weights=F[:, k], minlength=n) for k in range(F.shape[1])]).T
    M = np.where(cnt[:, None] > 0, S / np.maximum(cnt, 1)[:, None], 0.0)
    return np.c_[M, cnt]


def case_features_pd(F, bag, n):
    """確認用の独立な実装: pandas の groupby"""
    df = pd.DataFrame(F, columns=a120.FEATS)
    df['bag'] = bag
    M = df.groupby('bag').mean().reindex(range(n)).fillna(0.0).to_numpy()
    c = df.groupby('bag').size().reindex(range(n)).fillna(0).to_numpy(dtype=float)
    return np.c_[M, c]


def train_pairs(tr, g, yv):
    """学習 fold の件 tr の中で、同じ集団の (多収, 低収) の組の添字(元の件番号)"""
    gt, yt = g[tr], yv[tr]
    msk = (gt[:, None] == gt[None, :]) & (yt[:, None] == 1) & (yt[None, :] == 0)
    i, j = np.nonzero(msk)
    return tr[i], tr[j]


def pw_job(X, g, tr, te, Yall):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings('ignore')
    sc = StandardScaler().fit(X[tr])
    Z = sc.transform(X)
    dec = np.zeros((Yall.shape[0], len(te)))
    npair = np.zeros(Yall.shape[0], int)
    for k in range(Yall.shape[0]):
        a, b = train_pairs(tr, g, Yall[k])
        D = Z[a] - Z[b]
        Xp = np.r_[D, -D]
        yp = np.r_[np.ones(len(D)), np.zeros(len(D))]
        m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000).fit(Xp, yp)
        dec[k] = Z[te] @ m.coef_[0]
        npair[k] = len(D)
    return {'dec': dec, 'npair': npair}


def pt_job(X, tr, te, Yall):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings('ignore')
    sc = StandardScaler().fit(X[tr])
    Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
    dec = np.zeros((Yall.shape[0], len(te)))
    for k in range(Yall.shape[0]):
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Ztr, Yall[k][tr])
        dec[k] = m.decision_function(Zte)
    return dec


def judge(tag, decs, Yall, sp, out_dir, log):
    P = Yall.shape[0] - 1
    A, Bc, S = a113.fold_aucs(decs, Yall, sp)
    auc = float(np.nanmean(A[:, 0]))
    null = np.nanmean(A[:, 1:], axis=0) if P else np.zeros(0)
    p = (int(np.sum(null >= auc)) + 1) / (P + 1) if P else np.nan
    lo, hi = a39.wilson(p, P) if P else (np.nan, np.nan)
    log(f'  [{tag}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
    if P:
        log(f'  [{tag}] 帰無: 平均 {np.nanmean(null):.4f}、95%点 {np.nanquantile(null, .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'null_{tag}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{tag}.npy'), S[None])
    return {'S': S[None], 'auc': auc, 'bacc': float(np.nanmean(Bc[:, 0])), 'null': null, 'p': p, 'lo': lo, 'hi': hi}


def run_pair(tag, X, g, y, sp, PI, out_dir, log):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    info = {'P': P, 'n': len(y), 'nf': X.shape[1], 'name': tag}
    res_pw = a113.run_simple(pw_job, lambda tr, te: (X, g, tr, te, Yall), sp, {**info, 'm': 'pw'}, out_dir, tag + '_PW12', log)
    res_pt = a113.run_simple(pt_job, lambda tr, te: (X, tr, te, Yall), sp, {**info, 'm': 'pt'}, out_dir, tag + '_PT12', log)
    # 確認 (e): ペアはすべて同じ集団・多収 × 低収で、テストの件を含まない(観測のラベルで)
    ok_e, npairs = True, []
    for (r, f, tr, te), rr in zip(sp, res_pw):
        a, b = train_pairs(tr, g, y)
        ok_e &= bool((g[a] == g[b]).all() and (y[a] == 1).all() and (y[b] == 0).all()
                     and not (set(a) | set(b)) & set(te) and len(a) == rr['npair'][0])
        npairs.append(len(a))
    log(f'  確認 (e) [{tag}] ペアは同じ集団・多収 × 低収・テストを含まない: {ok_e}。学習 fold のペアの数 {min(npairs)}〜{max(npairs)}(中央値 {np.median(npairs):.0f})')
    if not ok_e:
        raise SystemExit('ペアの作り方が想定と違う。止めて報告する')
    sfx = '_x' if tag == 'ext' else ''
    Rw = judge('PW12' + sfx, [rr['dec'] for rr in res_pw], Yall, sp, out_dir, log)
    Rt = judge('PT12' + sfx, res_pt, Yall, sp, out_dir, log)
    return Rw, Rt


def wb_boot(Cs, N, meta, n_boot):
    """段階27 の boot_diff と同じ市町村の引き方(rng 0)で、W(同じ市町村×年)と B(同じ年・違う市町村×年)のペアの AUC"""
    cd = meta.muniCd.to_numpy(dtype=str)
    gg = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    units, cidx = np.unique(cd, return_inverse=True)
    Sw = gg[:, None] == gg[None, :]
    Sb = (yr[:, None] == yr[None, :]) & ~Sw
    assert not (Sb & (cd[:, None] == cd[None, :])).any()
    rng = np.random.default_rng(0)
    pre = {k: ((C * Sw).sum(axis=1), C * Sb) for k, C in Cs.items()}
    nw, nb = (N * Sw).sum(axis=1), N * Sb
    rows = []
    for b in range(n_boot):
        kk = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units))
        w = kk[cidx].astype(float)
        d = {'boot': b}
        for k, (cw, cb) in pre.items():
            d[f'W_{k}'] = (w @ cw) / (w @ nw) if w @ nw > 0 else np.nan
            d[f'B_{k}'] = (w @ cb @ w) / (w @ nb @ w)
        rows.append(d)
    return pd.DataFrame(rows)


def wb_diff(Sa, Sb_, meta, sp, n_boot, tag):
    Ca, N = s27.pair_sums(Sa, meta, sp)
    Cb, N2 = s27.pair_sums(Sb_, meta, sp)
    assert np.array_equal(N, N2)
    bt = wb_boot({'a': Ca, 'b': Cb}, N, meta, n_boot)
    gg = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    Sw = gg[:, None] == gg[None, :]
    Sbm = (yr[:, None] == yr[None, :]) & ~Sw
    rows = []
    for part, M in (('W', Sw), ('B', Sbm)):
        pa, pb = (Ca * M).sum() / (N * M).sum(), (Cb * M).sum() / (N * M).sum()
        d = (bt[f'{part}_a'] - bt[f'{part}_b']).dropna()
        rows.append({'set': tag, 'part': part, 'PW12': pa, 'PT12': pb, 'diff': pa - pb,
                     'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'n_boot': len(d)})
    return pd.DataFrame(rows)


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, diff_rows, wb_rows, corr_rows = [], [], [], []

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 120件・多収61: True')
    X = case_features(F, bag, 120)
    ok_b = np.allclose(X, case_features_pd(F, bag, 120), rtol=0, atol=1e-12) and X.shape == (120, 12)
    log(f'  確認 (b) 件ごとの12個が2つの実装で一致: {ok_b}。列 {FEAT_NAMES}。イベントの無い件 {int((X[:, -1] == 0).sum())}、イベントの数 {X[:, -1].min():.0f}〜{X[:, -1].max():.0f}')
    if not ok_b:
        raise SystemExit('件ごとの特徴量の確認が通らない。止めて報告する')
    pd.DataFrame(X, columns=FEAT_NAMES).assign(field_id=meta.field_id.values, year=meta.year.values).to_csv(
        os.path.join(out_dir, 'case_features_120.csv'), index=False, encoding='utf-8-sig')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 164, log, '主')
    Rw, Rt = run_pair('main', X, g, y, sp, PI, out_dir, log)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'NP': ref,
             'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]},
             'PW12': {'S': np.repeat(Rw['S'], nref, axis=0), 'seed': [{'all_auc': Rw['auc']}]},
             'PT12': {'S': np.repeat(Rt['S'], nref, axis=0), 'seed': [{'all_auc': Rt['auc']}]}}
    for nm, R in (('PW12', Rw), ('PT12', Rt)):
        W, B = a130.wb(res_b[nm]['S'], meta, sp)
        rows.append(a138.row('主 120件', nm, R, P, W, B))
    dd, _ = s39.diffs(res_b, [('PW12', 'PT12'), ('PW12', 'NP'), ('PW12', 'MIL_GBC'), ('PT12', 'NP')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    wbd = wb_diff(Rw['S'], Rt['S'], meta, sp, n_boot, '主 120件')
    wb_rows.append(wbd)
    log('  W・B の差(PW12 − PT12、記述)\n' + wbd.round(4).to_string(index=False))
    cs = pd.DataFrame({'PW12': Rw['S'].mean(axis=(0, 1)), 'PT12': Rt['S'].mean(axis=(0, 1)),
                       'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # 記述: 全120件で学習した係数(標準化した尺度)。設定の選択には使わない
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    a, b = train_pairs(np.arange(120), g, y)
    D = Z[a] - Z[b]
    cw = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000).fit(np.r_[D, -D], np.r_[np.ones(len(D)), np.zeros(len(D))]).coef_[0]
    ct = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y).coef_[0]
    coef = pd.DataFrame({'feature': FEAT_NAMES, 'coef_PW12_all120': cw, 'coef_PT12_all120': ct})
    coef.to_csv(os.path.join(out_dir, 'coef_all120.csv'), index=False, encoding='utf-8-sig')
    log(f'  記述: 全120件の係数(ペア {len(D)} 組)\n' + coef.round(3).to_string(index=False))

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    ok_a2 = len(y2) == 225 and int(y2.sum()) == 114
    log(f'  確認 (a) 225件・多収{int(y2.sum())}: {ok_a2}')
    if not ok_a2:
        raise SystemExit('拡張の件数・クラスの数が想定と違う。止めて報告する')
    X2 = case_features(F11, bag2, 225)
    ok_b2 = np.allclose(X2, case_features_pd(F11, bag2, 225), rtol=0, atol=1e-12)
    log(f'  確認 (b) [拡張] 2つの実装で一致: {ok_b2}。イベントの無い件 {int((X2[:, -1] == 0).sum())}')
    if not ok_b2:
        raise SystemExit('拡張の件ごとの特徴量の確認が通らない。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = a130.perm_matrix(g2, 225, P, 1164, log, '拡張')
    Rw2, Rt2 = run_pair('ext', X2, g2, y2, sp2, PI2, out_dir, log)
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    ref_x = float(sm128.loc['MIL_GBC_x', 'ext_auc'])
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    n2 = Sgc.shape[0]
    res2 = {'MIL_GBC': {'S': Sgc, 'seed': [{'all_auc': ref_x}]},
            'PW12': {'S': np.repeat(Rw2['S'], n2, axis=0), 'seed': [{'all_auc': Rw2['auc']}]},
            'PT12': {'S': np.repeat(Rt2['S'], n2, axis=0), 'seed': [{'all_auc': Rt2['auc']}]}}
    for nm, R in (('PW12', Rw2), ('PT12', Rt2)):
        sa = a128.sub_aucs(R['S'], y2, m.src.values, sp2)
        W2, B2 = a130.wb(res2[nm]['S'], m, sp2)
        rows.append(a138.row('拡張 225件', nm + '_x', R, P, W2, B2,
                             {'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    dd2, _ = s39.diffs(res2, [('PW12', 'PT12'), ('PW12', 'MIL_GBC')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    wbd2 = wb_diff(Rw2['S'], Rt2['S'], m, sp2, n_boot, '拡張 225件')
    wb_rows.append(wbd2)
    log('  W・B の差(PW12_x − PT12_x、記述)\n' + wbd2.round(4).to_string(index=False))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(wb_rows).to_csv(os.path.join(out_dir, 'wb_diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r = dd[dd.comparison == 'PW12 − PT12'].iloc[0]
        lo, hi = r.boot_q025, r.boot_q975
        if Rw['p'] < 0.05 and lo > 0:
            msg = '読み方1: PW12 p < 0.05、PW12 − PT12 の区間の下端 > 0'
        elif Rw['p'] < 0.05:
            msg = '読み方2: PW12 p < 0.05、区間は0を含む(または上端 < 0)'
        elif Rt['p'] < 0.05:
            msg = '読み方3: PW12 p ≥ 0.05、PT12 p < 0.05'
        else:
            msg = '読み方4: どちらも p ≥ 0.05'
        log(f'  PW12 − PT12 {r.point_pooled_pairs:+.4f} [{lo:+.4f}, {hi:+.4f}]、PW12 p {Rw["p"]:.4f}、PT12 p {Rt["p"]:.4f}')
        log(f'\n[判定] {msg}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A142({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-164')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
