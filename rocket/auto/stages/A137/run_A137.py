"""
A137(AEXP-137): 多インスタンス学習の別の器 — 雨のイベントの袋を集合カーネル + SVM で(MIL_SK)
(Q-159、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入)。

  イベント  A120 の build の特徴量11個(袋 = 圃場×年)
  前処理    学習 fold のイベントで StandardScaler(ラベルを使わない)
  カーネル  ガウス k(a, b) = exp(−‖a − b‖² / (2σ²))、σ = 学習 fold のイベントどうしの距離の中央値
            袋: K(A, B) = 平均 k(a, b)、K(A, B) / √(K(A, A) K(B, B)) で正規化。イベント0個の袋は自分とだけ 1
  器        SVC(kernel='precomputed', C=1)、スコアは決定関数。カーネルは fold ごとに1回、観測 + 置換を同じカーネルで
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([159, i])
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1159, i])
  差        主: MIL_SK − NP(段階39 乱数0〜9)、MIL_SK − MIL_GBC(A120 の保存スコア)
            拡張: MIL_SK_x − NP_x、MIL_SK_x − MIL_GBC_x(A128 の保存スコア)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A137/run_A137.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A137/run_A137.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A137/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys  # noqa: E402
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120', 'A128', 'A130'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A137')
C_SVM = 1.0


def bag_kernel(F, bag, tr, n_bag):
    """学習 fold の件 tr のイベントで尺度と σ を決め、全件の袋の正規化した集合カーネル (n_bag, n_bag) を返す"""
    trm = np.isin(bag, tr)
    mu = F[trm].mean(axis=0)
    sd = F[trm].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F - mu) / sd
    Ztr = Z[trm]
    sq = (Ztr ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Ztr @ Ztr.T, 0.0)
    iu = np.triu_indices(len(Ztr), 1)
    sigma = float(np.median(np.sqrt(D2[iu])))
    sqa = (Z ** 2).sum(1)
    D2a = np.maximum(sqa[:, None] + sqa[None, :] - 2 * Z @ Z.T, 0.0)
    Kev = np.exp(-D2a / (2 * sigma ** 2))
    cnt = np.bincount(bag, minlength=n_bag).astype(float)
    M = np.zeros((n_bag, len(bag)))
    M[bag, np.arange(len(bag))] = 1.0 / cnt[bag]
    Kr = M @ Kev @ M.T
    d = np.diag(Kr).copy()
    nz = d > 0
    K = np.zeros_like(Kr)
    K[np.ix_(nz, nz)] = Kr[np.ix_(nz, nz)] / np.sqrt(np.outer(d[nz], d[nz]))
    K[~nz, ~nz] = 1.0
    return K, sigma, Z


def bag_kernel_loop(Z, bag, sigma, a, b):
    """確認用の独立な実装(純 Python、1組)"""
    A = [Z[e] for e in range(len(bag)) if int(bag[e]) == a]
    B = [Z[e] for e in range(len(bag)) if int(bag[e]) == b]

    def kk(P, Q):
        if not P or not Q:
            return 0.0
        s = 0.0
        for p in P:
            for q in Q:
                s += math.exp(-sum((float(x) - float(y)) ** 2 for x, y in zip(p, q)) / (2 * sigma ** 2))
        return s / (len(P) * len(Q))
    kab, kaa, kbb = kk(A, B), kk(A, A), kk(B, B)
    if kaa == 0 or kbb == 0:
        return 1.0 if a == b else 0.0
    return kab / math.sqrt(kaa * kbb)


def fold_job(F, bag, tr, te, Yall, do_check):
    from sklearn.svm import SVC
    warnings.filterwarnings('ignore')
    n_bag = Yall.shape[1]
    K, sigma, Z = bag_kernel(F, bag, tr, n_bag)
    Ktr = K[np.ix_(tr, tr)]
    Kte = K[np.ix_(te, tr)]
    info = {'sigma': sigma, 'min_eig': float(np.linalg.eigvalsh(Ktr).min()),
            'diag_dev': float(np.max(np.abs(np.diag(K) - 1.0))), 'chk': 0.0}
    if do_check:
        pairs = [(int(tr[0]), int(tr[1])), (int(tr[2]), int(te[0])), (int(te[1]), int(te[1])), (int(te[0]), int(tr[3]))]
        info['chk'] = max(abs(K[a, b] - bag_kernel_loop(Z, bag, sigma, a, b)) for a, b in pairs)
    m = Yall.shape[0]
    dec = np.empty((m, len(te)))
    for i in range(m):
        clf = SVC(kernel='precomputed', C=C_SVM).fit(Ktr, Yall[i, tr])
        dec[i] = clf.decision_function(Kte)
        if i == 0:
            info['nsv'] = int(clf.n_support_.sum())
            info['classes_ok'] = list(clf.classes_) == [0, 1]
    return {'dec': dec, **info}


def run_set(tag, F, bag, y, sp, PI, out_dir, log):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(fold_job, lambda tr, te: (F, bag, tr, te, Yall, True), sp,
                          {'P': P, 'n': len(y), 'feats': a120.FEATS, 'n_inst': len(bag), 'C': C_SVM, 'name': tag},
                          out_dir, tag, log)
    chk = max(r['chk'] for r in res)
    me = min(r['min_eig'] for r in res)
    dd = max(r['diag_dev'] for r in res)
    cls = all(r['classes_ok'] for r in res)
    sig = np.array([r['sigma'] for r in res])
    nsv = np.array([r['nsv'] for r in res])
    log(f'  確認 (b) [{tag}] 袋のカーネルの2つの実装の差の最大 {chk:.2e}、学習のカーネルの最小固有値 {me:.2e}、'
        f'対角の1からのずれ {dd:.1e}')
    log(f'  確認 (e) [{tag}] SVC の classes_ が [0, 1]: {cls}')
    if chk > 1e-10 or me < -1e-8 or dd > 1e-10 or not cls:
        raise SystemExit('集合カーネル・SVC の確認が通らない。止めて報告する')
    log(f'  [{tag}] σ の中央値 {np.median(sig):.3f}(範囲 {sig.min():.3f}〜{sig.max():.3f})、'
        f'サポートベクトルの数の中央値 {np.median(nsv):.0f}(学習の件数 {np.median([len(tr) for _, _, tr, _ in sp]):.0f})')
    A, Bc, S = a113.fold_aucs([r['dec'] for r in res], Yall, sp)
    auc = float(np.nanmean(A[:, 0]))
    null = np.nanmean(A[:, 1:], axis=0) if P else np.zeros(0)
    p = (int(np.sum(null >= auc)) + 1) / (P + 1) if P else np.nan
    lo, hi = a39.wilson(p, P) if P else (np.nan, np.nan)
    log(f'  [{tag}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
    if P:
        log(f'  [{tag}] 帰無: 平均 {np.nanmean(null):.4f}、95%点 {np.nanquantile(null, .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'null_{tag}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{tag}.npy'), S[None])
    return {'S': S[None], 'auc': auc, 'bacc': float(np.nanmean(Bc[:, 0])), 'null': null, 'p': p, 'lo': lo, 'hi': hi,
            'sigma_med': float(np.median(sig)), 'nsv_med': float(np.median(nsv))}


def row(ev, cfg, R, P, W, B, **kw):
    return {'eval': ev, 'config': cfg, 'auc': R['auc'], 'bacc': R['bacc'], 'n_perm': P,
            'null_mean': float(np.nanmean(R['null'])) if P else np.nan,
            'auc_null_q95': float(np.nanquantile(R['null'], .95)) if P else np.nan,
            'p': R['p'], 'wilson_lo': R['lo'], 'wilson_hi': R['hi'], 'p_lt_005': R['p'] < 0.05,
            'W_pooled': W, 'B_pooled': B, 'sigma_med': R['sigma_med'], 'nsv_med': R['nsv_med'], **kw}


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, diff_rows, corr_rows = [], [], []

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 120件・多収61: True')
    nev = np.bincount(bag, minlength=120)
    log(f'  袋のイベントの数(ラベルなし): 0個 {int((nev == 0).sum())}、中央値 {np.median(nev):.0f}、範囲 {nev.min()}〜{nev.max()}、計 {len(bag)}')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 159, log, '主')
    R = run_set('MIL_SK', F, bag, y, sp, PI, out_dir, log)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'MIL_SK': {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}, 'NP': ref,
             'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]}}
    W, B = a130.wb(res_b['MIL_SK']['S'], meta, sp)
    rows.append(row('主 120件', 'MIL_SK', R, P, W, B))
    dd, _ = s39.diffs(res_b, [('MIL_SK', 'NP'), ('MIL_SK', 'MIL_GBC')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)), 'MIL_SK': R['S'].mean(axis=(0, 1))})
    cs = Sm.corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    ok_a = len(y2) == 225 and int(y2.sum()) == 114
    log(f'  確認 (a) 225件・多収{int(y2.sum())}: {ok_a}')
    if not ok_a:
        raise SystemExit('拡張の件数・クラスの数が想定と違う。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = a130.perm_matrix(g2, 225, P, 1159, log, '拡張')
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    R2 = run_set('MIL_SK_x', F11, bag2, y2, sp2, PI2, out_dir, log)
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    Snp = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    pseed = pd.read_csv(os.path.join(AO, 'A128', 'per_seed.csv'), encoding='utf-8-sig')
    n2 = Snp.shape[0]
    res2 = {'MIL_SK': {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]},
            'NP': {'S': Snp, 'seed': [{'all_auc': a} for a in pseed.NP_x.values]},
            'MIL_GBC': {'S': np.repeat(Sgc, n2, axis=0), 'seed': [{'all_auc': float(sm128.loc['MIL_GBC_x', 'ext_auc'])}]}}
    W2, B2 = a130.wb(res2['MIL_SK']['S'], m, sp2)
    rows.append(row('拡張 225件', 'MIL_SK_x', R2, P, W2, B2, test_main120_side=sa['main120'], test_hold105_side=sa['hold105']))
    log(f'  [MIL_SK_x] テストの120件側 {sa["main120"]:.4f}・105件側 {sa["hold105"]:.4f}')
    dd2, _ = s39.diffs(res2, [('MIL_SK', 'NP'), ('MIL_SK', 'MIL_GBC')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    Sm2 = pd.DataFrame({'NP': Snp.mean(axis=(0, 1)), 'MIL_GBC': Sgc.mean(axis=(0, 1)), 'MIL_SK': R2['S'].mean(axis=(0, 1))})
    cs2 = Sm2.corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r_np = dd[dd.comparison.str.contains('NP')].iloc[0]
        if R['p'] >= 0.05:
            msg = '読み方3: 主の p ≥ 0.05'
        elif r_np.boot_q025 > 0:
            msg = '読み方1: 主の p < 0.05 かつ MIL_SK − NP の区間の下端 > 0'
        else:
            msg = '読み方2: 主の p < 0.05 だが MIL_SK − NP の区間は0を含むか下側'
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
    log(f'A137({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-159')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
