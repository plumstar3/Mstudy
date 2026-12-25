"""
A139(AEXP-139): 袋のインスタンスを「乾燥期間(雨と雨の間)」にした多インスタンス学習 MIL_DRY
(Q-162、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-25 §7-2)。

  乾燥期間  窓の θ(開花後 0〜59 日、段階38 の theta_ext)の Δθ(t) = θ(t) − θ(t−1)(t = 1〜59)で、
            Δθ ≤ 0 の日が続く最大の区間 [s, e]、長さ 2 日以上
  特徴量    len, drop = θ(e) − θ(s−1), rate = drop / len, maxdrop = 区間の最小の Δθ,
            end_rel = (θ(e) − 窓の最小) / (窓の最大 − 最小)(範囲0なら0.5), t_start = s,
            cens = 区間が t = 1 か 59 に接するなら1
  学習      A120 の fold_job そのまま(HistGradientBoosting 設定固定、重み 1 / 袋のインスタンス数、袋は決定関数の平均)
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([162, i])
  拡張      225件(A092 の meta225 の順、105件の θ は A114 の holdout_theta)、置換1000回 default_rng([1162, i])
  差        主: MIL_DRY − NP(段階39 乱数0〜9)、MIL_DRY − MIL_GBC(A120)。拡張: MIL_DRY_x − MIL_GBC_x(A128)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A139/run_A139.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A139/run_A139.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A139/(試運転は trial/)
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
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120', 'A128', 'A130'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A114 as a114  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A130 as a130  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A139')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
FEATS = ['len', 'drop', 'rate', 'maxdrop', 'end_rel', 't_start', 'cens']
MIN_LEN = 2


def dry_vec(th):
    """ベクトル化寄りの実装: 行ごとに numpy で区間の端を求める"""
    W = th[:, 3:]
    d = np.diff(W, axis=1)                                  # d[:, t-1] = Δθ(t)、t = 1〜59
    T = d.shape[1]
    F, bag = [], []
    for i in range(len(th)):
        dry = np.r_[False, d[i] <= 0, False].astype(int)
        ed = np.diff(dry)
        starts = np.flatnonzero(ed == 1) + 1                # t(1始まり)
        ends = np.flatnonzero(ed == -1)                     # t(1始まり、含む)
        lo, hi = W[i].min(), W[i].max()
        for s, e in zip(starts, ends):
            L = e - s + 1
            if L < MIN_LEN:
                continue
            seg = d[i, s - 1:e]
            drop = W[i, e] - W[i, s - 1]
            er = (W[i, e] - lo) / (hi - lo) if hi > lo else 0.5
            F.append([L, drop, drop / L, seg.min(), er, s, float(s == 1 or e == T)])
            bag.append(i)
    return np.array(F, dtype=float), np.array(bag, dtype=int)


def dry_loop(th):
    """確認用の独立な実装: 純 Python で1日ずつたどる"""
    F, bag = [], []
    for i in range(len(th)):
        w = [float(v) for v in th[i, 3:]]
        lo, hi = min(w), max(w)
        t, T = 1, len(w) - 1
        while t <= T:
            if w[t] - w[t - 1] <= 0:
                s = t
                while t + 1 <= T and w[t + 1] - w[t] <= 0:
                    t += 1
                e = t
                L = e - s + 1
                if L >= MIN_LEN:
                    ds = [w[k] - w[k - 1] for k in range(s, e + 1)]
                    drop = w[e] - w[s - 1]
                    er = (w[e] - lo) / (hi - lo) if hi > lo else 0.5
                    F.append([L, drop, drop / L, min(ds), er, s, 1.0 if (s == 1 or e == T) else 0.0])
                    bag.append(i)
            t += 1
    return np.array(F, dtype=float), np.array(bag, dtype=int)


def build_dry(th, log, tag):
    if not np.isfinite(th[:, 3:]).all():
        raise SystemExit(f'[{tag}] 窓の θ に欠測がある。止めて報告する')
    F, bag = dry_vec(th)
    F2, bag2 = dry_loop(th)
    ok_c = F.shape == F2.shape and np.array_equal(bag, bag2) and np.allclose(F, F2, rtol=0, atol=1e-12)
    log(f'  確認 (c) [{tag}] 2つの実装の乾燥期間と特徴量が一致: {ok_c}')
    if not ok_c:
        raise SystemExit('乾燥期間の2つの実装が一致しない。止めて報告する')
    nin = np.bincount(bag, minlength=len(th))
    log(f'  [{tag}] 乾燥期間 {len(F)} 個、1件あたり 中央値 {np.median(nin):.0f}(最小 {nin.min()}・最大 {nin.max()})、0個の件 {int((nin == 0).sum())}')
    log(f'  [{tag}] 特徴量の要約(ラベルなし)\n' + pd.DataFrame(F, columns=FEATS).describe().round(4).to_string())
    return F, bag


def run_one(tag, F, bag, y, sp, PI, out_dir, log):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(a120.fold_job, lambda tr, te: (F, bag, tr, te, Yall), sp,
                          {'P': P, 'n': len(y), 'feats': FEATS, 'n_inst': len(bag), 'name': tag},
                          out_dir, tag, log)
    A, Bc, S = a113.fold_aucs(res, Yall, sp)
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


def row(ev, cfg, R, P, W, B, extra=None):
    d = {'eval': ev, 'config': cfg, 'auc': R['auc'], 'bacc': R['bacc'], 'n_perm': P,
         'null_mean': float(np.nanmean(R['null'])) if P else np.nan,
         'auc_null_q95': float(np.nanquantile(R['null'], .95)) if P else np.nan,
         'p': R['p'], 'wilson_lo': R['lo'], 'wilson_hi': R['hi'], 'p_lt_005': R['p'] < 0.05 if P else np.nan,
         'W_pooled': W, 'B_pooled': B}
    d.update(extra or {})
    return d


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, diff_rows, corr_rows = [], [], []

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    D, E, NP, RISE, meta = s39.day_table(log)
    TH, m38 = s38.load_cases()
    th120, ok_t = s38.theta_ext(TH, m38)
    ok_b = ok_t and np.array_equal(m38.field_id.values, meta.field_id.values) and \
        np.array_equal(m38.year.values, meta.year.values) and \
        np.array_equal(np.maximum(np.diff(th120[:, 3:], axis=1), 0.0), RISE)
    log(f'  確認 (b) 120件の θ の窓の差が段階39 の RISE と一致・同じ順: {ok_b}')
    if not ok_b:
        raise SystemExit('120件の θ が段階39 と合わない。止めて報告する')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 120件・多収61: True')
    F, bag = build_dry(th120, log, '主 120件')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 162, log, '主')
    R = run_one('MIL_DRY', F, bag, y, sp, PI, out_dir, log)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'NP': ref, 'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]},
             'MIL_DRY': {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}}
    W, B = a130.wb(res_b['MIL_DRY']['S'], meta, sp)
    rows.append(row('主 120件', 'MIL_DRY', R, P, W, B))
    dd, _ = s39.diffs(res_b, [('MIL_DRY', 'NP'), ('MIL_DRY', 'MIL_GBC')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    cs = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)),
                       'MIL_DRY': R['S'].mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # 参考: 全120件で学習した MIL_DRY の置換重要度(学習データの上、記述)
    if P:
        from sklearn.inspection import permutation_importance
        nin = np.bincount(bag, minlength=120)
        w = 1.0 / nin[bag]
        gb = a120.make_gb().fit(F, y[bag], sample_weight=w)
        pim = permutation_importance(gb, F, y[bag], scoring='roc_auc', n_repeats=20, random_state=0, sample_weight=w)
        imp = pd.DataFrame({'feature': FEATS, 'importance_mean': pim.importances_mean, 'importance_sd': pim.importances_std})
        imp.to_csv(os.path.join(out_dir, 'perm_importance_all120.csv'), index=False, encoding='utf-8-sig')
        log('  [参考: 全120件の置換重要度(学習データの上)]\n' + imp.round(4).to_string(index=False))

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    th105, hmeta = a114.holdout_theta(log)
    y2 = m.y.values.astype(int)
    ok_a2 = len(m) == 225 and int(y2.sum()) == 114 and \
        np.array_equal(m.field_id.values[:120], meta.field_id.values) and np.array_equal(m.year.values[:120], meta.year.values) and \
        np.array_equal(m.field_id.values[120:], hmeta.field_id.values) and np.array_equal(m.year.values[120:], hmeta.year.values) and \
        np.array_equal(y2[:120], y)
    log(f'  確認 (a) 225件・多収{int(y2.sum())}・meta225 と同じ順: {ok_a2}')
    if not ok_a2:
        raise SystemExit('拡張の件数・クラスの数・順が想定と違う。止めて報告する')
    th225 = np.vstack([th120, th105])
    F2, bag2 = build_dry(th225, log, '拡張 225件')
    ok_same = np.array_equal(F2[bag2 < 120], F) and np.array_equal(bag2[bag2 < 120], bag)
    log(f'  確認 [拡張] 120件側の乾燥期間が主と同じ: {ok_same}')
    if not ok_same:
        raise SystemExit('拡張の120件側が主と合わない。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = a130.perm_matrix(g2, 225, P, 1162, log, '拡張')
    R2 = run_one('MIL_DRY_x', F2, bag2, y2, sp2, PI2, out_dir, log)
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    ref_x = float(sm128.loc['MIL_GBC_x', 'ext_auc'])
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    n2 = Sgc.shape[0]
    res2 = {'MIL_GBC': {'S': Sgc, 'seed': [{'all_auc': ref_x}]},
            'MIL_DRY': {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]}}
    import run_A128 as a128
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    W2, B2 = a130.wb(res2['MIL_DRY']['S'], m, sp2)
    rows.append(row('拡張 225件', 'MIL_DRY_x', R2, P, W2, B2,
                    {'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    dd2, _ = s39.diffs(res2, [('MIL_DRY', 'MIL_GBC')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    cs2 = pd.DataFrame({'MIL_GBC': Sgc.mean(axis=(0, 1)), 'MIL_DRY': R2['S'].mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r = dd[dd.comparison == 'MIL_DRY − MIL_GBC'].iloc[0]
        pm, px = R['p'], R2['p']
        if pm < 0.05 and px < 0.05:
            msg = '読み方1: 主・拡張とも p < 0.05' + ('(MIL_DRY − MIL_GBC の下端 > 0 → 成功)' if r.boot_q025 > 0 else '(MIL_GBC と区間で区別できない / 下側)')
        elif pm < 0.05:
            msg = '読み方2: 主 p < 0.05、拡張 p ≥ 0.05'
        else:
            msg = '読み方3: 主 p ≥ 0.05'
        log(f'\n[判定] {msg}。MIL_DRY − MIL_GBC 主 {r.point_pooled_pairs:+.4f} [{r.boot_q025:+.4f}, {r.boot_q975:+.4f}]')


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
    log(f'A139({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-162')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
