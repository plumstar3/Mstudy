"""
A145(AEXP-145): 学習も袋の上位に合わせた MIL(mi-SVM 風、MIL_MI3)
(Q-167、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-25 §7-4・12-26 §7-5)。

  0回目     A120 の fold_job と同じ学習(特徴量11個、HistGradientBoosting 設定固定、重み 1 / 袋のイベント数)
  1・2回目  直前のモデルの決定関数を学習 fold のイベントに当て、多収の袋は上位 k = 3 のイベントだけを正
            (残りの多収のイベントは除く)、低収の袋は全イベントを負。重みは袋ごとの合計が1。学び直しは計2回で固定
  集約      2回目のモデルのテストの袋で上位 k = 3 の平均(A134 の topk_agg)。記述として同じモデルの平均の集約
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([167, i])
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1167, i])
  差        主: MI3 − MIL_GBC_top3(A134、判定)、MI3 − MIL_GBC(A120)、MI3 − NP(段階39 乱数0〜9)
            拡張: MI3_x − MIL_GBC_top3_x(A134)、MI3_x − MIL_GBC_x(A128)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A145/run_A145.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A145/run_A145.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A145/(試運転は trial/)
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
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120', 'A128', 'A130', 'A134'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
import run_A134 as a134  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A145')
K = 3
N_REFIT = 2


def rank_in_bag(s, b):
    """各イベントの袋の中での決定関数の順位(0 が最大)。同点は lexsort の順で決定的"""
    o = np.lexsort((-s, b))
    bs = b[o]
    start = np.r_[0, np.flatnonzero(np.diff(bs)) + 1]
    gs = np.repeat(start, np.diff(np.r_[start, len(bs)]))
    r = np.empty(len(s), dtype=int)
    r[o] = np.arange(len(bs)) - gs
    return r


def agg_mean(s, idx, n_te, ncnt):
    tot = np.bincount(idx, weights=s, minlength=n_te)
    return np.where(ncnt > 0, tot / np.maximum(ncnt, 1), 0.0)


def fold_job(F, bag, tr, te, Yall):
    warnings.filterwarnings('ignore')
    trm = np.isin(bag, tr)
    tem = np.isin(bag, te)
    Ftr, btr = F[trm], bag[trm]
    Fte, bte = F[tem], bag[tem]
    cnt = np.bincount(btr, minlength=bag.max() + 1)
    w0 = 1.0 / cnt[btr]
    pos = {b: j for j, b in enumerate(te)}
    idx = np.array([pos[b] for b in bte], dtype=int)
    ncnt = np.bincount(idx, minlength=len(te))
    m = Yall.shape[0]
    s_all = np.zeros((m, len(bte)))
    mean_fin = np.zeros((m, len(te)))
    out = {}
    for i in range(m):
        ye = Yall[i][btr]
        mdl = a120.make_gb().fit(Ftr, ye, sample_weight=w0)
        if i == 0:
            s0 = mdl.decision_function(Fte)
            out['mean0'] = agg_mean(s0, idx, len(te), ncnt)[None]
            out['top0'] = a134.topk_agg(s0[None], idx, len(te))
        sel_prev = None
        for it in range(N_REFIT):
            r = rank_in_bag(mdl.decision_function(Ftr), btr)
            keep = (ye == 0) | (r < K)
            if i == 0:
                npos = np.bincount(btr[keep & (ye == 1)], minlength=bag.max() + 1)[np.unique(btr[ye == 1])]
                nneg_ok = bool(np.all(keep[ye == 0]))
                if not (np.all(npos == K) and nneg_ok):
                    raise SystemExit('多収の袋の正のイベントが3個でない、または低収の袋のイベントが欠けた。止めて報告する')
                sel = keep & (ye == 1)
                if sel_prev is not None:
                    out['switch'] = float(np.mean(sel_prev[sel_prev] != sel[sel_prev]))
                sel_prev = sel
            w = np.where(ye == 1, 1.0 / K, w0)
            mdl = a120.make_gb().fit(Ftr[keep], ye[keep], sample_weight=w[keep])
        s = mdl.decision_function(Fte)
        s_all[i] = s
        mean_fin[i] = agg_mean(s, idx, len(te), ncnt)
    out['top'] = a134.topk_agg(s_all, idx, len(te))
    out['mean_fin'] = mean_fin[:1]
    out['chk'] = float(np.max(np.abs(out['top'][0] - a134.topk_loop(s_all[0], idx, len(te)))))
    return out


def run_set(tag, F, bag, y, sp, PI, out_dir, log, ref_mean_auc, ref_top_auc):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(fold_job, lambda tr, te: (F, bag, tr, te, Yall), sp,
                          {'P': P, 'n': len(y), 'feats': a120.FEATS, 'n_inst': len(bag), 'k': K,
                           'n_refit': N_REFIT, 'name': tag},
                          out_dir, tag, log)
    chk = max(r['chk'] for r in res)
    log(f'  確認 [{tag}] 上位 {K} の集約の2つの実装の差の最大 {chk:.2e}')
    if chk > 1e-12:
        raise SystemExit('上位 k の集約の2つの実装が合わない。止めて報告する')
    log(f'  確認 (e) [{tag}] 各回の多収の袋の正のイベントは3個、低収の袋は全イベント: True(違えば fold の中で停止)')
    a_m0 = float(np.nanmean(a113.fold_aucs([r['mean0'] for r in res], y[None, :], sp)[0][:, 0]))
    a_t0 = float(np.nanmean(a113.fold_aucs([r['top0'] for r in res], y[None, :], sp)[0][:, 0]))
    ok_m = abs(a_m0 - ref_mean_auc) < 1e-9
    ok_t = abs(a_t0 - ref_top_auc) < 1e-9
    log(f'  確認 (b) [{tag}] 0回目の平均の集約 {a_m0:.6f}(保存値 {ref_mean_auc:.6f}、一致 {ok_m})、'
        f'0回目の上位3 {a_t0:.6f}(保存値 {ref_top_auc:.6f}、一致 {ok_t})')
    if not (ok_m and ok_t):
        raise SystemExit('0回目のモデルが保存値を再現しない。止めて報告する')
    sw = np.mean([r['switch'] for r in res])
    log(f'  [{tag}] 1回目と2回目で入れ替わった正のイベントの割合(観測のラベル、fold の平均) {sw:.3f}')
    a_mf = float(np.nanmean(a113.fold_aucs([r['mean_fin'] for r in res], y[None, :], sp)[0][:, 0]))
    log(f'  [{tag}] 記述: 2回目のモデルで平均の集約にした AUC {a_mf:.4f}(p なし)')
    A, Bc, S = a113.fold_aucs([r['top'] for r in res], Yall, sp)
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
            'auc_mean_fin': a_mf, 'switch': sw}


def row(ev, tag, R, P, W, B, extra=None):
    d = {'eval': ev, 'config': tag, 'auc': R['auc'], 'bacc': R['bacc'], 'n_perm': P,
         'null_mean': float(np.nanmean(R['null'])) if P else np.nan,
         'auc_null_q95': float(np.nanquantile(R['null'], .95)) if P else np.nan,
         'p': R['p'], 'wilson_lo': R['lo'], 'wilson_hi': R['hi'], 'p_lt_005': R['p'] < 0.05,
         'W_pooled': W, 'B_pooled': B, 'auc_mean_agg_final_model': R['auc_mean_fin'], 'switch_frac': R['switch']}
    d.update(extra or {})
    return d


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
    log(f'  袋のイベントの数(ラベルなし): 最小 {nev.min()}、中央値 {np.median(nev):.0f}、最大 {nev.max()}')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 167, log, '主')
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    sm134 = pd.read_csv(os.path.join(AO, 'A134', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    R = run_set('MIL_MI3', F, bag, y, sp, PI, out_dir, log, a120_auc, float(sm134.loc['MIL_GBC_top3', 'auc']))

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    S134 = np.load(os.path.join(AO, 'A134', 'scores_MIL_GBC_top3.npy'))
    res_b = {'MI3': {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}, 'NP': ref,
             'top3': {'S': np.repeat(S134, nref, axis=0), 'seed': [{'all_auc': float(sm134.loc['MIL_GBC_top3', 'auc'])}]},
             'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]}}
    W, B = a130.wb(res_b['MI3']['S'], meta, sp)
    rows.append(row('主 120件', 'MIL_MI3', R, P, W, B))
    dd, _ = s39.diffs(res_b, [('MI3', 'top3'), ('MI3', 'MIL_GBC'), ('MI3', 'NP')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)),
                       'top3': S134.mean(axis=(0, 1)), 'MI3': R['S'].mean(axis=(0, 1))})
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
    PI2 = a130.perm_matrix(g2, 225, P, 1167, log, '拡張')
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    R2 = run_set('MIL_MI3_x', F11, bag2, y2, sp2, PI2, out_dir, log, float(sm128.loc['MIL_GBC_x', 'ext_auc']),
                 float(sm134.loc['MIL_GBC_top3_x', 'auc']))
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    Snp = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    S134x = np.load(os.path.join(AO, 'A134', 'scores_MIL_GBC_top3_x.npy'))
    n2 = Snp.shape[0]
    pseed = pd.read_csv(os.path.join(AO, 'A128', 'per_seed.csv'), encoding='utf-8-sig')
    res2 = {'MI3': {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]},
            'NP': {'S': Snp, 'seed': [{'all_auc': a} for a in pseed.NP_x.values]},
            'top3': {'S': np.repeat(S134x, n2, axis=0), 'seed': [{'all_auc': float(sm134.loc['MIL_GBC_top3_x', 'auc'])}]},
            'MIL_GBC': {'S': np.repeat(Sgc, n2, axis=0), 'seed': [{'all_auc': float(sm128.loc['MIL_GBC_x', 'ext_auc'])}]}}
    W2, B2 = a130.wb(res2['MI3']['S'], m, sp2)
    rows.append(row('拡張 225件', 'MIL_MI3_x', R2, P, W2, B2,
                    {'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    dd2, _ = s39.diffs(res2, [('MI3', 'top3'), ('MI3', 'MIL_GBC'), ('MI3', 'NP')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    Sm2 = pd.DataFrame({'NP': Snp.mean(axis=(0, 1)), 'MIL_GBC': Sgc.mean(axis=(0, 1)),
                        'top3': S134x.mean(axis=(0, 1)), 'MI3': R2['S'].mean(axis=(0, 1))})
    cs2 = Sm2.corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r_t = dd[dd.comparison.str.contains('top3')].iloc[0]
        lo_t, hi_t = float(r_t.boot_q025), float(r_t.boot_q975)
        if R['p'] >= 0.05:
            msg = '読み方4: 主の p ≥ 0.05'
        elif lo_t > 0:
            msg = '読み方1: 主の p < 0.05 かつ MI3 − MIL_GBC_top3 の区間の下端 > 0'
        elif hi_t < 0:
            msg = '読み方3: MI3 − MIL_GBC_top3 の区間の上端 < 0'
        else:
            msg = '読み方2: 主の p < 0.05 だが MI3 − MIL_GBC_top3 の区間は0を含む'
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
    log(f'A145({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-167')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
