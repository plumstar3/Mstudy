"""
A138(AEXP-138): MIL_GBC(A120)から特徴量の群を1つずつ除いた5版で、どの群が識別に要るかを見る
(Q-160、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-25 §7-1)。

  群        G_RISE [rise] / G_DEC [d1, d2, d3, n_post] / G_TIME [t_end, rain_len]
            G_GAP [gap_prev, gap_next] / G_NBR [dsum_prev, dsum_next]
  学習      A120 の fold_job そのまま(HistGradientBoosting 設定固定、重み 1 / 袋のイベント数、袋は決定関数の平均)
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([160, i])(5版で共通)
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1160, i])(共通)
  差        主: drop_g − MIL_GBC(A120 の保存スコア)、drop_g − NP(段階39 乱数0〜9)
            拡張: drop_g_x − MIL_GBC_x(A128 の保存スコア)
  確認 (b)  11個すべての観測(置換なし)が A120・A128 の保存値と一致

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A138/run_A138.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A138/run_A138.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A138/(試運転は trial/)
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
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A138')
GROUPS = {
    'RISE': ['rise'],
    'DEC': ['d1', 'd2', 'd3', 'n_post'],
    'TIME': ['t_end', 'rain_len'],
    'GAP': ['gap_prev', 'gap_next'],
    'NBR': ['dsum_prev', 'dsum_next'],
}


def check_groups(log):
    allc = [c for g in GROUPS.values() for c in g]
    ok = sorted(allc) == sorted(a120.FEATS) and len(allc) == len(set(allc)) == 11
    log(f'  確認 (e) 5群が11列を重なり・漏れなく覆う: {ok}')
    if not ok:
        raise SystemExit('群の定義が特徴量と合わない。止めて報告する')


def cols_without(g):
    drop = set(GROUPS[g])
    return [j for j, c in enumerate(a120.FEATS) if c not in drop]


def run_one(tag, F, bag, y, sp, PI, out_dir, log):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(a120.fold_job, lambda tr, te: (F, bag, tr, te, Yall), sp,
                          {'P': P, 'n': len(y), 'n_feat': F.shape[1], 'n_inst': len(bag), 'name': tag},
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
    check_groups(log)
    rows, diff_rows, corr_rows = [], [], []

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 120件・多収61: True')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    Rf = run_one('full11', F, bag, y, sp, np.zeros((0, 120), int), out_dir, log)
    ok_b = abs(Rf['auc'] - a120_auc) < 1e-9
    log(f'  確認 (b) [主] 11個の観測 {Rf["auc"]:.6f}、A120 の保存値 {a120_auc:.6f}、一致 {ok_b}')
    if not ok_b:
        raise SystemExit('11個の観測が A120 を再現しない。止めて報告する')
    PI = a130.perm_matrix(g, 120, P, 160, log, '主')

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'NP': ref, 'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]}}
    pairs = []
    Sm = {'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1))}
    for gname in GROUPS:
        cfg = f'drop_{gname}'
        R = run_one(cfg, F[:, cols_without(gname)], bag, y, sp, PI, out_dir, log)
        res_b[cfg] = {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}
        W, B = a130.wb(res_b[cfg]['S'], meta, sp)
        rows.append(row('主 120件', cfg, R, P, W, B, {'dropped': ','.join(GROUPS[gname])}))
        pairs += [(cfg, 'MIL_GBC'), (cfg, 'NP')]
        Sm[cfg] = R['S'].mean(axis=(0, 1))
    dd, _ = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    cs = pd.DataFrame(Sm).corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    ok_a2 = len(y2) == 225 and int(y2.sum()) == 114
    log(f'  確認 (a) 225件・多収{int(y2.sum())}: {ok_a2}')
    if not ok_a2:
        raise SystemExit('拡張の件数・クラスの数が想定と違う。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    ref_x = float(sm128.loc['MIL_GBC_x', 'ext_auc'])
    Rf2 = run_one('full11_x', F11, bag2, y2, sp2, np.zeros((0, 225), int), out_dir, log)
    ok_b2 = abs(Rf2['auc'] - ref_x) < 1e-9
    log(f'  確認 (b) [拡張] 11個の観測 {Rf2["auc"]:.6f}、A128 の保存値 {ref_x:.6f}、一致 {ok_b2}')
    if not ok_b2:
        raise SystemExit('11個の観測が A128 を再現しない。止めて報告する')
    PI2 = a130.perm_matrix(g2, 225, P, 1160, log, '拡張')
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    n2 = Sgc.shape[0]
    res2 = {'MIL_GBC': {'S': Sgc, 'seed': [{'all_auc': ref_x}]}}
    pairs2 = []
    Sm2 = {'MIL_GBC': Sgc.mean(axis=(0, 1))}
    for gname in GROUPS:
        cfg = f'drop_{gname}'
        tag = cfg + '_x'
        R2 = run_one(tag, F11[:, cols_without(gname)], bag2, y2, sp2, PI2, out_dir, log)
        res2[cfg] = {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]}
        sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
        W2, B2 = a130.wb(res2[cfg]['S'], m, sp2)
        rows.append(row('拡張 225件', tag, R2, P, W2, B2, {'dropped': ','.join(GROUPS[gname]),
                                                          'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
        pairs2.append((cfg, 'MIL_GBC'))
        Sm2[cfg] = R2['S'].mean(axis=(0, 1))
    dd2, _ = s39.diffs(res2, pairs2, m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    cs2 = pd.DataFrame(Sm2).corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dall = pd.concat(diff_rows)
    dall.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        verdicts = []
        for gname in GROUPS:
            r = dd[dd.comparison == f'drop_{gname} − MIL_GBC'].iloc[0]
            v = '下がる' if r.boot_q975 < 0 else ('上がる' if r.boot_q025 > 0 else '区別できない')
            verdicts.append((gname, v))
            log(f'  [群 {gname}] drop − MIL_GBC {r.point_pooled_pairs:+.4f} [{r.boot_q025:+.4f}, {r.boot_q975:+.4f}] → {v}')
        main_rows = sm[sm['eval'] == '主 120件']
        if any(v == '下がる' for _, v in verdicts):
            msg = '読み方1: 「下がる」群がある(' + ','.join(gn for gn, v in verdicts if v == '下がる') + ')'
        elif (main_rows.p >= 0.05).any():
            msg = '読み方2: 「下がる」群は無いが、主の p ≥ 0.05 の版がある(' + ','.join(main_rows.config[main_rows.p >= 0.05]) + ')'
        else:
            msg = '読み方3: 「下がる」群が無く、5版すべて主の p < 0.05'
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
    log(f'A138({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-160')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
