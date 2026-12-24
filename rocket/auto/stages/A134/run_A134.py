"""
A134(AEXP-134): MIL_GBC の袋のまとめ方だけを「イベントの決定関数の平均」→「上位 k = 3 の平均」に変える
(Q-151、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-24 §7-1)。

  学習      A120 の fold_job と同じ(特徴量11個、HistGradientBoosting 設定固定、重み 1 / 袋のイベント数)
  集約      MIL_GBC_top3: テストの袋のイベントの決定関数の大きい方から3個の平均(3個未満は全部の平均、0個は0)
            同じモデルから平均の集約も出し、観測が A120・A128 と一致することを確かめる(平均の集約の p は出さない)
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([157, i])
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1157, i])
  差        主: top3 − NP(段階39 乱数0〜9)、top3 − MIL_GBC(A120 の保存スコア)
            拡張: top3_x − NP_x(A128 の保存スコア)、top3_x − MIL_GBC_x(A128 の保存スコア)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A134/run_A134.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A134/run_A134.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A134/(試運転は trial/)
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
OUT_MAIN = os.path.join(AO, 'A134')
K = 3


def topk_agg(s_all, idx, n_te, k=K):
    """s_all: (m, n_inst_te) の決定関数、idx: 各イベントのテストの袋の位置。戻り値 (m, n_te)"""
    out = np.zeros((s_all.shape[0], n_te))
    for b in range(n_te):
        cols = np.flatnonzero(idx == b)
        if len(cols) == 0:
            continue
        srt = np.sort(s_all[:, cols], axis=1)
        out[:, b] = srt[:, -min(k, len(cols)):].mean(axis=1)
    return out


def topk_loop(s, idx, n_te, k=K):
    """確認用の独立な実装(純 Python、1行)"""
    out = []
    for b in range(n_te):
        v = sorted([float(s[e]) for e in range(len(s)) if int(idx[e]) == b], reverse=True)
        out.append(sum(v[:k]) / len(v[:k]) if v else 0.0)
    return np.array(out)


def fold_job(F, bag, tr, te, Yall):
    """A120 の fold_job と同じ学習。平均と上位 k の平均の2つの集約を返す"""
    warnings.filterwarnings('ignore')
    trm = np.isin(bag, tr)
    tem = np.isin(bag, te)
    Ftr, btr = F[trm], bag[trm]
    Fte, bte = F[tem], bag[tem]
    cnt = np.bincount(btr, minlength=bag.max() + 1)
    w = 1.0 / cnt[btr]
    pos = {b: j for j, b in enumerate(te)}
    idx = np.array([pos[b] for b in bte], dtype=int)
    ncnt = np.bincount(idx, minlength=len(te))
    m = Yall.shape[0]
    s_all = np.zeros((m, len(bte)))
    mean = np.zeros((m, len(te)))
    for i in range(m):
        s = a120.make_gb().fit(Ftr, Yall[i][btr], sample_weight=w).decision_function(Fte)
        s_all[i] = s
        tot = np.bincount(idx, weights=s, minlength=len(te))
        mean[i] = np.where(ncnt > 0, tot / np.maximum(ncnt, 1), 0.0)
    top = topk_agg(s_all, idx, len(te))
    chk = float(np.max(np.abs(top[0] - topk_loop(s_all[0], idx, len(te)))))
    return {'mean': mean, 'top': top, 'chk': chk, 'nbag_lt3': int(((ncnt > 0) & (ncnt < K)).sum()), 'nbag0': int((ncnt == 0).sum())}


def run_set(tag, F, bag, y, sp, PI, out_dir, log, ref_mean_auc):
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(fold_job, lambda tr, te: (F, bag, tr, te, Yall), sp,
                          {'P': P, 'n': len(y), 'feats': a120.FEATS, 'n_inst': len(bag), 'k': K, 'name': tag},
                          out_dir, tag, log)
    chk = max(r['chk'] for r in res)
    log(f'  確認 (e) [{tag}] 上位 {K} の集約の2つの実装の差の最大 {chk:.2e}(全 fold の観測)')
    if chk > 1e-12:
        raise SystemExit('上位 k の集約の2つの実装が合わない。止めて報告する')
    Am, _, _ = a113.fold_aucs([r['mean'][:1] for r in res], y[None, :], sp)
    auc_mean = float(np.nanmean(Am[:, 0]))
    ok_b = abs(auc_mean - ref_mean_auc) < 1e-9
    log(f'  確認 (b) [{tag}] 平均の集約の観測 {auc_mean:.6f}、保存値 {ref_mean_auc:.6f}、一致 {ok_b}')
    if not ok_b:
        raise SystemExit('平均の集約が保存値を再現しない。止めて報告する')
    A, Bc, S = a113.fold_aucs([r['top'] for r in res], Yall, sp)
    auc = float(np.nanmean(A[:, 0]))
    null = np.nanmean(A[:, 1:], axis=0) if P else np.zeros(0)
    p = (int(np.sum(null >= auc)) + 1) / (P + 1) if P else np.nan
    lo, hi = a39.wilson(p, P) if P else (np.nan, np.nan)
    lt3 = np.mean([r['nbag_lt3'] for r in res])
    log(f'  [{tag}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}'
        f'  テストの袋でイベント3個未満の平均 {lt3:.2f} 個 / fold')
    if P:
        log(f'  [{tag}] 帰無: 平均 {np.nanmean(null):.4f}、95%点 {np.nanquantile(null, .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'null_{tag}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{tag}.npy'), S[None])
    return {'S': S[None], 'auc': auc, 'bacc': float(np.nanmean(Bc[:, 0])), 'null': null, 'p': p, 'lo': lo, 'hi': hi}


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
    log(f'  袋のイベントの数(ラベルなし): 0個 {int((nev == 0).sum())}、1〜2個 {int(((nev > 0) & (nev < K)).sum())}、'
        f'3個以上 {int((nev >= K).sum())}、中央値 {np.median(nev):.0f}、範囲 {nev.min()}〜{nev.max()}')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 157, log, '主')
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    R = run_set('MIL_GBC_top3', F, bag, y, sp, PI, out_dir, log, a120_auc)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'top3': {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}, 'NP': ref,
             'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]}}
    W, B = a130.wb(res_b['top3']['S'], meta, sp)
    rows.append({'eval': '主 120件', 'config': 'MIL_GBC_top3', 'auc': R['auc'], 'bacc': R['bacc'], 'n_perm': P,
                 'null_mean': float(np.nanmean(R['null'])) if P else np.nan,
                 'auc_null_q95': float(np.nanquantile(R['null'], .95)) if P else np.nan,
                 'p': R['p'], 'wilson_lo': R['lo'], 'wilson_hi': R['hi'], 'p_lt_005': R['p'] < 0.05, 'W_pooled': W, 'B_pooled': B})
    dd, _ = s39.diffs(res_b, [('top3', 'MIL_GBC'), ('top3', 'NP')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)), 'top3': R['S'].mean(axis=(0, 1))})
    cs = Sm.corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    log(f'  確認 (a) 225件・多収{int(y2.sum())}: {len(y2) == 225 and int(y2.sum()) == 114}')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = a130.perm_matrix(g2, 225, P, 1157, log, '拡張')
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    R2 = run_set('MIL_GBC_top3_x', F11, bag2, y2, sp2, PI2, out_dir, log, float(sm128.loc['MIL_GBC_x', 'ext_auc']))
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    Snp = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    pseed = pd.read_csv(os.path.join(AO, 'A128', 'per_seed.csv'), encoding='utf-8-sig')
    log(f'  保存値の形: NP_x {Snp.shape}、MIL_GBC_x {Sgc.shape}、NP_x の乱数 {len(pseed)}')
    n2 = Snp.shape[0]
    res2 = {'top3': {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]},
            'NP': {'S': Snp, 'seed': [{'all_auc': a} for a in pseed.NP_x.values]},
            'MIL_GBC': {'S': np.repeat(Sgc, n2, axis=0), 'seed': [{'all_auc': float(sm128.loc['MIL_GBC_x', 'ext_auc'])}]}}
    W2, B2 = a130.wb(res2['top3']['S'], m, sp2)
    rows.append({'eval': '拡張 225件', 'config': 'MIL_GBC_top3_x', 'auc': R2['auc'], 'bacc': R2['bacc'], 'n_perm': P,
                 'null_mean': float(np.nanmean(R2['null'])) if P else np.nan,
                 'auc_null_q95': float(np.nanquantile(R2['null'], .95)) if P else np.nan,
                 'p': R2['p'], 'wilson_lo': R2['lo'], 'wilson_hi': R2['hi'], 'p_lt_005': R2['p'] < 0.05,
                 'W_pooled': W2, 'B_pooled': B2, 'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']})
    dd2, _ = s39.diffs(res2, [('top3', 'MIL_GBC'), ('top3', 'NP')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    Sm2 = pd.DataFrame({'NP': Snp.mean(axis=(0, 1)), 'MIL_GBC': Sgc.mean(axis=(0, 1)), 'top3': R2['S'].mean(axis=(0, 1))})
    cs2 = Sm2.corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        lo_gc = float(dd.loc[dd.comparison.str.contains('MIL_GBC'), 'boot_q025'].iloc[0])
        if R['p'] >= 0.05:
            msg = '読み方3: 主の p ≥ 0.05'
        elif lo_gc > 0:
            msg = '読み方1: 主の p < 0.05 かつ top3 − MIL_GBC の区間の下端 > 0'
        else:
            msg = '読み方2: 主の p < 0.05 だが top3 − MIL_GBC の区間は0を含む'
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
    log(f'A134({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-151')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
