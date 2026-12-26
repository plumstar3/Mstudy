"""
A144(AEXP-144): MIL_GBC(A120)の11列に、雨の後4・5日目の日単位の減少 d4・d5 を足した13列(MIL_GBC_d5)
(Q-166、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-26 §7-4)。

  d4・d5    段階39 の day_table(K = 3)と同じ規則を K = 5 に伸ばす。雨の区間の終わり t_end の翌日から数え、
            窓の外(t > 59)か次の雨の日(Δθ > 0)で打ち切る。打ち切られる前の4・5日目の Δθ(≤ 0)、無ければ0
            イベントの集合・ほかの11列(n_post・dsum_prev・dsum_next は1〜3日目のまま)は変えない
  学習      A120 の fold_job そのまま(HistGradientBoosting 設定固定、重み 1 / 袋のイベント数、袋は決定関数の平均)
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([166, i])
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1166, i])
  差        主: MIL_GBC_d5 − MIL_GBC(A120 の保存スコア、判定)、− NP(段階39 乱数0〜9)
            拡張: MIL_GBC_d5_x − MIL_GBC_x(A128 の保存スコア)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A144/run_A144.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A144/run_A144.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A144/(試運転は trial/)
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
import run_A114 as a114  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
import run_A138 as a138  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A144')
KX = 5


def post_days(th, K):
    """a114.events と同じ順・同じ規則で、各イベントの1〜K日目の Δθ(打ち切り後は0)と袋を返す"""
    pre = th[:, 1:4] - th[:, 0:3]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), np.diff(th[:, 3:], axis=1)], axis=1)   # t = −2 … 59
    rain_ext = dext > 0
    Dk, bag = [], []
    for i in range(len(th)):
        for s_, e_ in s38.s29_runs(rain_ext[i]):
            te_ = e_ - 2
            row = np.zeros(K)
            n3 = 0
            for t in range(te_ + 1, te_ + K + 1):
                if t > 59 or rain_ext[i, t + 2]:
                    break
                if t >= 1:
                    row[t - te_ - 1] = dext[i, t + 2]
                    if t - te_ <= s38.K:
                        n3 += 1
            if n3 == 0:                      # NP の日が1日も無いイベントは a114.events でも除かれる
                continue
            Dk.append(row)
            bag.append(i)
    return np.array(Dk), np.array(bag)


def add_d45(th, F11, bag, log, tag):
    Dk, bk = post_days(th, KX)
    ok_n = len(Dk) == len(F11) and np.array_equal(bk, bag)
    ok_d = ok_n and np.allclose(Dk[:, :3], F11[:, 1:4], rtol=0, atol=1e-12)
    ok_s = bool((Dk <= 0).all()) if ok_n else False
    nz = (Dk[:, 3:] != 0).mean(axis=0) if ok_n else [np.nan, np.nan]
    log(f'  確認 (c) [{tag}] イベントの数・袋が同じ {ok_n}({len(Dk)} 個)、1〜3日目が既存の d1〜d3 と一致 {ok_d}、'
        f'1〜5日目 ≤ 0 {ok_s}。0でない割合 d4 {nz[0]:.3f}・d5 {nz[1]:.3f}(ラベルなし)')
    if not (ok_n and ok_d and ok_s):
        raise SystemExit('d4・d5 の組み立てが既存のイベントと合わない。止めて報告する')
    return np.c_[F11, Dk[:, 3:]]


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, diff_rows, corr_rows = [], [], []
    nm = 'MIL_GBC_d5'

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 120件・多収61: True')
    TH, m38 = s38.load_cases()
    th120, ok_t = s38.theta_ext(TH, m38)
    if not (ok_t and np.array_equal(m38.field_id.values, meta.field_id.values)):
        raise SystemExit('120件の theta の順が合わない。止めて報告する')
    F13 = add_d45(th120, F, bag, log, '主')
    log('  加えた2列の要約(ラベルなし)\n' + pd.DataFrame(F13[:, 11:], columns=['d4', 'd5']).describe().round(4).to_string())
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 0〜19')
    g = meta.muniyear.to_numpy(dtype=str)
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    Rf = a138.run_one('full11', F, bag, y, sp, np.zeros((0, 120), int), out_dir, log)
    ok_b = abs(Rf['auc'] - a120_auc) < 1e-9
    log(f'  確認 (b) [主] 11列の観測 {Rf["auc"]:.6f}、A120 の保存値 {a120_auc:.6f}、一致 {ok_b}')
    if not ok_b:
        raise SystemExit('11列の観測が A120 を再現しない。止めて報告する')
    PI = a130.perm_matrix(g, 120, P, 166, log, '主')

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    res_b = {'NP': ref, 'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]}}
    R = a138.run_one(nm, F13, bag, y, sp, PI, out_dir, log)
    res_b[nm] = {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}
    W, B = a130.wb(res_b[nm]['S'], meta, sp)
    rows.append(a138.row('主 120件', nm, R, P, W, B))
    dd, _ = s39.diffs(res_b, [(nm, 'MIL_GBC'), (nm, 'NP')], meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    cs = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)),
                       nm: R['S'].mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs.assign(eval='主 120件'))
    log('  OOF スコアの相関(Spearman)\n' + cs.round(3).to_string())

    # 参考: 全120件で学習した置換重要度(学習データの上、記述)
    from sklearn.inspection import permutation_importance
    nev = np.bincount(bag, minlength=120)
    w = 1.0 / nev[bag]
    gb = a120.make_gb().fit(F13, y[bag], sample_weight=w)
    pim = permutation_importance(gb, F13, y[bag], scoring='roc_auc', n_repeats=20, random_state=0, sample_weight=w)
    imp = pd.DataFrame({'feature': a120.FEATS + ['d4', 'd5'], 'importance_mean': pim.importances_mean,
                        'importance_sd': pim.importances_std})
    imp.to_csv(os.path.join(out_dir, 'perm_importance_all120.csv'), index=False, encoding='utf-8-sig')
    log('  参考: 全120件の置換重要度(学習データの上)\n' + imp.round(4).to_string(index=False))

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    ok_a2 = len(y2) == 225 and int(y2.sum()) == 114
    log(f'  確認 (a) 225件・多収{int(y2.sum())}: {ok_a2}')
    if not ok_a2:
        raise SystemExit('拡張の件数・クラスの数が想定と違う。止めて報告する')
    thh, hmeta = a114.holdout_theta(log)
    th225 = np.vstack([th120, thh])
    F13x = add_d45(th225, F11, bag2, log, '拡張')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 0〜19')
    g2 = m.muniyear.to_numpy(dtype=str)
    sm128 = pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    ref_x = float(sm128.loc['MIL_GBC_x', 'ext_auc'])
    Rf2 = a138.run_one('full11_x', F11, bag2, y2, sp2, np.zeros((0, 225), int), out_dir, log)
    ok_b2 = abs(Rf2['auc'] - ref_x) < 1e-9
    log(f'  確認 (b) [拡張] 11列の観測 {Rf2["auc"]:.6f}、A128 の保存値 {ref_x:.6f}、一致 {ok_b2}')
    if not ok_b2:
        raise SystemExit('11列の観測が A128 を再現しない。止めて報告する')
    PI2 = a130.perm_matrix(g2, 225, P, 1166, log, '拡張')
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    n2 = Sgc.shape[0]
    res2 = {'MIL_GBC': {'S': Sgc, 'seed': [{'all_auc': ref_x}]}}
    tag = nm + '_x'
    R2 = a138.run_one(tag, F13x, bag2, y2, sp2, PI2, out_dir, log)
    res2[nm] = {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]}
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    W2, B2 = a130.wb(res2[nm]['S'], m, sp2)
    rows.append(a138.row('拡張 225件', tag, R2, P, W2, B2,
                         {'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    dd2, _ = s39.diffs(res2, [(nm, 'MIL_GBC')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    cs2 = pd.DataFrame({'MIL_GBC': Sgc.mean(axis=(0, 1)), nm: R2['S'].mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r = dd[dd.comparison == f'{nm} − MIL_GBC'].iloc[0]
        p = R['p']
        if p < 0.05 and r.boot_q025 > 0:
            msg = '読み方1: 主 p < 0.05 かつ区間の下端 > 0'
        elif r.boot_q975 < 0:
            msg = '読み方3: 区間の上端 < 0(加えると下がる)'
        elif p < 0.05:
            msg = '読み方2: 主 p < 0.05 かつ区間が0を含む'
        else:
            msg = '読み方4: 主 p ≥ 0.05 かつ区間が0を含む'
        log(f'\n[判定] {nm} − MIL_GBC {r.point_pooled_pairs:+.4f} [{r.boot_q025:+.4f}, {r.boot_q975:+.4f}]、主 p {p:.4f} → {msg}')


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
    log(f'A144({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-166')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
