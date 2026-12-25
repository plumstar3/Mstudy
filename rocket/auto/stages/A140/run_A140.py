"""
A140(AEXP-140): MIL_GBC(A120)から減少の大きさの6列(DEC + NBR)を同時に除いた版 drop_MAG
(Q-161、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入)。

  残す列    rise, t_end, rain_len, gap_prev, gap_next(5列)
  除く列    d1, d2, d3, n_post(DEC)+ dsum_prev, dsum_next(NBR)
  学習      A120 の fold_job そのまま(A138 と同じ)
  主        120件、make_splits(y, muniCd, 5, 20, 0)、置換1000回 default_rng([161, i])
  拡張      225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回 default_rng([1161, i])
  差        主: drop_MAG − MIL_GBC(A120)、− NP(段階39 乱数0〜9)、− drop_DEC(A138、参考)
            拡張: drop_MAG_x − MIL_GBC_x(A128)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A140/run_A140.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A140/run_A140.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A140/(試運転は trial/)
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
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
import run_A130 as a130  # noqa: E402
import run_A138 as a138  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s6, s13 = a39.s39, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A140')
DROP = a138.GROUPS['DEC'] + a138.GROUPS['NBR']
KEEP = [j for j, c in enumerate(a120.FEATS) if c not in set(DROP)]


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    kept = [a120.FEATS[j] for j in KEEP]
    ok_e = len(kept) == 5 and not (set(kept) & set(DROP)) and len(DROP) == 6
    log(f'  確認 (e) 残す列 {kept}、除く列 {DROP}: {ok_e}')
    if not ok_e:
        raise SystemExit('列の定義が想定と違う。止めて報告する')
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
    Rf = a138.run_one('full11', F, bag, y, sp, np.zeros((0, 120), int), out_dir, log)
    ok_b = abs(Rf['auc'] - a120_auc) < 1e-9
    log(f'  確認 (b) [主] 11個の観測 {Rf["auc"]:.6f}、A120 の保存値 {a120_auc:.6f}、一致 {ok_b}')
    if not ok_b:
        raise SystemExit('11個の観測が A120 を再現しない。止めて報告する')
    PI = a130.perm_matrix(g, 120, P, 161, log, '主')

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S120 = np.load(os.path.join(AO, 'A120', 'scores_MIL_GBC.npy'))
    Sdec = np.load(os.path.join(AO, 'A138', 'scores_drop_DEC.npy'))
    res_b = {'NP': ref,
             'MIL_GBC': {'S': np.repeat(S120, nref, axis=0), 'seed': [{'all_auc': a120_auc}]},
             'drop_DEC': {'S': np.repeat(Sdec, nref, axis=0), 'seed': [{'all_auc': np.nan}]}}
    cfg = 'drop_MAG'
    R = a138.run_one(cfg, F[:, KEEP], bag, y, sp, PI, out_dir, log)
    res_b[cfg] = {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}
    W, B = a130.wb(res_b[cfg]['S'], meta, sp)
    rows.append(a138.row('主 120件', cfg, R, P, W, B, {'dropped': ','.join(DROP)}))
    pairs = [(cfg, 'MIL_GBC'), (cfg, 'NP'), (cfg, 'drop_DEC')]
    dd, _ = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    Sm = {'drop_MAG': R['S'].mean(axis=(0, 1)), 'MIL_GBC': S120.mean(axis=(0, 1)),
          'NP': ref['S'].mean(axis=(0, 1)), 'drop_DEC': Sdec.mean(axis=(0, 1))}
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
    Rf2 = a138.run_one('full11_x', F11, bag2, y2, sp2, np.zeros((0, 225), int), out_dir, log)
    ok_b2 = abs(Rf2['auc'] - ref_x) < 1e-9
    log(f'  確認 (b) [拡張] 11個の観測 {Rf2["auc"]:.6f}、A128 の保存値 {ref_x:.6f}、一致 {ok_b2}')
    if not ok_b2:
        raise SystemExit('11個の観測が A128 を再現しない。止めて報告する')
    PI2 = a130.perm_matrix(g2, 225, P, 1161, log, '拡張')
    Sgc = np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy'))
    n2 = Sgc.shape[0]
    res2 = {'MIL_GBC': {'S': Sgc, 'seed': [{'all_auc': ref_x}]}}
    R2 = a138.run_one(cfg + '_x', F11[:, KEEP], bag2, y2, sp2, PI2, out_dir, log)
    res2[cfg] = {'S': np.repeat(R2['S'], n2, axis=0), 'seed': [{'all_auc': R2['auc']}]}
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)
    W2, B2 = a130.wb(res2[cfg]['S'], m, sp2)
    rows.append(a138.row('拡張 225件', cfg + '_x', R2, P, W2, B2,
                         {'dropped': ','.join(DROP), 'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    dd2, _ = s39.diffs(res2, [(cfg, 'MIL_GBC')], m, sp2, n_boot, '拡張 225件')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))
    cs2 = pd.DataFrame({'drop_MAG': R2['S'].mean(axis=(0, 1)), 'MIL_GBC': Sgc.mean(axis=(0, 1))}).corr(method='spearman')
    corr_rows.append(cs2.assign(eval='拡張 225件'))
    log('  OOF スコアの相関(Spearman)\n' + cs2.round(3).to_string())

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(corr_rows).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    if P:
        r = dd[dd.comparison == 'drop_MAG − MIL_GBC'].iloc[0]
        lo, hi = r.boot_q025, r.boot_q975
        sig = R['p'] < 0.05
        if sig and hi >= 0:
            msg = '読み方1: 主 p < 0.05、drop_MAG − MIL_GBC の区間は0を含むか上側'
        elif sig:
            msg = '読み方2: 主 p < 0.05、区間の上端 < 0'
        elif hi < 0:
            msg = '読み方3: 主 p ≥ 0.05、区間の上端 < 0'
        else:
            msg = '読み方4: 主 p ≥ 0.05、区間は0を含む'
        log(f'  drop_MAG − MIL_GBC {r.point_pooled_pairs:+.4f} [{lo:+.4f}, {hi:+.4f}]、主 p {R["p"]:.4f}')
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
    log(f'A140({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-161')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
