"""
A143(AEXP-143): drop_RISE(A138、MIL_GBC から上昇量 rise を除いた10列)を A130 と同じ形で確かめ直す
(Q-165、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-26 §7-3)。

  (a) 乱数     分割 0〜19 で HistGradientBoosting の random_state 0〜19 の観測(置換なし)。分割 20〜39 の主で rs 1 を1回
  (b) 主       120件、make_splits(y, muniCd, 5, 20, 20)、置換1000回は default_rng([165, i])(市町村×年の中)
      拡張     225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 20)、置換1000回は default_rng([1165, i])
  (c) 差       主: drop_RISE − MIL_GBC(A130 の分割 20〜39 の保存スコア、判定)、drop_RISE − NP(A100、乱数0〜9)
               拡張: drop_RISE_x − MIL_GBC_x(A130 の保存スコア)、drop_RISE_x − NP_x(A130 の途中結果を読むだけ)
  確認         (i) 分割 0〜19・rs 0 が A138 の drop_RISE / drop_RISE_x と一致 (ii) 件数 (iii) 市町村の重なり0
               (iv) 置換は市町村×年の中だけ (v) A130 の保存スコアから A130 の AUC を再現、A100・A130 の NP のタグ

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A143/run_A143.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A143/run_A143.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A143/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys  # noqa: E402
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import pickle  # noqa: E402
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

s39, s6, s13 = a39.s39, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A143')
SPLIT_SEED0 = 20
COLS = a138.cols_without('RISE')


def judged(nm, F, bag, y, sp, PI, out_dir, log):
    """A120 の fold_job(random_state 0)で観測と帰無(A138 の run_one と同じ)"""
    return a138.run_one(nm, F, bag, y, sp, PI, out_dir, log)


def row(ev, cfg, R, P, W, B, extra=None):
    return a138.row(ev, cfg, R, P, W, B, extra)


def evaluate(log, out_dir, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, rs_rows, diff_rows = [], [], []
    feats = [a120.FEATS[j] for j in COLS]
    log(f'  使う列({len(feats)}): {feats}')
    if 'rise' in feats or len(feats) != 10:
        raise SystemExit('列が drop_RISE と違う。止めて報告する')
    s138 = pd.read_csv(os.path.join(AO, 'A138', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    s130 = pd.read_csv(os.path.join(AO, 'A130', 'summary.csv'), encoding='utf-8-sig').set_index('config')

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (ii) 120件・多収61: True')
    Fd = F[:, COLS]
    y = meta.y.values.astype(int)
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    a130.leak_check(sp, meta.muniCd.values, log, '主 分割 20〜39')

    # (a) 乱数(分割 0〜19、観測)
    t0 = time.time()
    ref138 = float(s138.loc['drop_RISE', 'auc'])
    for rs in range(20):
        rs_rows.append({'set': '主 120件・分割 0〜19', 'random_state': rs, 'auc': a130.obs_auc_rs(Fd, bag, y, sp0, rs)})
    rsd = pd.DataFrame(rs_rows)
    ok_i = abs(rsd.auc.iloc[0] - ref138) < 1e-9
    log(f'  確認 (i) 分割 0〜19・rs 0 の観測 {rsd.auc.iloc[0]:.6f}、A138 の drop_RISE {ref138:.6f}、一致 {ok_i}')
    if not ok_i:
        raise SystemExit('A138 の drop_RISE を再現できない。止めて報告する')
    m09, m1019 = rsd.auc.iloc[:10].mean(), rsd.auc.iloc[10:].mean()
    log(f'  (a) random_state 0〜9 の平均 {m09:.6f}、10〜19 の平均 {m1019:.6f}、差 {m1019 - m09:+.6f}、'
        f'20個の範囲 {rsd.auc.min():.6f}〜{rsd.auc.max():.6f}({time.time() - t0:.0f} 秒)')
    a_rs1 = a130.obs_auc_rs(Fd, bag, y, sp, 1)

    # (b) 主の判定
    g = meta.muniyear.to_numpy(dtype=str)
    PI = a130.perm_matrix(g, 120, P, 165, log, '主')
    R = judged('drop_RISE_sp20', Fd, bag, y, sp, PI, out_dir, log)
    log(f'  (a) 分割 20〜39 の rs 1 の観測 {a_rs1:.6f}(rs 0 との差 {a_rs1 - R["auc"]:+.6f})')
    rs_rows.append({'set': '主 120件・分割 20〜39', 'random_state': 1, 'auc': a_rs1})
    rs_rows.append({'set': '主 120件・分割 20〜39', 'random_state': 0, 'auc': R['auc']})

    # (c) 比べる相手(保存値)
    saved = pickle.load(open(os.path.join(AO, 'A100', 'partial_NP_sp20.pkl'), 'rb'))
    ok_v = saved['tag'] == {'seeds': list(range(10)), 'P': 0, 'n': 120}
    rn = saved['out']
    a_np = float(np.mean([x['all_auc'] for x in rn['seed']]))
    ref_np = float(pd.read_csv(os.path.join(AO, 'A100', 'summary.csv'), encoding='utf-8-sig').set_index('config').loc['NP', 'auc'])
    S_gc = np.load(os.path.join(AO, 'A130', 'scores_MIL_GBC_sp20.npy'))
    a_gc = float(np.nanmean([a39.auc_or_nan(y[te], S_gc[0, r, te]) for r, f, tr, te in sp]))
    ref_gc = float(s130.loc['MIL_GBC_sp20', 'auc'])
    log(f'  確認 (v) A100 の NP: tag {ok_v}、AUC {a_np:.4f}(summary {ref_np:.4f})。'
        f'A130 の MIL_GBC_sp20 の保存スコアから {a_gc:.6f}(summary {ref_gc:.6f})')
    if not ok_v or abs(a_np - ref_np) > 1e-9 or abs(a_gc - ref_gc) > 1e-9:
        raise SystemExit('保存値が合わない。止めて報告する')
    nref = rn['S'].shape[0]
    rep = lambda S: np.repeat(S, nref, axis=0)  # noqa: E731
    res_b = {'drop_RISE': {'S': rep(R['S']), 'seed': [{'all_auc': R['auc']}]},
             'MIL_GBC': {'S': rep(S_gc), 'seed': [{'all_auc': a_gc}]}, 'NP': rn}
    W, B = a130.wb(res_b['drop_RISE']['S'], meta, sp)
    rows.append(row('主 120件', 'drop_RISE_sp20', R, P, W, B))
    for nm, S, a in (('MIL_GBC_sp20(A130)', res_b['MIL_GBC']['S'], a_gc), ('NP_sp20(A100)', rn['S'], a_np)):
        Wx, Bx = a130.wb(S, meta, sp)
        rows.append({'eval': '主 120件', 'config': nm, 'auc': a, 'W_pooled': Wx, 'B_pooled': Bx})
    dd, _ = s39.diffs(res_b, [('drop_RISE', 'MIL_GBC'), ('drop_RISE', 'NP')], meta, sp, n_boot, '主 120件(分割 20〜39)')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    if len(y2) != 225 or int(y2.sum()) != 114:
        raise SystemExit('拡張の件数・クラスの数が想定と違う。止めて報告する')
    log('  確認 (ii) 225件・多収114: True')
    F11d = F11[:, COLS]
    sp2_0 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    ref138x = float(s138.loc['drop_RISE_x', 'auc'])
    a2_0 = a130.obs_auc_rs(F11d, bag2, y2, sp2_0, 0)
    ok_i2 = abs(a2_0 - ref138x) < 1e-9
    log(f'  確認 (i) 225件・分割 0〜19・rs 0 の観測 {a2_0:.6f}、A138 の drop_RISE_x {ref138x:.6f}、一致 {ok_i2}')
    if not ok_i2:
        raise SystemExit('A138 の drop_RISE_x を再現できない。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    a130.leak_check(sp2, m.muniCd.values, log, '拡張 分割 20〜39')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = a130.perm_matrix(g2, 225, P, 1165, log, '拡張')
    R2 = judged('drop_RISE_x_sp20', F11d, bag2, y2, sp2, PI2, out_dir, log)
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)

    # 比べる相手(A130 の保存値。読むだけ)
    S_gc2 = np.load(os.path.join(AO, 'A130', 'scores_MIL_GBC_x_sp20.npy'))
    a_gc2 = float(np.nanmean([a39.auc_or_nan(y2[te], S_gc2[0, r, te]) for r, f, tr, te in sp2]))
    ref_gc2 = float(s130.loc['MIL_GBC_x_sp20', 'auc'])
    Snp, np_auc = [], []
    for s in range(10):
        sv = pickle.load(open(os.path.join(AO, 'A130', f'partial_NP_x_sp20_s{s}.pkl'), 'rb'))
        if sv['tag'] != {'seed': s, 'P': 0, 'n': 225, 'name': 'NP_x_sp20'}:
            raise SystemExit(f'A130 の NP_x 乱数{s} のタグが合わない。止めて報告する')
        A_, Bc_, S_ = a113.fold_aucs(sv['res']['dec'], y2[None, :], sp2)
        Snp.append(S_)
        np_auc.append(float(np.nanmean(A_[:, 0])))
    Snp = np.stack(Snp)
    a_npx = float(np.mean(np_auc))
    ref_npx = float(s130.loc['NP_x_sp20', 'auc'])
    log(f'  確認 (v) A130 の MIL_GBC_x_sp20 {a_gc2:.6f}(summary {ref_gc2:.6f})、NP_x_sp20 {a_npx:.6f}(summary {ref_npx:.6f})')
    if abs(a_gc2 - ref_gc2) > 1e-9 or abs(a_npx - ref_npx) > 1e-9:
        raise SystemExit('A130 の保存値が合わない。止めて報告する')
    rep2 = lambda S: np.repeat(S, 10, axis=0)  # noqa: E731
    res2 = {'drop_RISE': {'S': rep2(R2['S']), 'seed': [{'all_auc': R2['auc']}]},
            'MIL_GBC': {'S': rep2(S_gc2), 'seed': [{'all_auc': a_gc2}]},
            'NP': {'S': Snp, 'seed': [{'all_auc': a} for a in np_auc]}}
    W2, B2 = a130.wb(res2['drop_RISE']['S'], m, sp2)
    rows.append(row('拡張 225件', 'drop_RISE_x_sp20', R2, P, W2, B2,
                    {'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']}))
    for nm, S, a in (('MIL_GBC_x_sp20(A130)', res2['MIL_GBC']['S'], a_gc2), ('NP_x_sp20(A130)', Snp, a_npx)):
        Wx, Bx = a130.wb(S, m, sp2)
        sx = a128.sub_aucs(S, y2, m.src.values, sp2)
        rows.append({'eval': '拡張 225件', 'config': nm, 'auc': a, 'W_pooled': Wx, 'B_pooled': Bx,
                     'test_main120_side': sx['main120'], 'test_hold105_side': sx['hold105']})
    dd2, _ = s39.diffs(res2, [('drop_RISE', 'MIL_GBC'), ('drop_RISE', 'NP')], m, sp2, n_boot, '拡張 225件(分割 20〜39)')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(rs_rows).to_csv(os.path.join(out_dir, 'random_state.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 判定(事前に決めた読み方、Q-165)
    r = dd[dd.comparison == 'drop_RISE − MIL_GBC'].iloc[0]
    d_rs = abs(m1019 - m09)
    if R['p'] >= 0.05:
        msg = '読み方3: 主 p ≥ 0.05 → 確かめ直しでは偶然以上も残らない'
    elif r.boot_q025 > 0:
        msg = '読み方1: 主 p < 0.05 かつ drop_RISE − MIL_GBC の下端 > 0 → 両方残る'
    else:
        msg = '読み方2: 主 p < 0.05、drop_RISE − MIL_GBC の区間は0を含む → MIL_GBC より上とは言えない'
    if d_rs >= 0.01:
        msg += '(ただし乱数の差 ≥ 0.01 で「参考」にとどめる)'
    log(f'\n[判定] {msg}(drop − MIL_GBC {r.point_pooled_pairs:+.4f} [{r.boot_q025:+.4f}, {r.boot_q975:+.4f}]、乱数の差 {d_rs:.6f})')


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
    log(f'A143({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-165')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
