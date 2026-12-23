"""
A130(AEXP-130): MIL_GBC(A120 の設定のまま固定)を promote の基準で確かめる(Q-153、事前に決定。
計算の前に plan_queue.md と leaderboard.md に記入。レビュー 2026-12-23 §7-1)。

  (a) 乱数     分割 0〜19 で HistGradientBoosting の random_state 0〜19 の観測(置換なし)。0〜9 と 10〜19 の平均を並べる
               分割 20〜39 の主でも random_state 1 を1回
  (b) 主       120件、make_splits(y, muniCd, 5, 20, 20)、置換1000回は default_rng([153, i])(市町村×年の中)
      拡張     225件(A128 の build)、make_splits(y225, muniCd225, 5, 20, 20)、置換1000回は default_rng([1153, i])
  (c) 差       主は A100 の NP(分割 20〜39、乱数0〜9、保存値)、拡張は NP_x を同じ分割で観測だけ計算(乱数0〜9)
               市町村単位のクラスターブートストラップ(段階39 の diffs、ペア合算)
  確認         (i) 分割 0〜19・rs 0 で A120 の 0.6535 と一致 (ii) 225件・分割 0〜19 で A128 の MIL_GBC_x と一致
               (iii) 学習とテストの市町村の重なり0 (iv) 置換は市町村×年の中だけ (v) A100 の NP のタグ

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A130/run_A130.py --part trial   (置換20・ブートストラップ100・NP_x は乱数0)
  venv_rocket/Scripts/python auto/stages/A130/run_A130.py --part main    (置換1000・ブートストラップ2000・NP_x は乱数0〜9)
出力: rocket/auto/outputs/A130/(試運転は trial/)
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
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120', 'A128'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A120 as a120  # noqa: E402
import run_A128 as a128  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A130')
SPLIT_SEED0 = 20
A100_NP = os.path.join(AO, 'A100', 'partial_NP_sp20.pkl')
A100_SUM = os.path.join(AO, 'A100', 'summary.csv')
BASE = {'NP_full(段階39)': 0.652, 'D_full(段階41・42)': 0.590, 'D_A_W3(段階41・42)': 0.614}


def make_gb_rs(rs):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                          l2_regularization=0.0, early_stopping=False, random_state=rs)


def fold_job_rs(F, bag, tr, te, y, rs):
    """A120 の fold_job と同じ手順で random_state だけを変えた観測(置換なし)"""
    warnings.filterwarnings('ignore')
    trm = np.isin(bag, tr)
    tem = np.isin(bag, te)
    btr, bte = bag[trm], bag[tem]
    cnt = np.bincount(btr, minlength=bag.max() + 1)
    w = 1.0 / cnt[btr]
    pos = {b: k for k, b in enumerate(te)}
    idx = np.array([pos[b] for b in bte], dtype=int)
    ncnt = np.bincount(idx, minlength=len(te))
    s = make_gb_rs(rs).fit(F[trm], y[btr], sample_weight=w).decision_function(F[tem])
    tot = np.bincount(idx, weights=s, minlength=len(te))
    return np.where(ncnt > 0, tot / np.maximum(ncnt, 1), 0.0)


def obs_auc_rs(F, bag, y, sp, rs):
    from joblib import Parallel, delayed
    decs = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job_rs)(F, bag, tr, te, y, rs) for r, f, tr, te in sp)
    return float(np.nanmean([a39.auc_or_nan(y[te], d) for (r, f, tr, te), d in zip(sp, decs)]))


def perm_matrix(g, n, P, key, log, tag):
    PI = np.array([permute_within(np.arange(n), g, np.random.default_rng([key, i])) for i in range(P)]).reshape(P, n)
    ok = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    nmov = int((PI != np.arange(n)).any(axis=0).sum()) if P else 0
    log(f'  確認 (iv) [{tag}] 置換は市町村×年の中だけ(全 {P} 回): {ok}。一度でも動く件 {nmov} / {n}')
    if not ok:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')
    return PI


def leak_check(sp, mu, log, tag):
    leak = sum(len(set(mu[tr]) & set(mu[te])) for r, f, tr, te in sp)
    log(f'  確認 (iii) [{tag}] 学習とテストで重なる市町村: {leak}')
    if leak:
        raise SystemExit('学習とテストに同じ市町村がある。止めて報告する')


def judged(nm, F, bag, y, sp, PI, out_dir, log):
    """A120 の fold_job(random_state 0)で観測と帰無"""
    P = len(PI)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    res = a113.run_simple(a120.fold_job, lambda tr, te: (F, bag, tr, te, Yall), sp,
                          {'P': P, 'n': len(y), 'feats': a120.FEATS, 'n_inst': len(bag), 'name': nm}, out_dir, nm, log)
    A, Bc, S = a113.fold_aucs(res, Yall, sp)
    auc = float(np.nanmean(A[:, 0]))
    null = np.nanmean(A[:, 1:], axis=0)
    p = (int(np.sum(null >= auc)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    log(f'  [{nm}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
    log(f'  [{nm}] 帰無: 平均 {np.nanmean(null):.4f}、95%点 {np.nanquantile(null, .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
    np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S[None])
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    return {'S': S[None], 'auc': auc, 'bacc': float(np.nanmean(Bc[:, 0])), 'null': null, 'p': p, 'lo': lo, 'hi': hi}


def wb(S, meta, sp):
    g = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(S, meta, sp)
    return (C * same).sum() / (Nn * same).sum(), (C * between).sum() / (Nn * between).sum()


def evaluate(log, out_dir, P, n_boot, np_seeds):
    s6.N_JOBS = s13.N_JOBS
    rows, rs_rows, diff_rows = [], [], []

    # ---------------- 主 120件 ----------------
    log('\n===== 主の評価(120件) =====')
    F, bag, E, meta = a120.build(log)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values.astype(int)
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    leak_check(sp, meta.muniCd.values, log, '主 分割 20〜39')

    # (a) 乱数(分割 0〜19、観測)
    t0 = time.time()
    a120_auc = float(pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').auc.iloc[0])
    for rs in range(20):
        a = obs_auc_rs(F, bag, y, sp0, rs)
        rs_rows.append({'set': '主 120件・分割 0〜19', 'random_state': rs, 'auc': a})
    rsd = pd.DataFrame(rs_rows)
    ok_i = abs(rsd.auc.iloc[0] - a120_auc) < 1e-9
    log(f'  確認 (i) 分割 0〜19・rs 0 の観測 {rsd.auc.iloc[0]:.6f}、A120 の保存値 {a120_auc:.6f}、一致 {ok_i}')
    if not ok_i:
        raise SystemExit('A120 の MIL_GBC を再現できない。止めて報告する')
    m09, m1019 = rsd.auc.iloc[:10].mean(), rsd.auc.iloc[10:].mean()
    log(f'  (a) random_state 0〜9 の平均 {m09:.6f}、10〜19 の平均 {m1019:.6f}、差 {m1019 - m09:+.6f}、'
        f'20個の範囲 {rsd.auc.min():.6f}〜{rsd.auc.max():.6f}({time.time() - t0:.0f} 秒)')
    a_rs1 = obs_auc_rs(F, bag, y, sp, 1)

    # (b) 主の判定
    g = meta.muniyear.to_numpy(dtype=str)
    PI = perm_matrix(g, 120, P, 153, log, '主')
    R = judged('MIL_GBC_sp20', F, bag, y, sp, PI, out_dir, log)
    log(f'  (a) 分割 20〜39 の rs 1 の観測 {a_rs1:.6f}(rs 0 との差 {a_rs1 - R["auc"]:+.6f})')
    rs_rows.append({'set': '主 120件・分割 20〜39', 'random_state': 1, 'auc': a_rs1})
    rs_rows.append({'set': '主 120件・分割 20〜39', 'random_state': 0, 'auc': R['auc']})

    # (c) NP(A100 の保存値)
    saved = pickle.load(open(A100_NP, 'rb'))
    ok_v = saved['tag'] == {'seeds': list(range(10)), 'P': 0, 'n': 120}
    rn = saved['out']
    a_np = float(np.mean([x['all_auc'] for x in rn['seed']]))
    ref_np = float(pd.read_csv(A100_SUM, encoding='utf-8-sig').set_index('config').loc['NP', 'auc'])
    log(f'  確認 (v) A100 の NP(分割 20〜39): tag {ok_v}、AUC {a_np:.4f}(summary {ref_np:.4f})')
    if not ok_v or abs(a_np - ref_np) > 1e-9:
        raise SystemExit('A100 の NP の保存値が合わない。止めて報告する')
    nref = rn['S'].shape[0]
    res_b = {'MIL_GBC': {'S': np.repeat(R['S'], nref, axis=0), 'seed': [{'all_auc': R['auc']}]}, 'NP': rn}
    W, B = wb(res_b['MIL_GBC']['S'], meta, sp)
    Wn, Bn = wb(rn['S'], meta, sp)
    rows.append({'eval': '主 120件', 'config': 'MIL_GBC_sp20', 'auc': R['auc'], 'bacc': R['bacc'], 'n_perm': P,
                 'null_mean': float(np.nanmean(R['null'])), 'auc_null_q95': float(np.nanquantile(R['null'], .95)),
                 'p': R['p'], 'wilson_lo': R['lo'], 'wilson_hi': R['hi'], 'p_lt_005': R['p'] < 0.05, 'W_pooled': W, 'B_pooled': B})
    rows.append({'eval': '主 120件', 'config': 'NP_sp20(A100)', 'auc': a_np, 'W_pooled': Wn, 'B_pooled': Bn})
    dd, _ = s39.diffs(res_b, [('MIL_GBC', 'NP')], meta, sp, n_boot, '主 120件(分割 20〜39)')
    diff_rows.append(dd)
    log('  差\n' + dd.round(4).to_string(index=False))
    for k, v in BASE.items():
        log(f'  参考 ユーザーの基準 {k} {v:.3f} との点の差 {R["auc"] - v:+.4f}(区間なし、分割が違う)')

    # ---------------- 拡張 225件 ----------------
    log('\n===== 拡張の評価(225件) =====')
    m, X3, F7, F11, bag2, F_tda = a128.build(log)
    y2 = m.y.values.astype(int)
    sp2_0 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a128_auc = float(pd.read_csv(os.path.join(AO, 'A128', 'summary.csv'), encoding='utf-8-sig')
                     .set_index('config').loc['MIL_GBC_x', 'ext_auc'])
    a2_0 = obs_auc_rs(F11, bag2, y2, sp2_0, 0)
    ok_ii = abs(a2_0 - a128_auc) < 1e-9
    log(f'  確認 (ii) 225件・分割 0〜19・rs 0 の観測 {a2_0:.6f}、A128 の保存値 {a128_auc:.6f}、一致 {ok_ii}')
    if not ok_ii:
        raise SystemExit('A128 の MIL_GBC_x を再現できない。止めて報告する')
    sp2 = make_splits(y2, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    leak_check(sp2, m.muniCd.values, log, '拡張 分割 20〜39')
    g2 = m.muniyear.to_numpy(dtype=str)
    PI2 = perm_matrix(g2, 225, P, 1153, log, '拡張')
    R2 = judged('MIL_GBC_x_sp20', F11, bag2, y2, sp2, PI2, out_dir, log)
    sa = a128.sub_aucs(R2['S'], y2, m.src.values, sp2)

    log('  NP_x(分割 20〜39、観測のみ)')
    npd = a113.run_np(X3, y2, sp2, np.zeros((0, 225), dtype=int), np_seeds, out_dir, 'NP_x_sp20', log)
    per = [a113.fold_aucs(npd[s]['dec'], y2[None, :], sp2) for s in np_seeds]
    np_seed_auc = [float(np.nanmean(x[0][:, 0])) for x in per]
    Snp = np.stack([x[2] for x in per])
    a_npx = float(np.mean(np_seed_auc))
    sa_np = a128.sub_aucs(Snp, y2, m.src.values, sp2)
    log(f'  NP_x 全体 AUC {a_npx:.4f}(乱数 {min(np_seed_auc):.4f}〜{max(np_seed_auc):.4f})')
    res2 = {'MIL_GBC': {'S': np.repeat(R2['S'], len(np_seeds), axis=0), 'seed': [{'all_auc': R2['auc']}]},
            'NP': {'S': Snp, 'seed': [{'all_auc': a} for a in np_seed_auc]}}
    W2, B2 = wb(res2['MIL_GBC']['S'], m, sp2)
    Wn2, Bn2 = wb(Snp, m, sp2)
    rows.append({'eval': '拡張 225件', 'config': 'MIL_GBC_x_sp20', 'auc': R2['auc'], 'bacc': R2['bacc'], 'n_perm': P,
                 'null_mean': float(np.nanmean(R2['null'])), 'auc_null_q95': float(np.nanquantile(R2['null'], .95)),
                 'p': R2['p'], 'wilson_lo': R2['lo'], 'wilson_hi': R2['hi'], 'p_lt_005': R2['p'] < 0.05,
                 'W_pooled': W2, 'B_pooled': B2, 'test_main120_side': sa['main120'], 'test_hold105_side': sa['hold105']})
    rows.append({'eval': '拡張 225件', 'config': 'NP_x_sp20', 'auc': a_npx, 'W_pooled': Wn2, 'B_pooled': Bn2,
                 'test_main120_side': sa_np['main120'], 'test_hold105_side': sa_np['hold105']})
    dd2, _ = s39.diffs(res2, [('MIL_GBC', 'NP')], m, sp2, n_boot, '拡張 225件(分割 20〜39)')
    diff_rows.append(dd2)
    log('  差\n' + dd2.round(4).to_string(index=False))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(rs_rows).to_csv(os.path.join(out_dir, 'random_state.csv'), index=False, encoding='utf-8-sig')
    pd.concat(diff_rows).to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 判定(事前に決めた読み方)
    d_rs = abs(m1019 - m09)
    if R['p'] >= 0.05:
        msg = '読み方3: 主が p ≥ 0.05 → promote.md に書かない'
    elif R2['p'] < 0.05:
        msg = '読み方1: 主・拡張とも p < 0.05 → promote の基準を満たす'
    else:
        msg = '読み方2: 主は p < 0.05、拡張は p ≥ 0.05 → promote.md に「参考」'
    if d_rs >= 0.01:
        msg += '(ただし乱数の差 ≥ 0.01 で「参考」にとどめる)'
    log(f'\n[判定] {msg}(乱数の差 {d_rs:.6f})')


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
    log(f'A130({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-153')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100, [0])
    else:
        evaluate(log, out_dir, 1000, 2000, list(range(10)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
