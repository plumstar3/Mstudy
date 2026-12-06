"""
A054(AEXP-054): NP の振幅を系列ごとにそろえる(Q-074、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)から、ラベルを使わずに系列ごとに作る。
  NP_rms    x_i / sqrt(mean_t x_i(t)^2)(主)
  NP_riseF  x_i / (圃場 i の RISE の 0 でない日の平均)(参考)
評価は段階39 と同じ MiniRocket(乱数0〜9)→ StandardScaler(with_mean=False) → RidgeClassifierCV(GCV)。
Ridge は A053 の核の形で観測と置換(default_rng([0, i]) 1000回)をまとめて解く(sklearn と一致を確認)。
差は段階39 の保存済みの NP との市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A054/run_A054.py --part trial   (乱数0〜1・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A054/run_A054.py --part main    (乱数0〜9・置換1000・ブートストラップ2000、記述は乱数10〜19)
出力: rocket/auto/outputs/A054/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A053'))
import run_A053 as a53  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a53.s39, a53.s38, a53.s6, a53.s13, a53.s27
D39 = a53.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A054')
BASE_ALPHAS = a53.BASE_ALPHAS


def make_inputs(X, R, log):
    x = X[:, 0, :]
    rms = np.sqrt((x ** 2).mean(1))
    z_rms = rms == 0
    Xr = x / np.where(z_rms, 1.0, rms)[:, None]
    r = R[:, 0, :]
    nz = (r > 0).sum(1)
    rmean = np.where(nz > 0, np.where(r > 0, r, 0).sum(1) / np.maximum(nz, 1), 0.0)
    z_rise = rmean <= 0
    Xf = x / np.where(z_rise, 1.0, rmean)[:, None]
    log(f'  NP_rms: 全日0で割らなかった系列 {int(z_rms.sum())} 件、RMS の範囲 {rms[~z_rms].min():.5f}〜{rms.max():.5f}(中央値 {np.median(rms):.5f})')
    log(f'  NP_riseF: 雨の日が無く割らなかった系列 {int(z_rise.sum())} 件、上昇量の平均の範囲 {rmean[~z_rise].min():.5f}〜{rmean.max():.5f}')
    npm = x.mean(1)
    log(f'  記述: NP の圃場平均と RMS の Pearson {np.corrcoef(npm, rms)[0, 1]:+.3f}、上昇量の平均との Pearson {np.corrcoef(npm, rmean)[0, 1]:+.3f}、'
        f'RMS と上昇量の平均 {np.corrcoef(rms, rmean)[0, 1]:+.3f}')
    return {'NP_rms': Xr[:, None, :], 'NP_riseF': Xf[:, None, :]}, pd.DataFrame({'rms': rms, 'rise_mean': rmean, 'np_mean': npm})


def eval_input(nm, X, seeds, sp, Yall, out_dir, log):
    sub = os.path.join(out_dir, nm)
    os.makedirs(sub, exist_ok=True)
    decs, rows = [], []
    for si, seed in enumerate(seeds):
        dec_all, amax = a53.run_seed(seed, X, sp, Yall, 3 if si == 0 else 1, sub, log)
        A, B = a53.fold_aucs(dec_all, sp, Yall)
        aa, bb = np.nanmean(A, 0), np.nanmean(B, 0)
        rows.append({'config': nm, 'seed': seed, 'all_auc': aa[0], 'all_bacc': bb[0], 'alpha_at_max': amax[:, 0].mean(),
                     'alpha_at_max_perm': amax[:, 1:].mean() if Yall.shape[0] > 1 else np.nan})
        decs.append((aa, bb, dec_all[:, 0, :]))
        log(f'    {nm} 乱数{seed}: 全体 AUC {aa[0]:.4f}  alpha 上限 {amax[:, 0].mean():.2f}')
    return decs, pd.DataFrame(rows)


def run(log, out_dir, seeds, P, n_boot, seeds_b):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    R = np.load(os.path.join(D39, 'RISE_X.npy'))
    assert X.shape == (120, 1, 59) and R.shape == X.shape
    inputs, scal = make_inputs(X, R, log)
    scal.insert(0, 'field_id', meta.field_id.values)
    scal.to_csv(os.path.join(out_dir, 'scalars.csv'), index=False, encoding='utf-8-sig')

    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    Ym = s13.perm_sets('median', meta, P)[0]
    ok_perm = np.array_equal(y[PI], Ym)
    log(f'  確認1 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm
    Yall = np.vstack([y, y[PI]]).astype(float)

    # 確認2: NP そのもの(乱数0、観測だけ)が段階39 の保存値と一致すること
    refs = a53.load_ref(seeds)
    chk = os.path.join(out_dir, '_check_NP')
    os.makedirs(chk, exist_ok=True)
    dec0, _ = a53.run_seed(seeds[0], X, sp, Yall[:1], 3, chk, log)
    a0 = np.nanmean(a53.fold_aucs(dec0, sp, Yall[:1])[0])
    ok = np.isclose(a0, refs['seed'][0]['all_auc'], rtol=0, atol=1e-9) and np.allclose(dec0[:, 0, :], refs['S'][0], rtol=1e-6, atol=1e-9)
    log(f'  確認2 NP 乱数{seeds[0]} の全体 AUC {a0:.6f}(段階39 の保存値 {refs["seed"][0]["all_auc"]:.6f})、OOF スコアも一致: {ok}')
    if not ok:
        raise SystemExit('段階39 の保存値と一致しない。止めて報告する')

    rows, res, per_seed = [], {'NP': refs}, []
    for nm, role in (('NP_rms', '主'), ('NP_riseF', '参考')):
        t0 = time.time()
        log(f'\n[{nm}({role})、乱数 {seeds[0]}〜{seeds[-1]}、観測 + 置換 {P} 回]')
        decs, ps = eval_input(nm, inputs[nm], seeds, sp, Yall, out_dir, log)
        per_seed.append(ps)
        aa = np.mean([d[0] for d in decs], 0)
        bb = np.mean([d[1] for d in decs], 0)
        a, null = aa[0], aa[1:]
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        pb = (int(np.sum(bb[1:] >= bb[0])) + 1) / (P + 1)
        lo, hi = a53.wilson(p, P)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), np.c_[bb[1:], null])
        rows.append({'role': role, 'config': nm, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'auc_seed_min': ps.all_auc.min(), 'auc_seed_max': ps.all_auc.max(), 'bacc': bb[0], 'p_bacc': pb,
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'null_sd': np.nanstd(null),
                     'p': p, 'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': ps.alpha_at_max.mean(), 'alpha_at_max_perm': ps.alpha_at_max_perm.mean()})
        log(f'  {nm}({role}): AUC {a:.4f}(乱数 {ps.all_auc.min():.4f}〜{ps.all_auc.max():.4f})、帰無の平均 {np.nanmean(null):.4f}・'
            f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、bacc {bb[0]:.4f}(p {pb:.4f})  [{time.time() - t0:.0f}s]')
        res[nm] = {'S': np.stack([d[2] for d in decs]), 'seed': [{'seed': s, 'all_auc': v} for s, v in zip(seeds, ps.all_auc)]}
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(per_seed).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    pairs = [('NP_rms', 'NP'), ('NP_riseF', 'NP'), ('NP_rms', 'NP_riseF')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, N0 = {}, None
    for nm in ['NP_rms', 'NP_riseF', 'NP']:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    dW = bootW['NP_rms'] - bootW['NP']
    dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': 'NP_rms − NP',
                                       'point_pooled_pairs': pooledW['NP_rms'] - pooledW['NP'], 'boot_q025': dW.quantile(.025),
                                       'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(), 'n_boot': n_boot}])],
                   ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))

    # 記述: OOF スコアの相関(乱数ごと・分割ごとの平均)
    for nm in ['NP_rms', 'NP_riseF']:
        c = [np.corrcoef(res[nm]['S'][si, r], refs['S'][si][r])[0, 1] for si in range(len(seeds)) for r in range(s6.N_REPEATS)]
        log(f'  {nm} と NP の OOF スコアの Pearson 相関(記述): 平均 {np.mean(c):.3f}')

    if seeds_b:
        log(f'\n[NP_rms 乱数 {seeds_b[0]}〜{seeds_b[-1]}、観測だけ(記述)]')
        _, pb_ = eval_input('NP_rms_b', inputs['NP_rms'], seeds_b, sp, Yall[:1], out_dir, log)
        pb_.to_csv(os.path.join(out_dir, 'per_seed_b.csv'), index=False, encoding='utf-8-sig')
        log(f'  NP_rms 乱数{seeds_b[0]}〜{seeds_b[-1]} の AUC の平均 {pb_.all_auc.mean():.4f}(乱数 {pb_.all_auc.min():.4f}〜{pb_.all_auc.max():.4f})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A054({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-074')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20, 100, [10])
    else:
        run(log, out_dir, list(range(10)), 1000, 2000, list(range(10, 20)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
