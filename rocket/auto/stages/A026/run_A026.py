"""
A026 / AEXP-026: 2〜3圃場の件を加えたときの低下は alpha の選び方によるか(Q-041、探索(事後)、計算の前に plan_queue.md に記入)。

A025 と同じ学習(120件の学習側 + テスト fold の市町村に入らない min2 の追加の件)・テスト(120件の fold)で、
alpha の選び方だけを A011 の I_auc(候補 logspace(−3, 6, 19) × n_train、学習側の中の GroupKFold(4) の AUC で選ぶ)に変える。
主は NP_aug_I − NP_I(A011 の I_auc の保存済みスコア)の差。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A026/run_A026.py --part trial   (A011 との照合・乱数0・置換20)
  venv_rocket/Scripts/python auto/stages/A026/run_A026.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: auto/outputs/A026/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeClassifier

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
AUTO_ST = os.path.dirname(STAGE_DIR)
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(AUTO_ST, 'A011'))
sys.path.insert(0, os.path.join(AUTO_ST, 'A025'))
import run_A011 as a11  # noqa: E402
import run_A025 as a25  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s6, s13, s27, s38 = a25.s6, a25.s13, a25.s27, a25.s38
WIDE = a11.WIDE
D39 = a25.D39
D40 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage40')
NEW_DATA = a25.NEW_DATA
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A026')
A011_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A011')
A025_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A025')
N_BOOT = 2000


def job(seed, X, tr, te, Yall, groups_tr, my_te):
    Ftr, Fte = a25._fold_aug(seed, X, tr, te)
    Ytr, Yte = Yall[:, tr], Yall[:, te]
    same = my_te[:, None] == my_te[None, :]
    masks = {'ALL': np.ones_like(same), 'W': same, 'B': ~same}
    ia, _ = a11.inner_auc(Ftr, Ytr, groups_tr)
    n_nan = int(np.isnan(ia).sum())
    ia = np.nan_to_num(ia, nan=-np.inf)
    _, _, dec, _ = a11.ridge_path(Ftr, Fte, Ytr, WIDE)
    best = np.argmax(ia, axis=0)
    d = dec[best, np.arange(Ytr.shape[0])]
    ref = RidgeClassifier(alpha=WIDE[best[0]] * len(Ftr)).fit(Ftr, Ytr[0]).decision_function(Fte)
    ok = bool(np.allclose(d[0], ref, rtol=1e-7, atol=1e-10))
    return {'ok': ok, 'n_nan': n_nan, 'best': best, 'pairs': a11.pair_stats(d, Yte, masks), 'dec0': d[0],
            'fixed_auc': a11.auc_rows(dec[:, 0], np.repeat(Yte[:1], len(WIDE), axis=0)), 'inner_auc_obs': ia[:, 0],
            'n_train': len(tr)}


def load_ref_S(path_scores, meta, sp, seeds, config='I_auc'):
    sc = pd.read_csv(path_scores, encoding='utf-8-sig')
    sc = sc[(sc.design == 'main') & (sc.config == config)]
    key = dict(zip(zip(meta.field_id, meta.year), range(len(meta))))
    S = np.full((len(seeds), s6.N_REPEATS, len(meta)), np.nan)
    for si, s in enumerate(seeds):
        g = sc[sc.seed == s]
        for k, (r, f, tr, te) in enumerate(sp):
            gk = g[g.fold == k]
            idx = np.array([key[(a, b)] for a, b in zip(gk.field_id, gk.year)])
            assert np.array_equal(np.sort(idx), np.sort(te))
            S[si, r, idx] = gk.score.values
    return S, sc


def run(log, out_dir, seeds, P, n_boot, trial):
    meta_all = pd.read_csv(os.path.join(NEW_DATA, 'meta_all.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(meta_all.field_id.values[:120], meta.field_id.values) and meta_all.is_main.values[:120].all()
    X = np.load(os.path.join(NEW_DATA, 'NP_all.npy'))
    x40 = np.load(os.path.join(D40, 'NP_full_X.npy'))
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok40 = np.array_equal(m40.field_id.values, meta.field_id.values) and np.allclose(x40, X[:120], rtol=0, atol=1e-12)
    log(f'  確認: 120件の NP が A011 の入力(段階40 NP_full_X)と一致し順も同じ {ok40}')
    assert ok40
    y = meta.y.values.astype(int)
    my = meta.muniyear.to_numpy(dtype=str)
    ex = ~meta_all.is_main.values
    y_all = meta_all.y.values.astype(int)
    Yp_main = np.array([permute_within(y, my, np.random.default_rng([a11.PERM_BASE, i])) for i in range(P)])
    Yp_ex = np.array([permute_within(y_all[ex], meta_all.muniyear.values[ex], np.random.default_rng([25, i])) for i in range(P)])
    Yall = np.vstack([y_all, np.hstack([Yp_main, Yp_ex])]).astype(int) if P else y_all[None]
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    spa = a25.aug_splits(meta_all, sp)
    mc = meta_all.muniCd.to_numpy(dtype=str)
    assert not any(len(set(mc[tr]) & set(mc[te])) for r, f, tr, te in spa)
    n_jobs = s13.N_JOBS

    if trial:
        # A011 との照合: 追加の件を使わない学習で乱数0の I_auc を計算し直す(置換なし)
        t0 = time.time()
        outs = Parallel(n_jobs=n_jobs)(delayed(job)(0, X, tr, te, Yall[:1], mc[tr], my[te]) for r, f, tr, te in sp)
        S0, sc = load_ref_S(os.path.join(A011_OUT, 'scores_main.csv'), meta, sp, [0])
        md, mb = 0.0, True
        for k, (r, f, tr, te) in enumerate(sp):
            md = max(md, np.abs(outs[k]['dec0'] - S0[0, r, te]).max())
            ai = sc[(sc.seed == 0) & (sc.fold == k)].alpha_idx.iloc[0]
            mb &= int(ai) == int(outs[k]['best'][0])
        log(f'  確認: 追加なしの乱数0の I_auc が A011 の scores_main.csv と一致: 決定関数の最大差 {md:.1e}、選ばれた alpha 一致 {mb}'
            f'({time.time() - t0:.0f} 秒)')
        assert md < 1e-8 and mb

    part = os.path.join(out_dir, 'partial_NP_aug_I.pkl')
    tag = {'seeds': seeds, 'P': P}
    if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
        res = pickle.load(open(part, 'rb'))['res']
        log('  途中結果を読み込んだ')
    else:
        res = {}
        t0 = time.time()
        for s in seeds:
            outs = Parallel(n_jobs=n_jobs)(delayed(job)(s, X, tr, te, Yall, mc[tr], my[te]) for r, f, tr, te in spa)
            assert all(o['ok'] for o in outs), '観測ラベルの決定関数が sklearn と一致しない'
            for k, o in enumerate(outs):
                res[(s, k)] = o
            a = np.mean([o['pairs']['ALL'][0][0] / o['pairs']['ALL'][1][0] for o in outs])
            log(f'    乱数{s}: 全体 AUC {a:.3f}、上端の alpha {np.mean([o["best"][0] == len(WIDE) - 1 for o in outs]):.2f}、'
                f'内側の AUC が nan の組 {sum(o["n_nan"] for o in outs)}({time.time() - t0:.0f} 秒)')
        pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

    nf = len(spa)
    rows = []
    per_seed = np.array([np.mean([res[(s, k)]['pairs']['ALL'][0] / res[(s, k)]['pairs']['ALL'][1] for k in range(nf)], axis=0)
                         for s in seeds])
    mets = {'ALL': per_seed}
    for t in ['W', 'B']:
        mets[t] = np.array([sum(res[(s, k)]['pairs'][t][0] for k in range(nf)) / sum(res[(s, k)]['pairs'][t][1] for k in range(nf))
                            for s in seeds])
    best = np.concatenate([[res[(s, k)]['best'][0] for k in range(nf)] for s in seeds])
    best_null = np.concatenate([np.concatenate([res[(s, k)]['best'][1:] for k in range(nf)]) for s in seeds]) if P else best[:0]
    top = len(WIDE) - 1
    for m, v in mets.items():
        obs = v[:, 0]
        nl = np.nanmean(v[:, 1:], axis=0) if P else np.array([np.nan])
        rows.append({'config': 'NP_aug_I', 'metric': m, 'auc': obs.mean(), 'seed_min': obs.min(), 'seed_max': obs.max(),
                     'null_mean': np.nanmean(nl), 'null_q95': np.nanquantile(nl, .95) if P else np.nan,
                     'p': (1 + int(np.sum(nl >= obs.mean()))) / (1 + P), 'p_lower': (1 + int(np.sum(nl <= obs.mean()))) / (1 + P),
                     'n_perm': P, 'alpha_at_top': float(np.mean(best == top)),
                     'alpha_at_top_null': float(np.mean(best_null == top)) if P else np.nan,
                     'alpha_ge_1000': float(np.mean(best >= a11.TOP_OLD))})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[NP_aug_I]\n' + sm.round(4).to_string(index=False))
    log(f'  選ばれた alpha の位置の分布(観測、全 fold・乱数) {np.bincount(best, minlength=top + 1).tolist()}')
    ntr = np.array([res[(seeds[0], k)]['n_train'] for k in range(nf)])
    log(f'  学習件数 {ntr.min()}〜{ntr.max()}(平均 {ntr.mean():.1f})')

    # 固定 alpha の曲線(記述)
    fx = np.array([[res[(s, k)]['fixed_auc'] for k in range(nf)] for s in seeds])
    ia = np.array([[res[(s, k)]['inner_auc_obs'] for k in range(nf)] for s in seeds])
    f11 = pd.read_csv(os.path.join(A011_OUT, 'fixed_alpha_main.csv'), encoding='utf-8-sig')
    f11 = f11[np.isfinite(f11.alpha_over_n)].reset_index(drop=True)
    fdf = pd.DataFrame({'alpha_over_n': WIDE, 'test_auc_aug': fx.mean(axis=(0, 1)), 'inner_auc_aug': ia.mean(axis=(0, 1)),
                        'test_auc_120_A011': f11.test_auc.values, 'inner_auc_120_A011': f11.inner_auc.values})
    fdf['diff_test'] = fdf.test_auc_aug - fdf.test_auc_120_A011
    fdf.to_csv(os.path.join(out_dir, 'fixed_alpha.csv'), index=False, encoding='utf-8-sig')
    log('\n[alpha を固定したときのテスト AUC(観測、乱数平均)。120件は A011(乱数0〜9)]\n' + fdf.round(4).to_string(index=False))

    # スコアの保存
    S = np.full((len(seeds), s6.N_REPEATS, len(meta)), np.nan)
    recs = []
    for si, s in enumerate(seeds):
        for k, (r, f, tr, te) in enumerate(sp):
            S[si, r, te] = res[(s, k)]['dec0']
            recs.append(pd.DataFrame({'seed': s, 'fold': k, 'field_id': meta.field_id.values[te], 'year': meta.year.values[te],
                                      'y': y[te], 'score': res[(s, k)]['dec0'], 'alpha_idx': res[(s, k)]['best'][0]}))
    pd.concat(recs).to_csv(os.path.join(out_dir, 'scores.csv'), index=False, encoding='utf-8-sig')

    # 差(ブートストラップ)
    S_I, sc = load_ref_S(os.path.join(A011_OUT, 'scores_main.csv'), meta, sp, seeds)
    a25p = pickle.load(open(os.path.join(A025_OUT, 'partial_NP_aug.pkl'), 'rb'))
    assert a25p['tag']['seeds'] == list(range(10))
    S_G = a25p['out']['S'][:len(seeds)]
    ref_I = np.mean([np.mean([a11.auc_rows(S_I[si, r, te][None], y[te][None])[0] for r, f, tr, te in sp]) for si in range(len(seeds))])
    ref_G = a25p['out']['per_seed'].all_auc.values[:len(seeds)].mean()
    log(f'\n  参照: NP_I(A011 I_auc、同じ乱数)全体 AUC {ref_I:.4f}、NP_aug(A025 GCV、同じ乱数){ref_G:.4f}')
    Ca, N0 = s27.pair_sums(S, meta, sp)
    CI, N1 = s27.pair_sums(S_I, meta, sp)
    CG, N2 = s27.pair_sums(S_G, meta, sp)
    assert np.array_equal(N0, N1) and np.array_equal(N0, N2)
    boot, pooled = s27.boot_diff({'NP_aug_I': Ca, 'NP_I': CI, 'NP_aug': CG}, N0, meta, n_boot)
    drows = []
    for a, b, pa, pb in [('NP_aug_I', 'NP_I', mets['ALL'][:, 0].mean(), ref_I), ('NP_aug_I', 'NP_aug', mets['ALL'][:, 0].mean(), ref_G)]:
        d = boot[a] - boot[b]
        drows.append({'comparison': f'{a} − {b}', 'point_fold_mean': pa - pb, 'point_pooled_pairs': pooled[a] - pooled[b],
                      'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(), 'n_boot': n_boot})
    dd = pd.DataFrame(drows)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    trial = args.part == 'trial'
    out_dir = os.path.join(OUT_MAIN, 'trial') if trial else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A026({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-041')
    if trial:
        run(log, out_dir, [0], 20, 100, True)
    else:
        run(log, out_dir, list(range(10)), 1000, N_BOOT, False)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
