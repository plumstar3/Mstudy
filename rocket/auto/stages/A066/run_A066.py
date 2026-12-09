"""
A066(AEXP-066): NP_L と NP_S の組み合わせ(Q-084、事後の起票、計算の前に plan_queue.md に記入)。

  LS2    (主)各 fold で NP_L・NP_S にそれぞれ MiniRocket(同じカーネルの乱数)を学習データで fit し、
         特徴量を横に並べて1つの Ridge に入れる(A033 の NPD と同じ作り方)
  LSsum  (参考)NP_L・NP_S の単独モデルの決定関数を fold のテストの件の中で z 化して足す(置換ごとにも同じ)
  NP_L・NP_S の単独は A063 の再計算(観測の AUC の一致の確認だけ。p は出さない)
分割は make_splits(y, muniCd, 5, 20, 0)、カーネルの乱数0〜9、置換 default_rng([84, i]) 1000回。
差は市町村単位のクラスターブートストラップ2000回(NP は段階39 の保存スコア)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A066/run_A066.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A066/run_A066.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A066/(試運転は trial/)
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

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
O63 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A066')
MODELS = ['NP_L', 'NP_S', 'LS2']


def zrows(d):
    sd = d.std(1, keepdims=True)
    return (d - d.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def run_seed(seed, XL, XS, y, sp, PI, n_check):
    """1つのカーネルの乱数で、fold ごとに NP_L・NP_S・LS2 の決定関数(観測 + 置換)を返す。"""
    fa = s6.fold_features('minirocket', seed, XL, sp)
    fb = s6.fold_features('minirocket', seed, XS, sp)
    out = {}
    for nm in MODELS:
        if nm == 'LS2':
            feats = [(np.hstack([a[0], b[0]]), np.hstack([a[1], b[1]])) for a, b in zip(fa, fb)]
        else:
            feats = fa if nm == 'NP_L' else fb
        out[nm] = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, np.ones(len(y)), PI, n_check)
                                              for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        out[nm + '_nfeat'] = feats[0][0].shape[1]
    return out


def evaluate(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    XL = np.load(os.path.join(D63, 'NP_L_X.npy'))
    XS = np.load(os.path.join(D63, 'NP_S_X.npy'))
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    s38.check_splits(meta, sp, log, '主 120件(分割の乱数0〜19)')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([84, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]])
    names = MODELS + ['LSsum']
    S = {nm: np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan) for nm in names}
    nulls = {nm: [] for nm in names}
    seed_rows = []
    for si, seed in enumerate(seeds):
        part = os.path.join(out_dir, f'partial_seed{seed}.pkl')
        tag = {'seed': seed, 'P': P}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            saved = pickle.load(open(part, 'rb'))
            log(f'  乱数{seed}: 途中結果を読み込んだ')
        else:
            t0 = time.time()
            o = run_seed(seed, XL, XS, y, sp, PI, 3 if si == 0 else 1)
            saved = {'tag': tag, 'S': {}, 'null': {}, 'rows': []}
            for nm in names:
                A = np.full((len(sp), P + 1), np.nan)
                Bc = np.full((len(sp), P + 1), np.nan)
                Sx = np.full((s6.N_REPEATS, len(y)), np.nan)
                for k, (r, f, tr, te) in enumerate(sp):
                    if nm == 'LSsum':
                        dec = zrows(o['NP_L'][k][0]) + zrows(o['NP_S'][k][0])
                    else:
                        dec = o[nm][k][0]
                    Sx[r, te] = dec[0]
                    Yte = Yall[:, te]
                    A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
                    Bc[k] = a39.bacc_rows(dec, Yte)
                row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0])}
                if nm != 'LSsum':
                    res = o[nm]
                    max_dev = max(x[2] for x in res)
                    al_ok = all(x[3] for x in res)
                    if max_dev > 1e-6 or not al_ok:
                        raise SystemExit(f'{nm} 乱数{seed}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
                    row.update({'n_feat': o[nm + '_nfeat'],
                                'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res]),
                                'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res]),
                                'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in res)})
                saved['S'][nm] = Sx
                saved['null'][nm] = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]
                saved['rows'].append(row)
            pickle.dump(saved, open(part, 'wb'))
            log(f'  乱数{seed}: ' + '  '.join(f'{r_["config"]} {r_["all_auc"]:.4f}' for r_ in saved['rows'])
                + f'  [{time.time() - t0:.0f}s]')
        for nm in names:
            S[nm][si] = saved['S'][nm]
            nulls[nm].append(saved['null'][nm])
        seed_rows += saved['rows']
    per = pd.DataFrame(seed_rows)
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')

    # 確認: NP_L・NP_S の観測が A063 と一致(同じ分割・同じ乱数なので一致するはず)
    a63 = pd.read_csv(os.path.join(O63, 'per_seed.csv'), encoding='utf-8-sig')
    for nm in ('NP_L', 'NP_S'):
        mine = per[per.config == nm].set_index('seed').all_auc
        ref = a63[a63.config == nm].set_index('seed').all_auc.reindex(mine.index)
        ok = np.allclose(mine.values, ref.values, atol=1e-10)
        log(f'  確認 {nm} の乱数ごとの観測 AUC が A063 と一致: {ok}(最大の差 {np.abs(mine.values - ref.values).max():.2e})')
        if not ok:
            raise SystemExit('A063 の保存値と一致しない。止めて報告する')

    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in names:
        pp = per[per.config == nm]
        a = pp.all_auc.mean()
        null = np.mean(np.stack(nulls[nm]), 0)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
        C, Nn = s27.pair_sums(S[nm], meta, sp)
        r = {'config': nm, 'role': {'LS2': '主', 'LSsum': '参考'}.get(nm, '確認(A063 の再計算、p は出さない)'),
             'auc': a, 'seed_min': pp.all_auc.min(), 'seed_max': pp.all_auc.max(), 'bacc': pp.all_bacc.mean(),
             'alpha_at_max': pp.alpha_at_max.mean() if 'alpha_at_max' in pp else np.nan,
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm in ('LS2', 'LSsum'):
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
        rows.append(r)
        log(f'  {nm}: AUC {a:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})'
            + (f'、帰無の平均 {r["null_mean"]:.4f}・95%点 {r["auc_null_q95"]:.4f}、p {r["p"]:.4f} '
               f'[Wilson {r["wilson_lo"]:.4f}, {r["wilson_hi"]:.4f}]' if 'p' in r else '')
            + f'、bacc {r["bacc"]:.4f}、alpha 上限 {r["alpha_at_max"]:.2f}、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')

    ref = a39.load_ref(seeds)
    res = {nm: {'S': S[nm], 'seed': per[per.config == nm].to_dict('records')} for nm in names}
    res['NP'] = ref
    a_np = np.mean([x['all_auc'] for x in ref['seed']])
    C, Nn = s27.pair_sums(ref['S'], meta, sp)
    log(f'  NP(段階39 の保存値): AUC {a_np:.4f}、W {(C * same).sum() / (Nn * same).sum():.4f}・'
        f'B {(C * between).sum() / (Nn * between).sum():.4f}')
    pairs = [('LS2', 'NP'), ('LSsum', 'NP'), ('LS2', 'NP_S'), ('LS2', 'NP_L'), ('LSsum', 'LS2')]
    dd, _ = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    Sm = {k: res[k]['S'].mean(axis=(0, 1)) for k in ['NP', 'NP_L', 'NP_S', 'LS2', 'LSsum']}
    cr = pd.DataFrame(Sm).corr()
    cr.to_csv(os.path.join(out_dir, 'score_corr.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log('\n[OOF スコア(乱数・繰り返しの平均)の相関(記述)]\n' + cr.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A066({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-084')
    if args.part == 'trial':
        evaluate(log, out_dir, [0], 20, 100)
    else:
        evaluate(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
