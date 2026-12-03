"""
A018(AEXP-018): SortR の LOYO 2016年テストの逆向きの理由(Q-031、記述・置換なし)。

(a) LOYO で学習した SortR(NP_sort 59個 → StandardScaler(with_mean=False) → RidgeNTrain)の
    テスト側の多収 − 低収のスコアの平均の差を、順位の位置 k ごとの寄与 c_k = β_k Δ_k / σ_k に厳密に分ける。
    かたまり(1〜8・9〜16・17〜24・25〜59位)ごとの和と、テスト側を市町村単位で2000回ブートストラップした95%区間。
    学習側・テスト側の Δ_k の符号の一致と形の相関。
(b) NP_sort を MiniRocket(カーネルの乱数0〜9)に入れた LOYO の AUC(置換なし)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A018/run_A018.py
出力: rocket/auto/outputs/A018/
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A010'))
import run_A009 as a9  # noqa: E402
import run_A010 as a10  # noqa: E402

s6, s13 = a9.s6, a9.s13
s20 = a10.s20
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A018')
A017_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A017')
TEST_YEARS = [2016, 2017]
BLOCKS = [('1-8', 0, 8), ('9-16', 8, 16), ('17-24', 16, 24), ('25-59', 24, 59)]
N_BOOT = 2000
SEEDS = list(range(10))


def decompose(F, y, tr, te, mcd):
    sc = StandardScaler(with_mean=False).fit(F[tr])
    mdl = s6.RidgeNTrain().fit(sc.transform(F[tr]), y[tr])
    beta = mdl.clf_.coef_.ravel()
    sig = sc.scale_
    dec = mdl.decision_function(sc.transform(F[te]))

    def contrib(idx):
        yt, Xt = y[idx], F[idx]
        d = Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0)
        return beta * d / sig, d

    c, d_te = contrib(te)
    ok = np.isclose(c.sum(), dec[y[te] == 1].mean() - dec[y[te] == 0].mean(), rtol=0, atol=1e-10)
    if not ok:
        raise SystemExit('寄与の和がスコアの平均の差と一致しない。止めて記録する')
    d_tr = F[tr][y[tr] == 1].mean(0) - F[tr][y[tr] == 0].mean(0)
    # テスト側の市町村単位のブートストラップ(モデルは固定)
    rng = np.random.default_rng(18)
    mu = mcd[te]
    um = np.unique(mu)
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(um, len(um), replace=True)
        idx = np.concatenate([te[mu == m] for m in pick])
        if y[idx].min() == y[idx].max():
            continue
        cb, _ = contrib(idx)
        bs.append([cb[a:b].sum() for _, a, b in BLOCKS] + [cb.sum()])
    bs = np.array(bs)
    return dict(beta=beta, sig=sig, c=c, d_te=d_te, d_tr=d_tr, auc=roc_auc_score(y[te], dec),
                alpha_over_n=mdl.alpha_ / len(tr), bs=bs)


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    meta, _ = a9.load_data(log)
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて記録する')
    y = meta.y.values.astype(int)
    yr = meta.year.values
    mcd = meta.muniCd.to_numpy(dtype=str)
    X3 = np.load(os.path.join(ROCKET_DIR, 'auto', 'data', 'A014', 'NP_sort_X.npy'))
    F = X3.reshape(len(X3), -1)
    NP = np.load(os.path.join(a9.D39, 'NP_X.npy'))[:, 0, :]
    assert np.array_equal(np.sort(NP, axis=1), F), 'NP_sort が段階39 の NP を並べたものと一致しない'
    nnz = (F < 0).sum(1)
    log(f'  NP_sort: 形 {F.shape}、0でない日の数 {nnz.min()}〜{nnz.max()}(中央値 {np.median(nnz):.0f})')

    rows_pos, rows_blk = [], []
    for Y in TEST_YEARS:
        te = np.flatnonzero(yr == Y)
        tr = np.flatnonzero(yr != Y)
        r = decompose(F, y, tr, te, mcd)
        log(f'\n[(a) SortR LOYO テスト{Y}] 学習 {len(tr)} 件・テスト {len(te)} 件、AUC {r["auc"]:.4f}、alpha/n {r["alpha_over_n"]:.3g}、'
            f'スコアの差 {r["c"].sum():+.4f}(ブートストラップ {len(r["bs"])} 回)')
        same = np.sign(r['d_tr']) == np.sign(r['d_te'])
        valid = (r['d_tr'] != 0) & (r['d_te'] != 0)
        corr = np.corrcoef(r['d_tr'][valid], r['d_te'][valid])[0, 1]
        log(f'  Δ_k の符号が学習側とテスト側で一致する位置: {int((same & valid).sum())} / {int(valid.sum())}、形の相関 {corr:+.3f}')
        for k in range(59):
            rows_pos.append({'test_year': Y, 'pos': k + 1, 'beta': r['beta'][k], 'sigma': r['sig'][k],
                             'delta_train': r['d_tr'][k], 'delta_test': r['d_te'][k], 'contrib_test': r['c'][k],
                             'mean_test_hi': F[te][y[te] == 1, k].mean(), 'mean_test_lo': F[te][y[te] == 0, k].mean(),
                             'nz_frac_test': (F[te][:, k] < 0).mean(), 'nz_frac_train': (F[tr][:, k] < 0).mean()})
        tot = r['c'].sum()
        for j, (nm, a, b) in enumerate(BLOCKS):
            cb = r['c'][a:b].sum()
            lo, hi = np.quantile(r['bs'][:, j], [.025, .975])
            dtr_sum = (r['beta'][a:b] * r['d_tr'][a:b] / r['sig'][a:b]).sum()
            rows_blk.append({'test_year': Y, 'block': nm, 'contrib_test': cb, 'ci_lo': lo, 'ci_hi': hi,
                             'share_of_neg': cb / r['c'][r['c'] < 0].sum() if cb < 0 else np.nan,
                             'contrib_train': dtr_sum,
                             'sign_agree': int((same & valid)[a:b].sum()), 'n_valid': int(valid[a:b].sum())})
            log(f'  かたまり {nm:5s}: テスト側の寄与 {cb:+.4f} [{lo:+.4f}, {hi:+.4f}]、学習側の寄与 {dtr_sum:+.4f}、'
                f'符号の一致 {int((same & valid)[a:b].sum())}/{int(valid[a:b].sum())}')
        lo, hi = np.quantile(r['bs'][:, -1], [.025, .975])
        log(f'  合計 {tot:+.4f} [{lo:+.4f}, {hi:+.4f}]')
        rows_blk.append({'test_year': Y, 'block': 'total', 'contrib_test': tot, 'ci_lo': lo, 'ci_hi': hi,
                         'contrib_train': (r['beta'] * r['d_tr'] / r['sig']).sum()})
        rows_blk.append({'test_year': Y, 'block': 'corr_delta', 'contrib_test': corr})
    pd.DataFrame(rows_pos).to_csv(os.path.join(OUT, 'positions.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(rows_blk).to_csv(os.path.join(OUT, 'blocks.csv'), index=False, encoding='utf-8-sig')

    # 0でない日の数(n_nz)の多収・低収の差(記述)
    for Y, sel in [('2016', yr == 2016), ('2017+2018', yr != 2016), ('2017', yr == 2017)]:
        log(f'  n_nz {Y}: 多収 {nnz[sel & (y == 1)].mean():.2f} / 低収 {nnz[sel & (y == 0)].mean():.2f}')

    # (b) NP_sort の MiniRocket LOYO(置換なし)
    log('\n[(b) NP_sort の MiniRocket LOYO(置換なし、カーネルの乱数0〜9)]')
    folds = [(Y, np.flatnonzero(yr != Y), np.flatnonzero(yr == Y)) for Y in TEST_YEARS]
    jobs = [(s, k) for s in SEEDS for k in range(len(folds))]
    out = Parallel(n_jobs=s13.N_JOBS)(delayed(s20._fold_m)(s, X3, folds[k][1], folds[k][2], y[folds[k][1]][None])
                                      for s, k in jobs)
    assert all(o[2] for o in out)
    rows_b = []
    for (s, k), (alpha, dec, ok, nr) in zip(jobs, out):
        Y, tr, te = folds[k]
        pa = a10.pair_auc(dec, y[te][None], a10.pair_masks(meta, te))
        rows_b.append({'seed': s, 'test_year': Y, 'auc': pa['ALL'][0][0], 'W': pa['W'][0][0], 'B': pa['B'][0][0],
                       'alpha_top': float(np.isclose(alpha / len(tr), 1000))})
    rb = pd.DataFrame(rows_b)
    rb.to_csv(os.path.join(OUT, 'minirocket_loyo_per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = rb.groupby('test_year').agg(auc=('auc', 'mean'), auc_min=('auc', 'min'), auc_max=('auc', 'max'),
                                     W=('W', 'mean'), B=('B', 'mean'), alpha_top=('alpha_top', 'mean')).reset_index()
    for Y in TEST_YEARS:
        nl = np.load(os.path.join(A017_OUT, f'null_loyo{Y}_SortR_ALL.npy'))
        q05, q95 = np.nanquantile(nl, [.05, .95])
        sm.loc[sm.test_year == Y, 'sortr_null_q05'] = q05
        sm.loc[sm.test_year == Y, 'sortr_null_q95'] = q95
    sm.to_csv(os.path.join(OUT, 'minirocket_loyo_summary.csv'), index=False, encoding='utf-8-sig')
    log(sm.round(4).to_string(index=False))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
