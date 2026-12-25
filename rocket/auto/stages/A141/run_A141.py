"""
A141(AEXP-141): 拡張の評価で105件側がどの手法でも当たらない理由の記述(Q-163、事前に決定。
レビュー 2026-12-25 §7 の優先度2)。新しい学習・新しい置換はしない(p は0個)。

  スコア    A128 の OOF スコア scores_MIL_GBC_ext.npy(主)・scores_NP_ext.npy(並べる)
  分割      make_splits(y225, muniCd225, 5, 20, 0)(A128 と同じ)
  (a)       地域内ペア(同じ市町村×年、多収 × 低収)の一致率 W を120件側・105件側で。地域間 B(同じ年・
            違う市町村×年、同じ側の中)も記述。W105 − W120 の区間は muniCd 単位のクラスターブートストラップ2000回
  (b)       ペアの収量の差 g = log(多収の収量 / 低収の収量)。120件側のペアの三分位で W を出し、
            105件側の割合で重み付けした W_exp_g。年で同様に W_exp_yr。説明できた割合
  (c)       ラベルを使わない入力の性質(NP の0でない日数・NP の和・集団の件数)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A141/run_A141.py
出力: rocket/auto/outputs/A141/
"""
import os
import sys
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
from src.evaluation import make_splits  # noqa: E402

AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT = os.path.join(AO, 'A141')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
N_BOOT = 2000
lines = []


def log(msg=''):
    print(msg)
    lines.append(str(msg))


def pair_matrices(S, y, sp):
    """全乱数・全繰り返しで合算した、ペア (i 多収, j 低収) ごとの一致の和 C と採点回数 N(段階27 の pair_sums と同じ)"""
    n = len(y)
    yf = y.astype(float)
    C, N = np.zeros((n, n)), np.zeros((n, n))
    for r, f, tr, te in sp:
        d = S[:, r, te]
        cmp = ((d[:, :, None] > d[:, None, :]) + 0.5 * (d[:, :, None] == d[:, None, :])).sum(axis=0)
        pn = yf[te][:, None] * (1 - yf[te][None, :])
        C[np.ix_(te, te)] += cmp * pn
        N[np.ix_(te, te)] += S.shape[0] * pn
    return C, N


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    y = m.y.values.astype(int)
    src = m.src.values
    ok = len(m) == 225 and int(y.sum()) == 114 and (src[:120] == 'main120').all() and (src[120:] == 'hold105').all()
    log(f'確認: 225件・多収114・120件 → 105件の順 {ok}(多収 {int(y.sum())}、120件側の多収 {int(y[:120].sum())}、105件側の多収 {int(y[120:].sum())})')
    if not ok:
        raise SystemExit('件数・クラスの数が想定と違う。止めて報告する')

    lab = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv'), encoding='utf-8-sig')
    mm = m.merge(lab[['field_id', 'year', 'yield']], on=['field_id', 'year'], how='left')
    assert np.array_equal(mm.field_id.values, m.field_id.values)
    yld = mm['yield'].values.astype(float)
    log(f'確認: 収量の結合の欠け {int(np.isnan(yld).sum())}')
    if np.isnan(yld).any():
        raise SystemExit('収量の結合に欠けがある。止めて報告する')

    scores = {'MIL_GBC_x': np.load(os.path.join(AO, 'A128', 'scores_MIL_GBC_ext.npy')),
              'NP_x': np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))}
    for k, v in scores.items():
        log(f'確認: {k} の形 {v.shape}')
        assert v.shape[1:] == (20, 225)

    mu = m.muniCd.values
    sp = make_splits(y, mu, 5, 20, 0)
    leak = sum(len(set(mu[tr]) & set(mu[te])) for r, f, tr, te in sp)
    g = m.muniyear.to_numpy(dtype=str)
    yr = m.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    side = np.where(src == 'main120', 0, 1)
    sameside = side[:, None] == side[None, :]
    pos = (y[:, None] == 1) & (y[None, :] == 0)
    Wmask = same & pos
    # 地域内ペアが同じテスト fold に入るか
    fold_of = np.full((20, 225), -1)
    for r, f, tr, te in sp:
        fold_of[r, te] = f
    ii, jj = np.nonzero(Wmask)
    ok_fold = all((fold_of[:, i] == fold_of[:, j]).all() for i, j in zip(ii, jj))
    gap = np.log(yld[ii] / yld[jj])
    log(f'確認: 学習とテストの市町村の重なり {leak}、地域内ペアが常に同じテスト fold {ok_fold}、'
        f'地域内ペアで多収の収量 ≥ 低収の収量 {bool((gap >= 0).all())}(最小 g {gap.min():.4f})')
    if leak or not ok_fold or (gap < 0).any():
        raise SystemExit('確認が合わない。止めて報告する')
    pside = side[ii]
    log(f'地域内ペア: 120件側 {int((pside == 0).sum())} 組・105件側 {int((pside == 1).sum())} 組')
    yr_p = yr[ii]

    # (b) 三分位の境(120件側のペアの g)
    q = np.quantile(gap[pside == 0], [1 / 3, 2 / 3])
    gbin = np.digitize(gap, q)
    log(f'\n(b) 収量の差 g = log(多収/低収) の分布')
    for s, nm in ((0, '120件側'), (1, '105件側')):
        gg = gap[pside == s]
        log(f'  {nm}: 平均 {gg.mean():.3f}・中央値 {np.median(gg):.3f}・四分位 [{np.quantile(gg, .25):.3f}, {np.quantile(gg, .75):.3f}]、'
            f'三分位の割合(120件側の境 {q[0]:.3f}・{q[1]:.3f})' +
            ' / '.join(f'{np.mean(gbin[pside == s] == b):.2f}' for b in range(3)))
    gtab = pd.DataFrame({'side': pside, 'gap': gap, 'gbin': gbin, 'year': yr_p,
                         'field_hi': m.field_id.values[ii], 'field_lo': m.field_id.values[jj], 'muniyear': g[ii]})

    cd = mu.astype(str)
    units, cidx = np.unique(cd, return_inverse=True)
    rng = np.random.default_rng(0)
    KK = np.array([np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)) for _ in range(N_BOOT)])

    rows, brows = [], []
    for nm, S in scores.items():
        C, N = pair_matrices(S, y, sp)
        c_p, n_p = C[ii, jj], N[ii, jj]
        conc = c_p / n_p
        gtab[f'conc_{nm}'] = conc

        def W(mask, w=None):
            w = np.ones(len(c_p)) if w is None else w
            return (w * c_p * mask).sum() / (w * n_p * mask).sum()
        W120, W105 = W(pside == 0), W(pside == 1)
        B = {s: (C * between * sameside * (side[:, None] == s)).sum() / (N * between * sameside * (side[:, None] == s)).sum()
             for s in (0, 1)}
        Wbin = np.array([W((pside == 0) & (gbin == b)) for b in range(3)])
        nbin120 = np.array([((pside == 0) & (gbin == b)).sum() for b in range(3)])
        wb = np.array([np.mean(gbin[pside == 1] == b) for b in range(3)])
        Wexp_g = float((wb * Wbin).sum())
        yrs = [2016, 2017, 2018]
        Wyr = np.array([W((pside == 0) & (yr_p == t)) if ((pside == 0) & (yr_p == t)).any() else np.nan for t in yrs])
        nyr120 = np.array([((pside == 0) & (yr_p == t)).sum() for t in yrs])
        wy = np.array([np.mean(yr_p[pside == 1] == t) for t in yrs])
        miss_yr = [t for t, a, b in zip(yrs, wy, Wyr) if a > 0 and np.isnan(b)]
        Wexp_yr = float(np.nansum(wy * Wyr)) if not miss_yr else np.nan
        W105yr = np.array([W((pside == 1) & (yr_p == t)) if ((pside == 1) & (yr_p == t)).any() else np.nan for t in yrs])
        nyr105 = np.array([((pside == 1) & (yr_p == t)).sum() for t in yrs])
        W105bin = np.array([W((pside == 1) & (gbin == b)) if ((pside == 1) & (gbin == b)).any() else np.nan for b in range(3)])
        denom = W120 - W105

        def frac(we):
            return (W120 - we) / denom if abs(denom) >= 0.02 and not np.isnan(we) else np.nan

        # ブートストラップ(muniCd 単位、各ペアの重みは市町村の選ばれた回数)
        wp = KK[:, cidx[ii]].astype(float)  # (B, n_pairs)
        m0, m1 = (pside == 0), (pside == 1)
        W120_b = (wp * c_p * m0).sum(1) / (wp * n_p * m0).sum(1)
        W105_b = (wp * c_p * m1).sum(1) / np.where((wp * n_p * m1).sum(1) > 0, (wp * n_p * m1).sum(1), np.nan)
        Wbin_b = np.stack([(wp * c_p * (m0 & (gbin == b))).sum(1) / (wp * n_p * (m0 & (gbin == b))).sum(1)
                           for b in range(3)], 1)
        Wexp_g_b = Wbin_b @ wb
        d = W105_b - W120_b
        dg = W105_b - Wexp_g_b
        ci = lambda v: (np.nanquantile(v, 0.025), np.nanquantile(v, 0.975))  # noqa: E731
        log(f'\n===== {nm} =====')
        log(f'(a) W120 {W120:.3f}・W105 {W105:.3f}、W105 − W120 {W105 - W120:+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]'
            f'(W105 の区間 [{ci(W105_b)[0]:.3f}, {ci(W105_b)[1]:.3f}])')
        log(f'    地域間 B(同じ側の中): 120件側 {B[0]:.3f}・105件側 {B[1]:.3f}')
        log(f'(b) 120件側の W(g の三分位 低・中・高): ' + ' / '.join(f'{w:.3f}({n}組)' for w, n in zip(Wbin, nbin120)) +
            f' → W_exp_g {Wexp_g:.3f}、説明できた割合 {frac(Wexp_g):.2f}、W105 − W_exp_g {W105 - Wexp_g:+.3f} '
            f'[{ci(dg)[0]:+.3f}, {ci(dg)[1]:+.3f}]')
        log(f'    105件側の W(三分位 低・中・高、記述): ' + ' / '.join(
            f'{w:.3f}({n}組)' for w, n in zip(W105bin, [((pside == 1) & (gbin == b)).sum() for b in range(3)])))
        log(f'    120件側の W(2016・2017・2018): ' + ' / '.join(f'{w:.3f}({n}組)' for w, n in zip(Wyr, nyr120)) +
            f'、105件側の年の割合 ' + ' / '.join(f'{a:.2f}' for a in wy) +
            (f' → W_exp_yr {Wexp_yr:.3f}、説明できた割合 {frac(Wexp_yr):.2f}' if not miss_yr else f' → 120件側に無い年 {miss_yr} があり出さない'))
        log(f'    105件側の W(年、記述): ' + ' / '.join(f'{w:.3f}({n}組)' for w, n in zip(W105yr, nyr105)))
        rows.append({'config': nm, 'W120': W120, 'W105': W105, 'W105_minus_W120': W105 - W120,
                     'ci_lo': ci(d)[0], 'ci_hi': ci(d)[1], 'B120': B[0], 'B105': B[1],
                     'W120_gbin_lo': Wbin[0], 'W120_gbin_mid': Wbin[1], 'W120_gbin_hi': Wbin[2],
                     'W_exp_g': Wexp_g, 'frac_g': frac(Wexp_g), 'W105_minus_Wexp_g_lo': ci(dg)[0],
                     'W105_minus_Wexp_g_hi': ci(dg)[1], 'W_exp_yr': Wexp_yr, 'frac_yr': frac(Wexp_yr),
                     'n_pairs120': int(m0.sum()), 'n_pairs105': int(m1.sum())})
        brows.append(pd.DataFrame({'config': nm, 'boot': np.arange(N_BOOT), 'W120': W120_b, 'W105': W105_b, 'W_exp_g': Wexp_g_b}))

    # (c) ラベルを使わない入力の性質
    NP = X3[:, 0, :]
    feats = pd.DataFrame({'np_nonzero_days': (NP != 0).sum(1), 'np_sum': NP.sum(1),
                          'group_size': pd.Series(g).map(pd.Series(g).value_counts()).values, 'year': yr})
    log('\n(c) ラベルを使わない入力の性質(120件側 / 105件側、標準化差 = 平均の差 / 合併した SD)')
    crow = []
    for c in ['np_nonzero_days', 'np_sum', 'group_size']:
        a, b = feats[c].values[side == 0], feats[c].values[side == 1]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        log(f'  {c}: {a.mean():.3f} / {b.mean():.3f}、標準化差 {(b.mean() - a.mean()) / sd:+.2f}')
        crow.append({'feature': c, 'mean120': a.mean(), 'mean105': b.mean(), 'smd': (b.mean() - a.mean()) / sd})
    log('  年の構成(件): 120件側 ' + str(feats.year[side == 0].value_counts().sort_index().to_dict()) +
        ' / 105件側 ' + str(feats.year[side == 1].value_counts().sort_index().to_dict()))
    log(f'  市町村の数: 120件側 {len(set(mu[side == 0]))}・105件側 {len(set(mu[side == 1]))}・両側にある {len(set(mu[side == 0]) & set(mu[side == 1]))}')
    log(f'  市町村×年の数: 120件側 {len(set(g[side == 0]))}・105件側 {len(set(g[side == 1]))}')

    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(brows).to_csv(os.path.join(OUT, 'bootstrap.csv'), index=False, encoding='utf-8-sig')
    gtab.to_csv(os.path.join(OUT, 'pairs.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(crow).to_csv(os.path.join(OUT, 'input_props.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
