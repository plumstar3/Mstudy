"""段階53: longstretch1(A3)の情報は雨への応答の側か / MR_NP に A3 以外の情報があるか(EXP-062、D-033、探索)。

すべて venv_rocket。リポジトリのルートから実行する。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage53\\run_stage53.py --part trial
      A3 を段階52の作り方で計算し直して保存値・1特徴 LR(0.645・p 0.005)と一致するか、MR_NP のスコアの確認
  ... --part main
      U3・L3・U_cnt・A_cnt の1特徴 LR(置換200回、outputs/stage53/runs/ に保存して再開できる)と、記述・CLR・図
"""
import argparse
import datetime
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, ROCKET_DIR)
D51 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage51')
O52 = os.path.join(ROCKET_DIR, 'outputs', 'stage52')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage53')
RUNS = os.path.join(OUT, 'runs')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(RUNS, exist_ok=True)

sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage52'))
import run_stage52 as s52  # noqa: E402  load・longest・single_lr・pval・wilson・obs_only_auc、s46(clr_fit・lr_p・center)

s46 = s52.s46
P = 200
PERM_FEATS = ['U3', 'L3', 'U_cnt', 'A_cnt']
DESC = {'A3': '雨の直後の大きな減少が無い最長の期間(段階52、基準)', 'U3': '大きな上昇が無い最長の期間(主)',
        'L3': '雨の日(Δθ > 0)が無い最長の期間(対照)', 'U_cnt': '大きな上昇の日数', 'A_cnt': '雨の直後の大きな減少の日数',
        'U3s': 'U3 のしきい値を正の P の中央値に(感度)'}
INK, MUTED = '#28251f', '#7a7770'
C_HI, C_LO = '#2a78d6', '#eb6834'


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def mr_scores(meta, sp):
    """MR_NP: 乱数0〜9で平均したスコアを、テストの fold の中の順位 (r−1)/(n−1) にして分割20回で平均(D-033)。生の平均も返す。"""
    from scipy.stats import rankdata
    S = np.stack([np.load(os.path.join(D51, 'scores', f'MR_NP_s{k}.npz'))['S'][0] for k in range(10)]).mean(0)   # (20, n)
    Rk = np.full_like(S, np.nan)
    for r, f_, tr, te in sp:
        Rk[r, te] = (rankdata(S[r, te]) - 1) / (len(te) - 1)
    assert np.isfinite(Rk).all()
    return Rk.mean(0), S.mean(0)


def build():
    meta, y, NP, R, D, TH, sp, Yp, ok_r, ok_d = s52.load()
    P_ = np.maximum(D, 0.0)
    thr_np = float(NP.mean())
    thr_p = float(P_.mean())
    thr_ps = float(np.median(P_[P_ > 0]))
    n = len(meta)
    F = {k: np.full(n, np.nan) for k in ['A3', 'U3', 'L3', 'U_cnt', 'A_cnt', 'U3s', 'frac_big_rise', 'n_rain', 'n_big_rise']}
    for i in range(n):
        noA = NP[i] - thr_np > 0                      # 段階52の A3 と同じ(1 = 大きな減少が無い日)
        noU = ~(P_[i] > thr_p)
        noL = ~(D[i] > 0)
        noUs = ~(P_[i] > thr_ps)
        F['A3'][i] = s52.longest(noA, drop_first=True)
        F['U3'][i] = s52.longest(noU, drop_first=True)
        F['L3'][i] = s52.longest(noL, drop_first=True)
        F['U3s'][i] = s52.longest(noUs, drop_first=True)
        F['U_cnt'][i] = float((~noU).sum())
        F['A_cnt'][i] = float((~noA).sum())
        nr = int((D[i] > 0).sum())
        F['n_rain'][i] = nr
        F['n_big_rise'][i] = float((~noU).sum())
        F['frac_big_rise'][i] = (~noU).sum() / nr if nr else np.nan
    mr_rank, mr_raw = mr_scores(meta, sp)
    f = pd.concat([meta[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'flower_source']], pd.DataFrame(F)], axis=1)
    f['MR_NP_rank'] = mr_rank
    f['MR_NP_raw'] = mr_raw
    f52 = pd.read_csv(os.path.join(O52, 'field_features.csv'), encoding='utf-8-sig')
    f = f.merge(f52[['field_id', 'year', 'A0', 'A3']].rename(columns={'A0': 'A0_s52', 'A3': 'A3_s52'}), on=['field_id', 'year'],
                how='left')
    return dict(meta=meta, y=y, NP=NP, D=D, sp=sp, Yp=Yp, f=f, thr_np=thr_np, thr_p=thr_p, thr_ps=thr_ps)


def within_spearman(f, a, b):
    from scipy.stats import spearmanr
    g = f.muniyear.values.astype(str)
    x, z = f[a].values.astype(float), f[b].values.astype(float)
    m = np.isfinite(x) & np.isfinite(z)
    return (int(m.sum()), float(spearmanr(x[m], z[m])[0]),
            float(spearmanr(s46.center(x[m], g[m]), s46.center(z[m], g[m]))[0]))


# ====================================================================== 試運転
def part_trial():
    log(f'\n######## --part trial  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    log('\n==== 最初に ====')
    log('  import: 段階52の load・longest・single_lr・pval・wilson・obs_only_auc と、段階52 経由で段階46の clr_fit・lr_p・center')
    d = build()
    f = d['f']
    log(f'  しきい値: NP の全体平均 {d["thr_np"]:.5f}(段階52と同じ)、P の全体平均 {d["thr_p"]:.5f}、感度: 正の P の中央値 {d["thr_ps"]:.5f}')
    ok = np.allclose(f.A3, f.A3_s52, equal_nan=True)
    log(f'  A3 を段階52の作り方で計算し直した値が outputs/stage52/field_features.csv と全120件で一致: {ok}')
    assert ok
    t0 = datetime.datetime.now()
    res = s52.single_lr(f.A3.values.astype(float), d['y'], d['sp'], d['Yp'], P)
    a = float(np.nanmean(res['auc'][:, 0]))
    null = np.nanmean(res['auc'][:, 1:], axis=0)
    z = np.load(os.path.join(O52, 'runs', 'A3.npz'))
    same = np.allclose(res['auc'], z['auc'], equal_nan=True)
    log(f'  A3 の1特徴 LR: 全体 AUC {a:.4f}、p {s52.pval(null, a):.4f}(段階52: 0.645・p 0.005)。fold × ラベルの AUC が段階52の runs/A3.npz と'
        f'一致 {same}。所要 {(datetime.datetime.now() - t0).total_seconds():.0f} 秒')
    assert same
    n, r0, rw0 = within_spearman(f, 'A0_s52', 'MR_NP_raw')
    log(f'  MR_NP のスコア(生の平均、段階52と同じ)と A0 の Spearman: 全体 {r0:.3f}、層の中 {rw0:.3f}(段階52: −0.547・−0.631)')
    n, r1, rw1 = within_spearman(f, 'A0_s52', 'MR_NP_rank')
    n, r2, rw2 = within_spearman(f, 'A3', 'MR_NP_rank')
    n, r3, rw3 = within_spearman(f, 'A3', 'MR_NP_raw')
    n, r4, rw4 = within_spearman(f, 'MR_NP_rank', 'MR_NP_raw')
    log(f'  MR_NP のスコア(fold の中の順位の平均、D-033)と A0: 全体 {r1:.3f}・層の中 {rw1:.3f}。A3 と: 全体 {r2:.3f}・層の中 {rw2:.3f}'
        f'(生の平均と A3: {r3:.3f}・{rw3:.3f})。順位の平均と生の平均の Spearman {r4:.3f}・層の中 {rw4:.3f}')
    for k in ['A3', 'U3', 'L3', 'U_cnt', 'A_cnt', 'U3s']:
        v = f[k]
        log(f'  {k}: 欠け 多収 {int(v[f.y == 1].isna().sum())}・低収 {int(v[f.y == 0].isna().sum())}、平均 多収 {v[f.y == 1].mean():.2f} / '
            f'低収 {v[f.y == 0].mean():.2f}、範囲 {v.min():.0f}〜{v.max():.0f}')


# ====================================================================== 本番
def clr_models(y, g, raw, models):
    C = pd.DataFrame({c: s46.center(raw[c].values.astype(float), g) for c in raw.columns})
    G = len(np.unique(g))
    sdw = np.sqrt((C ** 2).sum(0) / (len(C) - G))
    Z = (C / sdw).values
    names = list(raw.columns)
    rows = []
    for name, cols in models:
        idx = [names.index(c) for c in cols]
        b, se, ll, conv, sc = s46.clr_fit(y, Z[:, idx], g)
        for j, c in enumerate(cols):
            others = [names.index(q) for q in cols if q != c]
            _, _, ll_d, _, _ = s46.clr_fit(y, Z[:, others], g)
            stat, p = s46.lr_p(ll, ll_d, 1)
            rows.append({'model': name, 'term': c, 'coef': b[j], 'se': se[j], 'OR': np.exp(b[j]),
                         'OR_lo': np.exp(b[j] - 1.959964 * se[j]), 'OR_hi': np.exp(b[j] + 1.959964 * se[j]),
                         'lr_stat': stat, 'p_lr_ref': p, 'converged': conv})
    return pd.DataFrame(rows), sdw


def within_auc(v, y, g):
    num = den = 0.0
    for s in np.unique(g):
        m = g == s
        hi, lo = v[m & (y == 1)], v[m & (y == 0)]
        if len(hi) and len(lo):
            d = hi[:, None] - lo[None, :]
            num += (d > 0).sum() + 0.5 * (d == 0).sum()
            den += d.size
    return num / den, int(den)


def part_main():
    from scipy.stats import spearmanr
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    log(f'\n######## --part main  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = build()
    f, y, sp, Yp = d['f'], d['y'], d['sp'], d['Yp']
    g = f.muniyear.values.astype(str)
    obs = (f.flower_source == 'obs').values
    rows = []
    for k in ['A3'] + PERM_FEATS + ['U3s']:
        nP = P if k in PERM_FEATS + ['A3'] else 0
        fn = os.path.join(RUNS, f'{k}.npz')
        if os.path.exists(fn):
            z = np.load(fn)
            res = {q: z[q] for q in z.files}
        else:
            t0 = datetime.datetime.now()
            res = s52.single_lr(f[k].values.astype(float), y, sp, Yp, nP)
            np.savez(fn, **res)
            log(f'  {k}: 計算 {(datetime.datetime.now() - t0).total_seconds():.0f} 秒(置換 {nP} 回)')
        a = float(np.nanmean(res['auc'][:, 0]))
        b = float(np.nanmean(res['bacc'][:, 0]))
        v = f[k].values.astype(float)
        vi = SimpleImputer(strategy='median').fit_transform(v[:, None])
        cf = float(LogisticRegression(C=1.0, max_iter=1000).fit(StandardScaler().fit_transform(vi), y).coef_.ravel()[0])
        row = {'feature': k, 'desc': DESC[k], 'permuted': nP > 0, 'counted': k in PERM_FEATS, 'auc': a, 'bacc': b,
               'n_missing_hi': int(np.isnan(v[y == 1]).sum()), 'n_missing_lo': int(np.isnan(v[y == 0]).sum()),
               'mean_hi': float(np.nanmean(v[y == 1])), 'mean_lo': float(np.nanmean(v[y == 0])),
               'coef_full': cf, 'direction': '多収で大きい' if cf > 0 else ('多収で小さい' if cf < 0 else '0'),
               'frac_folds_same_sign': float(np.mean(np.sign(res['coefs']) == np.sign(cf))),
               'auc_obs92': s52.obs_only_auc(v, y, sp, obs)}
        if nP:
            null = np.nanmean(res['auc'][:, 1:], axis=0)
            nb = np.nanmean(res['bacc'][:, 1:], axis=0)
            p = s52.pval(null, a)
            lo, hi = s52.wilson(p, len(null))
            row.update({'auc_null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': len(null), 'wilson_lo': lo,
                        'wilson_hi': hi, 'p_bacc': s52.pval(nb, b)})
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, 'single_lr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 1特徴 LR ====')
    cols = ['feature', 'auc', 'auc_null_q95', 'p', 'wilson_lo', 'wilson_hi', 'bacc', 'p_bacc', 'direction', 'frac_folds_same_sign',
            'mean_hi', 'mean_lo', 'n_missing_hi', 'n_missing_lo', 'auc_obs92']
    log(S[cols].round(4).to_string(index=False))
    sel = S[S.counted]
    log(f'  置換で p を出した比較(A3 の確認を除く) {len(sel)} 個、p < 0.05 は {int((sel.p < 0.05).sum())} 個'
        f'(偶然でも平均 {0.05 * len(sel):.2f} 個)')
    # 集団ごとの向き
    both = f.groupby('muniyear').y.agg(lambda s: s.nunique() == 2)
    gd = []
    for k in ['A3'] + PERM_FEATS + ['U3s']:
        dd = []
        for mu in both[both].index:
            q = f[f.muniyear == mu]
            hi, lo = q[q.y == 1][k].mean(), q[q.y == 0][k].mean()
            if np.isfinite(hi) and np.isfinite(lo):
                dd.append(hi - lo)
        dd = np.array(dd)
        gd.append({'feature': k, 'n_groups': len(dd), 'n_hi_larger': int((dd > 0).sum()), 'n_hi_smaller': int((dd < 0).sum()),
                   'n_equal': int((dd == 0).sum()), 'median_diff': float(np.median(dd))})
    GD = pd.DataFrame(gd)
    GD.to_csv(os.path.join(OUT, 'group_direction.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 集団ごとの「多収の平均 − 低収の平均」(両クラスがある集団) ====')
    log(GD.round(3).to_string(index=False))
    # 相関
    pairs = [('A3', b) for b in ['U3', 'L3', 'U_cnt', 'A_cnt', 'U3s', 'frac_big_rise', 'n_rain', 'MR_NP_rank', 'MR_NP_raw']]
    pairs += [('U3', 'L3'), ('U3', 'U_cnt'), ('U3', 'MR_NP_rank'), ('L3', 'MR_NP_rank'), ('A_cnt', 'U_cnt'),
              ('A_cnt', 'MR_NP_rank'), ('U_cnt', 'MR_NP_rank'), ('A0_s52', 'MR_NP_raw'), ('A0_s52', 'MR_NP_rank')]
    CR = pd.DataFrame([dict(zip(['a', 'b', 'n', 'rho', 'rho_within'], (a_, b_) + within_spearman(f, a_, b_))) for a_, b_ in pairs])
    CR.to_csv(os.path.join(OUT, 'corr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== Spearman(全体・市町村×年の中で中心化した後) ====')
    log(CR.round(3).to_string(index=False))
    log('\n  雨の日のうち大きな上昇の日の割合: ' + '、'.join(
        f'{nm} 平均 {f.loc[f.y == c, "frac_big_rise"].mean():.3f}・中央値 {f.loc[f.y == c, "frac_big_rise"].median():.3f}'
        f'(雨の日 平均 {f.loc[f.y == c, "n_rain"].mean():.1f}・大きな上昇の日 平均 {f.loc[f.y == c, "n_big_rise"].mean():.1f})'
        for c, nm in [(1, '多収'), (0, '低収')]))
    # CLR
    out = []
    for part, rawcols, models in [
            ('A', ['A3', 'U3'], [('A3 のみ', ['A3']), ('U3 のみ', ['U3']), ('A3 + U3', ['A3', 'U3'])]),
            ('B', ['MR_NP_rank', 'A3'], [('MR_NP のみ', ['MR_NP_rank']), ('A3 のみ', ['A3']), ('MR_NP + A3', ['MR_NP_rank', 'A3'])])]:
        m = f[rawcols].notna().all(axis=1).values
        CL, sdw = clr_models(y[m], g[m], f.loc[m, rawcols].reset_index(drop=True), models)
        CL.insert(0, 'part', part)
        ys, gs = y[m], g[m]
        n_eff = int(sum(m_.sum() for s in np.unique(gs) for m_ in [gs == s] if 0 < ys[m_].sum() < m_.sum()))
        s_eff = int(sum(1 for s in np.unique(gs) if 0 < ys[gs == s].sum() < (gs == s).sum()))
        CL['n_used'], CL['n_strata_used'] = n_eff, s_eff
        out.append(CL)
        log(f'\n==== CLR {part}(両クラスがある層 {s_eff}・{n_eff} 件、層の中で標準化、p は参考) ====')
        log('  層の中の SD: ' + '、'.join(f'{c} {sdw[c]:.4g}' for c in rawcols))
        log(CL.round(4).to_string(index=False))
    CL = pd.concat(out, ignore_index=True)
    CL.to_csv(os.path.join(OUT, 'clr.csv'), index=False, encoding='utf-8-sig')
    a1 = CL[(CL.part == 'A') & (CL.model == 'A3 のみ')].coef.iloc[0]
    a2 = CL[(CL.part == 'A') & (CL.model == 'A3 + U3') & (CL.term == 'A3')].coef.iloc[0]
    log(f'  A: A3 の係数 {a1:.4f} → U3 を入れて {a2:.4f}(比 {a2 / a1:.3f})。絶対値が半分以下か: {abs(a2) <= abs(a1) / 2}')
    bb = CL[(CL.part == 'B') & (CL.model == 'MR_NP + A3')].set_index('term')
    inc = {t: bool(bb.loc[t, 'OR_lo'] <= 1 <= bb.loc[t, 'OR_hi']) for t in ['MR_NP_rank', 'A3']}
    log(f'  B: MR_NP + A3 の95%区間が1を含むか: MR_NP {inc["MR_NP_rank"]}、A3 {inc["A3"]}')
    # 残差の層の中の AUC
    mrc = s46.center(f.MR_NP_rank.values, g)
    a3c = s46.center(f.A3.values.astype(float), g)
    beta = float((mrc * a3c).sum() / (a3c ** 2).sum())
    resid = mrc - beta * a3c
    rr = []
    for nm, v in [('MR_NP のスコア', f.MR_NP_rank.values), ('−A3', -f.A3.values.astype(float)), ('残差(MR_NP − b × A3)', resid)]:
        w, npair = within_auc(v, y, g)
        rr.append({'quantity': nm, 'within_auc': w, 'n_pairs': npair})
    RR = pd.DataFrame(rr)
    RR.to_csv(os.path.join(OUT, 'residual_within_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== MR_NP のスコアを A3 に回帰した残差(層の中で中心化、原点を通る回帰の b = {beta:.5f})の層の中の AUC(置換なし) ====')
    log(RR.round(4).to_string(index=False))
    f['MR_NP_resid'] = resid
    f.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    plots(f, S, CR)
    log(f'\n  完了 {datetime.datetime.now():%Y-%m-%d %H:%M}')


# ====================================================================== 図
def plots(f, S, CR):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    rng = np.random.default_rng(0)
    St = S.set_index('feature')

    def style(ax):
        ax.grid(color='#e6e4df', lw=0.6)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, k, title in [(axes[0], 'A3', 'A3: 大きな減少が無い最長(基準)'), (axes[1], 'U3', 'U3: 大きな上昇が無い最長(主)'),
                         (axes[2], 'L3', 'L3: 雨の日が無い最長(対照)')]:
        for x0, c, col in [(0, 1, C_HI), (1, 0, C_LO)]:
            v = f.loc[f.y == c, k].dropna().values
            ax.boxplot([v], positions=[x0], widths=0.5, showfliers=False, medianprops=dict(color=INK),
                       boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(x0 + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.8, zorder=3, edgecolor='white', linewidth=0.5)
        ax.set_xticks([0, 1], ['多収', '低収'])
        r = St.loc[k]
        ax.set_title(f'{title}\nAUC {r.auc:.3f}、p {r.p:.3f}', fontsize=10, color=INK)
        ax.set_ylabel('日数')
        style(ax)
        ax.grid(axis='x', visible=False)
    fig.suptitle('段階53: A3・U3・L3 のクラス別の分布(点は圃場、1日目から始まる区間を除いた最長の日数)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_dist.png'), dpi=150)
    plt.close(fig)

    for fn, xk, yk, xl, yl in [('fig_A3_U3.png', 'U3', 'A3', 'U3: 大きな上昇が無い最長の日数', 'A3: 大きな減少が無い最長の日数'),
                               ('fig_MR_A3.png', 'A3', 'MR_NP_rank', 'A3: 大きな減少が無い最長の日数',
                                'MR_NP のスコア(fold の中の順位の平均)')]:
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        for c, col, nm in [(1, C_HI, '多収'), (0, C_LO, '低収')]:
            q = f[f.y == c]
            ax.scatter(q[xk] + rng.uniform(-0.2, 0.2, len(q)), q[yk], s=22, color=col, alpha=0.85, edgecolor='white', linewidth=0.5,
                       label=nm, zorder=3)
        r = CR[(CR.a == ('A3' if 'A3' in (xk, yk) else xk)) & (CR.b == (xk if yk == 'A3' else yk))]
        rt = f'ρ {r.rho.iloc[0]:+.2f}(層の中 {r.rho_within.iloc[0]:+.2f})' if len(r) else ''
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f'{yl.split(":")[0]} と {xl.split(":")[0]}  {rt}', fontsize=10, color=INK, loc='left')
        ax.legend(frameon=False, fontsize=9)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fn), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['trial', 'main'], required=True)
    a = ap.parse_args()
    {'trial': part_trial, 'main': part_main}[a.part]()


if __name__ == '__main__':
    main()
