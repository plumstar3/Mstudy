"""段階56: longstretch1 のしきい値を変えた比較と、雨の無い日の減少量は何で変わるか(EXP-065、D-036、探索)。

段階55の指示書の更新版に加わった D・E。A〜C は再実行せず、段階55の関数と保存値を読むだけにする。すべて venv_rocket。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage56\\run_stage56.py --part trial
      対象の日数、AUC の行列計算と段階55の保存値(sklearn、21設定 × 100 fold × 1001)の一致、S01〜S04 の再現
  ... --part main
      D(42設定、置換1000回、max-T)、E(記述と感度分析)、図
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage55'))
import run_stage55 as s55  # noqa: E402  load・classify・series・features・longstretch・ap(log は使わない)

s52 = s55.s52
O55 = os.path.join(ROCKET_DIR, 'outputs', 'stage55')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage56')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)

T, P = 59, 1000
MULT = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4]
COMMON = [-0.003, -0.005, -0.00739, -0.01, -0.0125, -0.015, -0.0175, -0.02, -0.025, -0.03, -0.04]
# 期待値(チャットの試算): 共通しきい値 → 乾いた日, 雨の直後の日, N の AUC, p, NP の AUC, p
EXP = {-0.005: (997, 2240, .551, .201, .623, .009), -0.00739: (621, 1853, .601, .038, .640, .003),
       -0.01: (410, 1520, .564, .133, .645, .003), -0.015: (223, 1061, .488, .559, .543, .230),
       -0.02: (127, 785, .583, .050, .612, .018), -0.03: (50, 495, .539, .244, .553, .196)}
INK, MUTED = '#28251f', '#7a7770'
C_N, C_NP = '#eb6834', '#2a78d6'


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


# ====================================================================== 1特徴 LR の AUC(行列計算)
def fast_auc(v, y, sp, Yp):
    """段階52の single_lr と同じ fold × ラベルの AUC。1特徴の LR の順位は「値 × 係数の符号」だけで決まり、
    係数の符号は学習データでの共分散の符号に等しい。共分散がちょうど0の組だけは sklearn で計算する。"""
    from scipy.stats import rankdata
    Y = np.vstack([y[None, :], Yp[:P]]).astype(np.int64)
    x = v.astype(np.int64)
    assert np.array_equal(x, v)
    out, n_zero = np.full((len(sp), len(Y)), np.nan), 0
    for q, (r, f_, tr, te) in enumerate(sp):
        Ytr, Yte = Y[:, tr], Y[:, te]
        cov = len(tr) * (Ytr @ x[tr]) - Ytr.sum(1) * x[tr].sum()
        n1 = Yte.sum(1)
        n0 = len(te) - n1
        ok = (n1 > 0) & (n0 > 0)
        a = np.full(len(Y), np.nan)
        a[ok] = ((Yte @ rankdata(x[te]))[ok] - n1[ok] * (n1[ok] + 1) / 2) / (n1[ok] * n0[ok])
        out[q] = np.where(cov > 0, a, 1 - a)
        z = np.flatnonzero((cov == 0) & ok)
        if len(z):
            n_zero += len(z)
            out[q, z] = s52.lr_task(v, tr, te, Y[z])[0]
    return out, n_zero


def summarize(auc):
    m = np.nanmean(auc, axis=0)
    return float(m[0]), m[1:]


# ====================================================================== 試運転
def part_trial():
    t0 = datetime.datetime.now()
    log(f'\n######## --part trial  {t0:%Y-%m-%d %H:%M}')
    log(f'  python {sys.version.split()[0]}、numpy {np.__version__}、pandas {pd.__version__}')
    log('  import: 段階55の load・classify・series・features・longstretch・ap、段階52の lr_task・single_lr・pval・wilson')
    log('  探索。D と E の1〜4はチャットで結果を見た後に書いた設定、E の5は試算なし(D-036)')
    d = s55.load()
    c = s55.classify(d)
    q = c['dry'] & ~c['near']
    n1, n2 = int(q.sum()), int((q & c['big']).sum())
    ok_n = (n1, n2) == (1445, 426)
    log(f'  乾いた日の減少 かつ 雨が無い {n1} 日、うち大きな減少 {n2} 日(期待 1445・426): 一致 {ok_n}')
    S55 = pd.read_csv(os.path.join(O55, 'single_lr.csv'), encoding='utf-8-sig').set_index('id')
    ok, mx, nz, bad_p = True, 0, 0, []
    for k in s55.SPEC:
        z = np.load(os.path.join(O55, 'runs', f'{k}.npz'))
        a, n0 = fast_auc(z['v'], d['y'], d['sp'], d['Yp'])
        same = np.allclose(a, z['auc'], rtol=0, atol=1e-12, equal_nan=True)
        ok &= same
        mx = max(mx, float(np.nanmax(np.abs(a - z['auc']))))
        nz += n0
        ob, null = summarize(a)
        if abs(ob - S55.auc[k]) > 1e-9 or abs(s52.pval(null, ob) - S55.p[k]) > 1e-9:
            bad_p.append(k)
    log(f'  行列計算の AUC と段階55の保存値(sklearn、22設定 × 100 fold × 1001 ラベル): 一致 {ok}、|差| の最大 {mx:.1e}。'
        f'共分散がちょうど0で sklearn を使った組 {nz}。AUC・p が段階55の表と違う設定: {bad_p}')
    ls = {(s, t): np.array([s55.longstretch(x, t) for x in d[s]]) for s in ('N', 'NP') for t in (-0.00739,)}
    ff = pd.read_csv(os.path.join(O55, 'field_features.csv'), encoding='utf-8-sig')
    ok3 = np.array_equal(ls['NP', -0.00739], ff.S03) and np.array_equal(ls['N', -0.00739], ff.S04)
    log(f'  共通 −0.00739 の longstretch1 が段階55の S03・S04(正確な平均 {d["NP"].mean():.6f})と全120件で一致: {ok3}')
    log(f'  本番に進めるか: {ok_n and ok and not bad_p}  [{(datetime.datetime.now() - t0).total_seconds():.0f} 秒]')


# ====================================================================== D
def part_D(d, c):
    y, sp, Yp = d['y'], d['sp'], d['Yp']
    rows, OBS, NULL, FE = [], {}, {}, {}
    zero = 0
    for s in ('N', 'NP'):
        X = d[s]
        for kind, vals in (('mult', MULT), ('common', COMMON)):
            for t in vals:
                thr = X.mean(1) * t if kind == 'mult' else np.full(len(X), t)
                v = np.array([s55.longstretch(X[i], thr[i]) for i in range(len(X))], float)
                a, n0 = fast_auc(v, y, sp, Yp)
                zero += n0
                ob, null = summarize(a)
                big = X <= thr[:, None]
                p = s52.pval(null, ob)
                lo, hi = s52.wilson(p, P)
                key = (s, kind, t)
                OBS[key], NULL[key], FE[key] = ob, null, v
                e = EXP.get(t) if kind == 'common' else None
                rows.append({'series': s, 'kind': kind, 'threshold': t, 'auc': ob, 'null_q95': float(np.quantile(null, .95)), 'p': p,
                             'wilson_lo': lo, 'wilson_hi': hi, 'mean_hi': v[y == 1].mean(), 'mean_lo': v[y == 0].mean(),
                             'n_big_dry': int((big & c['dry']).sum()), 'n_big_post': int((big & (d['NP'] < 0)).sum()),
                             'n_fields_no_big': int((~big.any(1)).sum()),
                             'n_no_big_hi': int((~big.any(1) & (y == 1)).sum()), 'n_no_big_lo': int((~big.any(1) & (y == 0)).sum()),
                             'exp_auc': e[2 if s == 'N' else 4] if e else np.nan, 'exp_p': e[3 if s == 'N' else 5] if e else np.nan,
                             'exp_n_dry': e[0] if e and s == 'N' else np.nan, 'exp_n_post': e[1] if e else np.nan})
    S = pd.DataFrame(rows)
    S['d_auc'], S['d_p'] = S.auc - S.exp_auc, S.p - S.exp_p
    S['mismatch'] = (S.d_auc.abs() > .002) | (S.d_p.abs() > .01) | (S.exp_n_dry.notna() & (S.exp_n_dry != S.n_big_dry)) | \
        (S.exp_n_post.notna() & (S.exp_n_post != S.n_big_post))
    # 同じ特徴量の設定(D の中・段階55の A)
    ff = pd.read_csv(os.path.join(O55, 'field_features.csv'), encoding='utf-8-sig')
    seen = {k: ff[k].values.astype(float) for k in s55.SPEC if k != 'S07'}
    same = []
    for key, v in FE.items():
        m = next((k for k, u in seen.items() if np.array_equal(u, v)), '')
        same.append(m)
        if not m:
            seen[f'{key[0]}・{key[1]}・{key[2]}'] = v
    S['same_as'] = same
    S.to_csv(os.path.join(OUT, 'threshold_sweep.csv'), index=False, encoding='utf-8-sig')
    log('\n==== D: しきい値を変えた比較(置換1000回) ====')
    log(S.drop(columns=['wilson_lo', 'wilson_hi', 'exp_n_dry', 'exp_n_post', 'n_no_big_hi', 'n_no_big_lo']).round(4).to_string(index=False))
    log(f'  期待値と AUC 0.002・p 0.01・日数で違うもの: {S[S.mismatch][["series", "kind", "threshold"]].values.tolist()}')
    # 観測値を sklearn で確かめる
    chk = max(abs(np.nanmean(s52.single_lr(FE[k], y, sp, Yp, 0)['auc'][:, 0]) - OBS[k]) for k in FE)
    log(f'  42設定の観測 AUC と段階52の single_lr(sklearn)との差の最大 {chk:.1e}。共分散0で sklearn を使った組 {zero}')
    new = S[S.same_as == '']
    A = pd.read_csv(os.path.join(O55, 'single_lr.csv'), encoding='utf-8-sig')
    A = A[A.same_as.isna()]
    log(f'  比較の数: D 42個のうち既出と同じ特徴量 {int((S.same_as != "").sum())} 個 {[x for x in same if x]}。新しい設定 {len(new)} 個、p < 0.05 は '
        f'{int((new.p < .05).sum())} 個(N {int(((new.p < .05) & (new.series == "N")).sum())}・NP {int(((new.p < .05) & (new.series == "NP")).sum())})。'
        f'段階55の {len(A)} 個(p < 0.05 は {int((A.p < .05).sum())} 個)と合わせて {len(A) + len(new)} 個中 {int((A.p < .05).sum() + (new.p < .05).sum())} 個')
    # max-T
    mt = []
    for nm, s, kinds, e, main in [('N の21通り', 'N', ('mult', 'common'), .262, True), ('NP の共通11通り', 'NP', ('common',), .011, True),
                                  ('NP の倍率10通り', 'NP', ('mult',), .039, True), ('参考: NP の21通り', 'NP', ('mult', 'common'), np.nan, False),
                                  ('参考: N の共通11通り', 'N', ('common',), np.nan, False), ('参考: N の倍率10通り', 'N', ('mult',), np.nan, False)]:
        ks = [k for k in OBS if k[0] == s and k[1] in kinds]
        best = max(ks, key=OBS.get)
        null = np.max([NULL[k] for k in ks], axis=0)
        p = s52.pval(null, OBS[best])
        lo, hi = s52.wilson(p, P)
        mt.append({'set': nm, 'n_thresholds': len(ks), 'best_kind': best[1], 'best_threshold': best[2], 'max_auc': OBS[best],
                   'null_max_q95': float(np.quantile(null, .95)), 'p_maxT': p, 'wilson_lo': lo, 'wilson_hi': hi, 'exp_p': e, 'planned': main})
    M = pd.DataFrame(mt)
    M.to_csv(os.path.join(OUT, 'threshold_maxT.csv'), index=False, encoding='utf-8-sig')
    log('\n==== D: 選択込みの p(max-T) ====')
    log(M.round(4).to_string(index=False))
    pv = S.pivot_table(index=['kind', 'threshold'], columns='series', values='auc')
    for k in ('common', 'mult'):
        z = pv.loc[k]
        log(f'  {k}: NP の AUC が N より高いしきい値 {int((z.NP > z.N).sum())}/{len(z)}、差の範囲 {(z.NP - z.N).min():+.3f}〜{(z.NP - z.N).max():+.3f}')
    return S, M


# ====================================================================== E
def part_E(d, c):
    from scipy.stats import spearmanr
    N, R, TH, D = d['N'], d['R'], d['TH'], d['D']                  # TH は 0〜59日
    q = c['dry'] & ~c['near']
    w = pd.read_csv(s55.WEATHER, encoding='utf-8-sig', usecols=['field_id', 'year', 'date', 'TMP_max', 'RH', 'WIND', 'GSR'], parse_dates=['date'])
    w = w.merge(d['m'][['field_id', 'year']], on=['field_id', 'year']).set_index(['field_id', 'year', 'date'])
    ii, tt = np.nonzero(q)
    t = tt + 1
    mn, mx = R.min(1), R.max(1)
    prev = TH[ii, t - 1]
    days = np.arange(1, T + 1)
    lo_a, hi_a = np.empty(len(ii)), np.empty(len(ii))
    for k, (i, u) in enumerate(zip(ii, t)):
        keep = (days != u) & (days != u - 1)
        lo_a[k], hi_a[k] = R[i, keep].min(), R[i, keep].max()
    last = np.array([next((s for s in range(u, 0, -1) if D[i, s - 1] > 0), 0) for i, u in zip(ii, t)])
    E = pd.DataFrame({'i': ii, 'field_id': d['meta'].field_id.values[ii], 'year': d['meta'].year.values[ii], 'y': d['y'][ii], 't': t,
                      'date': [d['fl'][i] + pd.Timedelta(days=int(u)) for i, u in zip(ii, t)], 'decline': -N[ii, tt], 'big': c['big'][ii, tt],
                      'wet': (prev - mn[ii]) / (mx - mn)[ii], 'wet_a': (prev - lo_a) / (hi_a - lo_a),
                      'wet_b': np.where(t >= 2, (TH[ii, np.maximum(t - 2, 0)] - mn[ii]) / (mx - mn)[ii], np.nan),
                      'days_since_rise': np.where(last > 0, t - last, np.nan)})
    E = E.join(w[['GSR', 'TMP_max', 'RH', 'WIND']], on=['field_id', 'year', 'date'])
    assert E[['GSR', 'TMP_max', 'RH', 'WIND', 'wet', 'wet_a']].notna().all().all()
    E['days_after_flowering'] = E.t
    E.drop(columns='i').to_csv(os.path.join(OUT, 'dry_day_factors.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== E: 雨の無い日の減少量({len(E)} 日、うち大きな減少 {int(E.big.sum())} 日、{E.i.nunique()} 圃場、記述) ====')
    WL = {'wet': '元の定義', 'wet_a': '(a) 最小・最大から当日と前日を除く', 'wet_b': '(b) 2日前の θ'}
    exp1 = [.149, .375, .512, .778]
    bn = ['0〜25%', '25〜50%', '50〜75%', '75〜100%']
    rows = []
    for k, nm in WL.items():
        v = E[k]
        log(f'  {nm}: 使える日 {int(v.notna().sum())}、0未満 {int((v < 0).sum())}・1超 {int((v > 1).sum())}')
        b = np.digitize(v, [.25, .5, .75])
        for j in range(4):
            m = v.notna() & (b == j)
            rows.append({'factor': k, 'class': bn[j], 'n_days': int(m.sum()), 'n_fields': E.i[m].nunique(), 'frac_big': E.big[m].mean(),
                         'median_decline': E.decline[m].median(), 'expected': exp1[j] if k == 'wet' else np.nan})
    for (a, b_, nm), e in zip([(4, 4, '4日目'), (5, 5, '5日目'), (6, 7, '6〜7日目'), (8, 10, '8〜10日目'), (11, 99, '11日目以降')],
                              [.421, .302, .237, .287, .162]):
        m = E.days_since_rise.between(a, b_)
        rows.append({'factor': 'days_since_rise', 'class': nm, 'n_days': int(m.sum()), 'n_fields': E.i[m].nunique(), 'frac_big': E.big[m].mean(),
                     'median_decline': E.decline[m].median(), 'expected': e})
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(OUT, 'dry_day_classes.csv'), index=False, encoding='utf-8-sig')
    log(f'  上昇が窓の中に無い日 {int(E.days_since_rise.isna().sum())}、上昇から3日以内の日 {int((E.days_since_rise <= 3).sum())}')
    log(B.round(4).to_string(index=False))
    ex = {'wet': .453, 'days_since_rise': -.403, 'GSR': .093, 'TMP_max': .134, 'RH': -.141, 'WIND': .016, 'days_after_flowering': -.214}
    rs = []
    for k in ['wet', 'wet_a', 'wet_b', 'days_since_rise', 'GSR', 'TMP_max', 'RH', 'WIND', 'days_after_flowering']:
        r = []
        for i, g in E.dropna(subset=[k]).groupby('i'):
            if len(g) >= 8 and g[k].nunique() > 1:
                r.append(spearmanr(g.decline, g[k])[0])
        r = np.array(r)
        rs.append({'factor': k, 'n_fields': len(r), 'median': np.median(r), 'q25': np.quantile(r, .25), 'q75': np.quantile(r, .75),
                   'frac_pos': (r > 0).mean(), 'expected': ex.get(k, np.nan)})
    RS = pd.DataFrame(rs)
    # 同じ日・同じ圃場(3つの定義がそろう)での比較
    q3 = E.dropna(subset=['wet_b'])
    g8 = [g for _, g in q3.groupby('i') if len(g) >= 8]
    RS['median_common_days'] = RS.factor.map({k: np.median([spearmanr(g.decline, g[k])[0] for g in g8]) for k in WL})
    RS.to_csv(os.path.join(OUT, 'dry_day_spearman.csv'), index=False, encoding='utf-8-sig')
    log('\n==== E-3・E-5: 減少量(−N)との圃場内 Spearman(中央値) ====')
    log(RS.round(3).to_string(index=False))
    log(f'  (median_common_days は t ≥ 2 の同じ日・{len(g8)} 圃場での比較)')
    ch = (E.wet - E.wet_a).abs() > 1e-12
    log(f'  (a) で値が変わる日 {int(ch.sum())} 日({E.i[ch].nunique()} 圃場、1圃場で最大 {E[ch].groupby("i").size().max()} 日)、その日の元の湿り具合の中央値 {E.wet[ch].median():.3f}')
    r = [spearmanr(g.wet, g.days_since_rise)[0] for _, g in E.dropna(subset=['days_since_rise']).groupby('i') if len(g) >= 8 and g.wet.nunique() > 1]
    log(f'  湿り具合と上昇からの日数の圃場内 Spearman の中央値 {np.median(r):+.3f}({len(r)} 圃場)')
    med = E.groupby('i').decline.median()
    log(f'\n==== E-4: 圃場ごとの減少量の中央値({len(med)} 圃場) ====\n  5%点 {med.quantile(.05):.4f}・中央値 {med.median():.4f}・95%点 {med.quantile(.95):.4f}'
        f'(期待 0.0022〜0.0173)。多収 {med[d["y"][med.index] == 1].median():.4f}・低収 {med[d["y"][med.index] == 0].median():.4f}')
    return B, RS, WL


# ====================================================================== 図
def plots(S, M, B, WL):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False

    def style(ax):
        ax.grid(axis='y', color='#e6e4df', lw=.6)
        ax.set_axisbelow(True)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), height_ratios=[2, 1], sharex='col')
    for c, (kind, vals, xl) in enumerate([('common', COMMON, '共通のしきい値(右ほど厳しい)'), ('mult', MULT, '圃場平均の倍率(右ほど厳しい)')]):
        ax, x = axes[0, c], np.arange(len(vals))
        for s, col, dx in [('NP', C_NP, -.06), ('N', C_N, .06)]:
            q = S[(S.series == s) & (S.kind == kind)].reset_index(drop=True)
            ax.plot(x + dx, q.null_q95, color=col, lw=1, ls=':', label=f'{s} の置換の95%点')
            ax.plot(x + dx, q.auc, color=col, lw=2, label=f'{s} の AUC')
            sg = q.p < .05
            ax.scatter((x + dx)[sg], q.auc[sg], s=55, color=col, zorder=3)
            ax.scatter((x + dx)[~sg], q.auc[~sg], s=55, facecolor='white', edgecolor=col, linewidth=1.6, zorder=3)
        ax.axhline(.5, color=MUTED, lw=.8)
        ax.set_ylim(.40, .68)
        ax.set_ylabel('全体 AUC')
        style(ax)
        ax = axes[1, c]
        q = S[(S.series == 'N') & (S.kind == kind)]
        ax.bar(x, q.n_big_post, color='#8f8d88', width=.7, label='雨の直後の日')
        ax.bar(x, q.n_big_dry, bottom=q.n_big_post, color='#e34948', width=.7, label='乾いた日', edgecolor='white', linewidth=1)
        ax.set_xticks(x, [f'{v:g}'.replace('-', '−') for v in vals], fontsize=8.5, rotation=30 if kind == 'common' else 0)
        ax.set_xlabel(xl)
        ax.set_ylabel('N の大きな減少の日数')
        ax.legend(frameon=False, fontsize=9)
        style(ax)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=9, ncol=4, loc='upper center', bbox_to_anchor=(.5, .955))
    mt = M.set_index('set')
    fig.suptitle('段階56: しきい値を変えた longstretch1 の AUC(塗りつぶし = p < 0.05)。選択込みの p: '
                 f'N 21通り {mt.p_maxT["N の21通り"]:.3f}、NP 共通 {mt.p_maxT["NP の共通11通り"]:.3f}、NP 倍率 {mt.p_maxT["NP の倍率10通り"]:.3f}',
                 x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .945))
    fig.savefig(os.path.join(OUT, 'fig_threshold_sweep.png'), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.6, 1], sharey=True)
    ax = axes[0]
    for j, ((k, nm), col) in enumerate(zip(WL.items(), ['#1f8f84', '#2a78d6', '#8f8d88'])):
        q = B[B.factor == k]
        x = np.arange(4) + (j - 1) * .27
        ax.bar(x, q.frac_big, width=.25, color=col, label=nm)
        for a, f_, n in zip(x, q.frac_big, q.n_days):
            if n:
                ax.text(a, f_ + .01, f'{f_:.2f}\nn {n}', ha='center', fontsize=7.5, color=INK)
    ax.set_xticks(range(4), list(B[B.factor == 'wet']['class']))
    ax.set_xlabel('前日(b は2日前)の湿り具合')
    ax.set_ylabel('大きな減少の日の割合')
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    style(ax)
    ax = axes[1]
    q = B[B.factor == 'days_since_rise']
    ax.bar(range(len(q)), q.frac_big, width=.65, color='#1f8f84')
    for a, (f_, n) in enumerate(zip(q.frac_big, q.n_days)):
        ax.text(a, f_ + .01, f'{f_:.2f}\nn {n}', ha='center', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(q)), list(q['class']), fontsize=9)
    ax.set_xlabel('最後の上昇からの日数')
    style(ax)
    fig.suptitle('段階56: 雨の無い日の減少が「大きな減少」になる割合(n は日数、記述)', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_dry_day_factors.png'), dpi=150)
    plt.close(fig)


def part_main():
    t0 = datetime.datetime.now()
    log(f'\n######## --part main  {t0:%Y-%m-%d %H:%M}')
    d = s55.load()
    c = s55.classify(d)
    S, M = part_D(d, c)
    B, RS, WL = part_E(d, c)
    plots(S, M, B, WL)
    log(f'\n  完了 {datetime.datetime.now():%Y-%m-%d %H:%M}({(datetime.datetime.now() - t0).total_seconds():.0f} 秒)')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['trial', 'main'])
    {'trial': part_trial, 'main': part_main}[a_.parse_args().part]()
