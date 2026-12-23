"""段階57: 6時間単位の土壌水分で、longstretch1 と「平衡状態に移る速さ」を調べる(EXP-066、D-037、探索)。

すべて venv_rocket。v2 の1時間データは、この段階の特徴量だけに使う(主の入力は fixed 版の日単位、D-013)。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage57\\run_stage57.py --part trial
  ... --part A    6時間単位の NP の longstretch1(T0〜T7)
  ... --part B    夜の減少を排水とみなせるか(ラベルを使わない)。関門の判定を gate_decision.json に保存する
  ... --part C    関門を通った場合だけ。多収・低収の比較(C1〜C4)
"""
import argparse
import datetime
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage55'))
import run_stage55 as s55  # noqa: E402  longstretch(しきい値を外から渡す版)
import run_stage46 as s46  # noqa: E402  clr_fit・center(sys.path は段階52が通す)

s52, s50, s27 = s55.s52, s55.s50, s55.s27
O55 = os.path.join(ROCKET_DIR, 'outputs', 'stage55')
SOIL = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38', 'soil_physical.csv')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage57')
LOGF = os.path.join(OUT, 'run_log.txt')
GATE = os.path.join(OUT, 'gate_decision.json')
os.makedirs(OUT, exist_ok=True)

P, NB = 1000, 2000
D0 = -4                                              # 6時間の系列の最初の日
NBIN = (59 - D0 + 1) * 4                             # −4〜59日目の区間の数
W1 = (1 - D0) * 4                                    # 開花後1日目の最初の区間
TH1, TH3 = 0.001, 0.003
POST = 12                                            # 72時間
INK, MUTED = '#28251f', '#7a7770'
C_HI, C_LO = '#2a78d6', '#eb6834'
TSPEC = {'T0': '日単位の NP・圃場平均(基準)', 'T1': 'min(G, 0)・圃場平均(主)', 'T2': 'min(G, 0)・日単位の共通値', 'T3': 'min(H, 0)・圃場平均',
         'T4': 'min(H, 0)・共通', 'T5': 'min(G, 0)・日単位の NP と同じ日', 'T6': 'T1 の上昇 0.003 版', 'T7': 'T3 の上昇 0.003 版'}
CSPEC = {'C1': '最初の2夜の減少', 'C2': 'C1 の調整後の残差', 'C3': '落ち着くまでの時間', 'C4': '最初の2日の昼の減少'}


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def b0(day):
    """day 日目の 0〜6時の区間の番号。"""
    return (day - D0) * 4


# ====================================================================== データ
def load():
    meta, y, NP, R, D, TH, sp, Yp, ok_r, ok_d = s52.load()
    assert ok_r and ok_d
    post_day = s50.load(lambda *a, **k: None)[5]               # 日単位の「雨の直後の日」
    lab = pd.read_csv(s55.LABELED, encoding='utf-8-sig', usecols=['field_id', 'year', 'flower_date'])
    m = meta.merge(lab, on=['field_id', 'year'], how='left')
    fl = pd.to_datetime(m.flower_date)
    key = [(int(a), int(b)) for a, b in zip(m.field_id, m.year)]
    h = pd.read_csv(s55.HOURLY, encoding='utf-8-sig', usecols=['field_id', 'year', 'datetime', 'VWC', 'interpolated'])
    h = h.merge(m[['field_id', 'year']], on=['field_id', 'year'])
    h['datetime'] = pd.to_datetime(h.datetime)
    hg = {k: g.set_index('datetime') for k, g in h.groupby(['field_id', 'year'])}
    nh = (60 - D0 + 1) * 24
    H1, IP = np.full((120, nh), np.nan), np.zeros((120, nh), bool)
    for i, k in enumerate(key):
        q = hg[k].reindex(pd.date_range(fl[i] + pd.Timedelta(days=D0), periods=nh, freq='h'))
        H1[i] = q.VWC.values
        IP[i] = q.interpolated.eq(True).values
    w = pd.read_csv(s55.WEATHER, encoding='utf-8-sig', usecols=['field_id', 'year', 'date', 'APCPRA', 'GSR', 'TMP_mea'], parse_dates=['date'])
    w = w.merge(m[['field_id', 'year']], on=['field_id', 'year'])
    wg = {k: g.set_index('date') for k, g in w.groupby(['field_id', 'year'])}
    nd = 60 - D0 + 4                                            # 気象は −7〜59日目
    AP, GS, TM = (np.full((120, nd), np.nan) for _ in range(3))
    for i, k in enumerate(key):
        q = wg[k].reindex(pd.date_range(fl[i] + pd.Timedelta(days=D0 - 3), periods=nd))
        AP[i], GS[i], TM[i] = q.APCPRA.values, q.GSR.values, q.TMP_mea.values
    # 6時間の平均
    B = H1[:, :NBIN * 6].reshape(120, NBIN, 6)
    cnt = np.isfinite(B).sum(2)
    X0 = np.where(cnt >= 4, np.nansum(B, 2) / np.maximum(cnt, 1), np.nan)
    X = X0.copy()
    n_fill = 0
    for i in range(120):
        na = np.isnan(X0[i])
        u = 0
        while u < NBIN:
            if na[u]:
                v = u
                while v < NBIN and na[v]:
                    v += 1
                if u > 0 and v < NBIN and v - u <= 2:
                    X[i, u:v] = np.interp(np.arange(u, v), [u - 1, v], [X0[i, u - 1], X0[i, v]])
                    n_fill += v - u
                u = v
            else:
                u += 1
    G, H = np.full_like(X, np.nan), np.full_like(X, np.nan)
    G[:, 4:] = X[:, 4:] - X[:, :-4]
    H[:, 1:] = X[:, 1:] - X[:, :-1]
    s = pd.read_csv(SOIL, encoding='utf-8-sig').dropna(subset=['field_id'])
    assert not s.merge(m[['field_id', 'year']], on=['field_id', 'year']).duplicated(['field_id', 'year']).any()
    th30 = m.merge(s[['field_id', 'year', 'th30']], on=['field_id', 'year'], how='left').th30.values
    return dict(meta=meta, y=y, NP=NP, D=D, R=R, TH=TH, sp=sp, Yp=Yp, post_day=post_day, H1=H1, IP=IP, AP=AP, GS=GS, TM=TM,
                X0=X0, X=X, G=G, H=H, th30=th30, n_fill=n_fill, muni=meta.muniCd.values.astype(str), g=meta.muniyear.values.astype(str))


def wx(A, day):
    """気象の行列(−7日目から)から day 日目の値。"""
    return A[:, np.asarray(day) - (D0 - 3)]


def rises(d, thr):
    return np.nan_to_num(d['H'], nan=-1.0) > thr


def last_rise(up):
    """区間 u より前で最後に上昇した区間の番号(無ければ −1)。u 自身は含まない。"""
    L = np.full(up.shape, -1)
    for u in range(1, up.shape[1]):
        L[:, u] = np.where(up[:, u - 1], u - 1, L[:, u - 1])
    return L


def post_mask(up):
    L = last_rise(up)
    u = np.arange(up.shape[1])
    return (L >= 0) & (u - L <= POST) & ~up


# ====================================================================== AUC(段階56の行列計算を小数に広げたもの)
def fast_auc(v, y, sp, Yp, n_perm=P):
    from scipy.stats import rankdata
    Y = np.vstack([y[None, :], Yp[:n_perm]]).astype(float)
    out, nz = np.full((len(sp), len(Y)), np.nan), 0
    for q, (r, f_, tr, te) in enumerate(sp):
        med = np.nanmedian(v[tr])
        x = np.where(np.isnan(v), med, v)
        Yt, Ye = Y[:, tr], Y[:, te]
        z = (x[tr] - x[tr].mean()) / x[tr].std()
        yc = Yt - Yt.mean(1, keepdims=True)
        cor = (yc @ z) / len(tr) / Yt.std(1)
        n1 = Ye.sum(1)
        n0 = len(te) - n1
        ok = (n1 > 0) & (n0 > 0)
        a = np.full(len(Y), np.nan)
        a[ok] = ((Ye @ rankdata(x[te]))[ok] - n1[ok] * (n1[ok] + 1) / 2) / (n1[ok] * n0[ok])
        out[q] = np.where(cor > 0, a, 1 - a)
        k = np.flatnonzero((np.abs(cor) < 1e-3) & ok)            # 符号が数値計算で決まる組は sklearn で
        if len(k):
            nz += len(k)
            out[q, k] = s52.lr_task(v, tr, te, Y[k].astype(int))[0]
    return out, nz


def evaluate(F, ids, desc, d):
    y, sp, Yp, g = d['y'], d['sp'], d['Yp'], d['g']
    rows, NU, SC = [], {}, {}
    for k in ids:
        v = F[k]
        a, nz = fast_auc(v, y, sp, Yp)
        m = np.nanmean(a, 0)
        ob, null = float(m[0]), m[1:]
        r = s52.single_lr(v, y, sp, Yp, 0)
        assert abs(np.nanmean(r['auc'][:, 0]) - ob) < 1e-9, k
        SC[k], NU[k] = r['S'], (ob, null)
        p = s52.pval(null, ob)
        lo, hi = s52.wilson(p, P)
        dd = np.array([np.nanmean(v[(g == q) & (y == 1)]) - np.nanmean(v[(g == q) & (y == 0)]) for q in np.unique(g)
                       if 0 < y[g == q].sum() < (g == q).sum()])
        dd = dd[np.isfinite(dd)]
        rows.append({'id': k, 'desc': desc[k], 'auc': ob, 'null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': P, 'wilson_lo': lo,
                     'wilson_hi': hi, 'mean_hi': np.nanmean(v[y == 1]), 'mean_lo': np.nanmean(v[y == 0]),
                     'median_hi': np.nanmedian(v[y == 1]), 'median_lo': np.nanmedian(v[y == 0]), 'coef_mean': float(np.mean(r['coefs'])),
                     'groups_hi_smaller': int((dd < -1e-12).sum()), 'groups_hi_larger': int((dd > 1e-12).sum()),
                     'groups_equal': int((np.abs(dd) <= 1e-12).sum()), 'n_missing_hi': int(np.isnan(v[y == 1]).sum()),
                     'n_missing_lo': int(np.isnan(v[y == 0]).sum()), 'n_sklearn': nz})
    return pd.DataFrame(rows), NU, SC


def within_rho(a, b, g):
    ok = np.isfinite(a) & np.isfinite(b)
    q = pd.DataFrame({'a': a[ok], 'b': b[ok], 'g': g[ok]})
    c = q[['a', 'b']] - q.groupby('g')[['a', 'b']].transform('mean')
    return q.a.corr(q.b, 'spearman'), c.a.corr(c.b, 'spearman'), int(ok.sum())


# ====================================================================== T0〜T7
def features_T(d):
    G, H, NP = d['G'], d['H'], d['NP']
    p1, p3 = post_mask(rises(d, TH1)), post_mask(rises(d, TH3))
    pd_ = np.zeros_like(p1)
    pd_[:, W1:] = np.repeat(d['post_day'], 4, axis=1)

    def ser(Q, mask):
        return np.where(mask, np.minimum(np.nan_to_num(Q, nan=0.0), 0.0), 0.0)[:, W1:]
    S = {'T1': ser(G, p1), 'T3': ser(H, p1), 'T5': ser(G, pd_), 'T6': ser(G, p3), 'T7': ser(H, p3)}
    S['T2'], S['T4'] = S['T1'], S['T3']
    thr = {k: S[k].mean(1) for k in ('T1', 'T3', 'T5', 'T6', 'T7')}
    thr['T2'] = np.full(120, NP.mean())
    thr['T4'] = np.full(120, S['T4'].mean())
    F = {'T0': np.array([s55.longstretch(x, x.mean()) for x in NP], float)}
    for k in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']:
        F[k] = np.array([s55.longstretch(S[k][i], thr[k][i]) for i in range(120)]) / 4
    return F, S, thr, dict(p1=p1, p3=p3, pd=pd_)


# ====================================================================== 試運転
def part_trial():
    t0 = datetime.datetime.now()
    log(f'\n######## --part trial  {t0:%Y-%m-%d %H:%M}')
    log(f'  python {sys.version.split()[0]}、numpy {np.__version__}、pandas {pd.__version__}')
    d = load()
    F, S, thr, M = features_T(d)
    z = np.load(os.path.join(O55, 'runs', 'S02.npz'))
    a, nz = fast_auc(F['T0'], d['y'], d['sp'], d['Yp'])
    m = np.nanmean(a, 0)
    ok0 = np.array_equal(F['T0'], z['v']) and np.allclose(a, z['auc'], atol=1e-12, rtol=0, equal_nan=True)
    log(f'  T0: AUC {m[0]:.4f}・p {s52.pval(m[1:], m[0]):.4f}。特徴量と fold × ラベルの AUC が段階55の S02(sklearn)と一致 {ok0}(sklearn で計算した組 {nz})')
    full = np.isfinite(d['H1'][:, :NBIN * 6].reshape(120, -1, 24)).all(2)             # −4〜59日目
    ok2 = full[:, 1 - D0:] & full[:, -D0:-1]
    g4 = d['G'][:, W1:].reshape(120, 59, 4).mean(2)
    df = np.abs(g4 - d['D'])[ok2]
    r = np.corrcoef(g4[ok2], d['D'][ok2])[0, 1]
    log(f'  G の4区間平均と日単位の D: 24時間そろう {int(ok2.sum())} 日、相関 {r:.5f}、|差| の最大 {df.max():.5f}')
    na = np.isnan(d['X0'])
    iw, ib = na[:, b0(0):], na[:, :b0(0)]
    log(f'  6時間の区間の欠け(補間前): 窓の中(0〜59日目) {int(iw.sum())} 区間・{int(iw.any(1).sum())} 圃場(期待 4・2)、窓より前(−4〜−1日目) '
        f'{int(ib.sum())} 区間・{int(ib.any(1).sum())} 圃場(期待 68・7)')
    left = np.isnan(d['X'])
    log(f'  補間した区間 {d["n_fill"]}、残った欠け 窓の中 {int(left[:, b0(0):].sum())}・窓より前 {int(left[:, :b0(0)].sum())}。'
        f'1〜59日目で差が欠けて0にした区間: G {int(np.isnan(d["G"][:, W1:]).sum())}({np.isnan(d["G"][:, W1:]).sum() / 4:.2f} 日分)・H {int(np.isnan(d["H"][:, W1:]).sum())}')
    up = rises(d, TH1)
    ii, uu = np.nonzero(up[:, b0(0):])
    day = uu // 4
    rain = (d['AP'][ii, day - (D0 - 3)] >= 1) | (d['AP'][ii, day - 1 - (D0 - 3)] >= 1)
    log(f'  上昇した区間(0.001、0〜59日目) {len(ii)}(期待 4728)、当日か前日に 1 mm 以上の雨 {rain.mean():.1%}(期待 94.0%)')
    log(f'  1時間データの補間値の割合(120件・−4〜60日目): {d["IP"].sum() / np.isfinite(d["H1"]).sum():.1%}。年別: ' + '、'.join(
        f'{q} {d["IP"][d["meta"].year == q].sum() / np.isfinite(d["H1"][d["meta"].year == q]).sum():.1%}' for q in (2016, 2017, 2018)))
    ip = d['IP'].sum(1) / np.isfinite(d['H1']).sum(1)
    log(f'  補間値が3割以上の圃場 {int((ip >= .3).sum())}(多収 {int((ip[d["y"] == 1] >= .3).sum())}・低収 {int((ip[d["y"] == 0] >= .3).sum())})')
    log(f'  雨の直後の割合(1〜59日目): 0.001 {M["p1"][:, W1:].mean():.3f}、0.003 {M["p3"][:, W1:].mean():.3f}、日単位 {M["pd"][:, W1:].mean():.3f}')
    log(f'  θ30 がある圃場 {int(np.isfinite(d["th30"]).sum())}')
    r1 = s52.single_lr(F['T1'], d['y'], d['sp'], d['Yp'], 100)['auc']
    # 小数の特徴量での行列計算の確認(値は表示しない。A の結果は part A で見る)
    a1, _ = fast_auc(F['T1'], d['y'], d['sp'], d['Yp'], 100)
    log(f'  T1 での行列計算と sklearn(100 fold × 101 ラベル)の一致: {np.allclose(a1, r1, atol=1e-12, rtol=0, equal_nan=True)}')
    log(f'  [{(datetime.datetime.now() - t0).total_seconds():.0f} 秒]')


# ====================================================================== A
def part_A():
    log(f'\n######## --part A  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = load()
    F, S, thr, M = features_T(d)
    ids = list(TSPEC)
    R, NU, SC = evaluate(F, ids, TSPEC, d)
    R.to_csv(os.path.join(OUT, 'single_lr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== A: 1特徴 LR(置換1000回) ====')
    log(R.drop(columns=['desc', 'n_perm', 'n_missing_hi', 'n_missing_lo', 'median_hi', 'median_lo', 'n_sklearn']).round(4).to_string(index=False))
    q = R[R.id != 'T0']
    log(f'  比較の数 7(T0 を除く)、p < 0.05 は {int((q.p < .05).sum())} 個 {q[q.p < .05].id.tolist()}')
    Cs = {}
    for k in ids:
        Cs[k], N0 = s27.pair_sums(SC[k][None], d['meta'], d['sp'])
    boot, _ = s27.boot_diff(Cs, N0, d['meta'], NB)
    A = R.set_index('id').auc
    rows = []
    for a, b in [(k, 'T0') for k in ids[1:]] + [('T3', 'T1'), ('T5', 'T1')]:
        e = boot[a] - boot[b]
        ra, rw, _ = within_rho(F[a], F[b], d['g'])
        rows.append({'comparison': f'{a} − {b}', 'planned': b == 'T0', 'diff': A[a] - A[b], 'q025': e.quantile(.025), 'q975': e.quantile(.975),
                     'ci_contains_0': e.quantile(.025) <= 0 <= e.quantile(.975), 'rho_all': ra, 'rho_within': rw})
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(OUT, 'diff_vs_T0.csv'), index=False, encoding='utf-8-sig')
    log('\n==== A: AUC の差(市町村単位のブートストラップ2000回)と longstretch1 の Spearman ====')
    log(B.round(3).to_string(index=False))
    ks = ids[1:]
    null = np.max([NU[k][1] for k in ks], 0)
    best = max(ks, key=lambda k: NU[k][0])
    p = s52.pval(null, NU[best][0])
    lo, hi = s52.wilson(p, P)
    MT = pd.DataFrame([{'set': 'T1〜T7', 'best': best, 'max_auc': NU[best][0], 'null_max_q95': np.quantile(null, .95), 'p_maxT': p,
                        'wilson_lo': lo, 'wilson_hi': hi}])
    MT.to_csv(os.path.join(OUT, 'maxT.csv'), index=False, encoding='utf-8-sig')
    log('\n==== A: 選択込みの p(max-T) ====\n' + MT.round(4).to_string(index=False))
    ff = d['meta'][['field_id', 'year', 'muniCd', 'muniyear', 'y', 'flower_source']].copy()
    for k in ids:
        ff[k] = F[k]
    ff.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    plot_A(d, F, S, thr, M, R)


# ====================================================================== B
def nights_days(d):
    """夜(1〜58日目の夕方〜翌朝)と昼(1〜59日目)の減少の表。上昇のある・判定できない夜昼は usable = False。"""
    H1, X = d['H1'], d['X']
    up = rises(d, TH1)
    L = last_rise(up)
    bad = up | np.isnan(d['H'])
    mn, mx = d['R'].min(1), d['R'].max(1)

    def at(i, day, hour):
        k = (day - D0) * 24 + hour
        return H1[i, k - 1:k + 2].mean()                         # 1つでも欠ければ NaN
    rows = []
    for i in range(120):
        for t in range(1, 60):
            for kind in ('night', 'day'):
                if kind == 'night':
                    if t == 59:
                        continue
                    u, a, b = b0(t) + 3, at(i, t, 18), at(i, t + 1, 6)
                else:
                    u, a, b = b0(t) + 1, at(i, t, 6), at(i, t, 18)
                rows.append((i, kind, t, u, a, b, a - b, np.isfinite(a - b) and not bad[i, u - 1:u + 2].any(),
                             (u - L[i, u]) / 4 if L[i, u] >= 0 else np.nan, (a - mn[i]) / (mx[i] - mn[i])))
    E = pd.DataFrame(rows, columns=['i', 'kind', 't', 'u', 'th_start', 'th_end', 'decline', 'usable', 'days_since_rise', 'wet'])
    E.insert(0, 'field_id', d['meta'].field_id.values[E.i])
    E.insert(1, 'year', d['meta'].year.values[E.i])
    return E


def makkink(gsr, tmp):
    es = 0.6108 * np.exp(17.27 * tmp / (tmp + 237.3))
    dl = 4098 * es / (tmp + 237.3) ** 2
    return 0.61 * dl / (dl + 0.066) * gsr / 2.45 - 0.12


def field_rho(E, a, b, n=8):
    from scipy.stats import spearmanr
    o = {}
    for i, q in E.dropna(subset=[a, b]).groupby('i'):
        if len(q) >= n and q[a].nunique() > 1 and q[b].nunique() > 1:
            o[i] = spearmanr(q[a], q[b])[0]
    return pd.Series(o, dtype=float)


def boot_median(v, muni):
    """v: 圃場 i → 値。市町村を選び直した中央値の95%区間。"""
    c = muni[v.index.values]
    un = np.unique(c)
    gp = [v.values[c == q] for q in un]
    rng = np.random.default_rng(0)
    b = [np.median(np.concatenate([gp[j] for j in rng.integers(0, len(un), len(un))])) for _ in range(NB)]
    return np.quantile(b, .025), np.quantile(b, .975)


def part_B():
    log(f'\n######## --part B(ラベルを使わない)  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = load()
    E = nights_days(d)
    E['makkink'] = makkink(d['GS'][E.i, E.t - (D0 - 3)], d['TM'][E.i, E.t - (D0 - 3)])
    E['th30'] = d['th30'][E.i]
    U = E[E.usable]
    ni = U[U.kind == 'night'].copy()
    da = U[U.kind == 'day'].copy()
    nd = ni.set_index(['i', 't']).decline
    da['night_mean'] = [np.mean([nd.get((i, t - 1), np.nan), nd.get((i, t), np.nan)]) for i, t in zip(da.i, da.t)]
    da['et'] = da.decline - da.night_mean
    E['et'] = da.et.reindex(E.index)
    E.drop(columns=['i', 'u']).to_csv(os.path.join(OUT, 'night_day.csv'), index=False, encoding='utf-8-sig')
    for k, nm, q in [('night', '夜', ni), ('day', '昼', da)]:
        n = (E.kind == k).sum()
        log(f'  {nm}: 全 {n}、使える {len(q)}({q.i.nunique()} 圃場)、上昇からの日数が無い {int(q.days_since_rise.isna().sum())}。'
            f'減少の中央値 {q.decline.median():.5f}、減っていない(≤ 0)割合 {(q.decline <= 0).mean():.3f}')
    log(f'  前後の夜がそろう昼 {int(da.et.notna().sum())}')
    out, V = [], {}

    def rec(k, nm, v, ok_f, side, frac):
        lo, hi = boot_median(v, d['muni'])
        f = float((v < 0).mean() if side < 0 else (v > 0).mean())
        ok = bool((hi < 0 if side < 0 else lo > 0) and (not frac or f >= 2 / 3))
        V[k] = v
        out.append({'id': k, 'quantity': nm, 'n_fields': len(v), 'median': v.median(), 'q025': lo, 'q975': hi, 'frac_expected_sign': f,
                    'verdict': ('合格' if ok else '不合格') if ok_f else '判定できない'})
    rec('B1', '夜の減少 × 最後の上昇からの日数(圃場内 Spearman)', field_rho(ni, 'decline', 'days_since_rise'), True, -1, True)
    rec('B2', '昼の減少 − 前後の夜 × Makkink(圃場内 Spearman)', field_rho(da, 'et', 'makkink'), True, 1, False)
    q = ni.dropna(subset=['th30'])
    r = {}
    for i, z in q.groupby('i'):
        a, b = z[z.th_start > z.th30].decline, z[z.th_start <= z.th30].decline
        if len(a) >= 3 and len(b) >= 3:
            r[i] = a.median() - b.median()
    r = pd.Series(r, dtype=float)
    rec('B3', '夜の減少、θ30 より高い夜 − 低い夜(中央値の差)', r, len(r) >= 20, 1, True)
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(OUT, 'gate_B.csv'), index=False, encoding='utf-8-sig')
    log('\n==== B1〜B3 ====\n' + R.round(5).to_string(index=False))
    hs = q.groupby('i').apply(lambda z: (z.th_start > z.th30).mean())
    log(f'  θ30 がある圃場で、すべての夜が θ30 より高い {int((hs == 1).sum())}・低い {int((hs == 0).sum())}、混ざる {int(((hs > 0) & (hs < 1)).sum())} 圃場')
    b4 = []
    for nm, z in [('夜', ni), ('昼', da)]:
        for c, cn in [('wet', '始まりの湿り具合'), ('days_since_rise', '最後の上昇からの日数')]:
            v = field_rho(z, 'decline', c)
            lo, hi = boot_median(v, d['muni'])
            b4.append({'part': nm, 'factor': cn, 'n_fields': len(v), 'median': v.median(), 'q025': lo, 'q975': hi, 'frac_pos': (v > 0).mean()})
    B4 = pd.DataFrame(b4)
    B4.to_csv(os.path.join(OUT, 'B4.csv'), index=False, encoding='utf-8-sig')
    log('\n==== B4(記述) ====\n' + B4.round(3).to_string(index=False))
    vd = R.set_index('id').verdict
    if vd.B1 == '合格' and vd.B3 == '合格':
        go, word = True, '主に排水を反映すると考えられる指標'
    elif vd.B1 == '合格' and vd.B3 == '判定できない':
        go, word = True, '排水を反映する可能性がある'
    else:
        go, word = False, ''
    json.dump({'B1': vd.B1, 'B2': vd.B2, 'B3': vd.B3, 'go_C': go, 'wording': word, 'time': f'{datetime.datetime.now():%Y-%m-%d %H:%M}'},
              open(GATE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'\n  関門の判定: C に{"進む(" + word + ")" if go else "進まない"}')
    # 上昇からの夜ごと
    ni['k'] = np.floor(ni.days_since_rise)
    da['k'] = np.floor(da.days_since_rise)
    DK = []
    for nm, z in [('夜', ni), ('昼', da)]:
        for k in range(8):
            v = z[z.k == k].groupby('i').decline.mean()
            if len(v) >= 5:
                lo, hi = boot_median(v, d['muni'])
                DK.append({'part': nm, 'k': k, 'n_obs': int((z.k == k).sum()), 'n_fields': len(v), 'mean': z[z.k == k].decline.mean(),
                           'field_median': v.median(), 'q025': lo, 'q975': hi})
    DK = pd.DataFrame(DK)
    DK.to_csv(os.path.join(OUT, 'night_decay.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 上昇からの日数(切り捨て)ごとの減少 ====\n' + DK.round(5).to_string(index=False))
    plot_B(V, R, DK)


# ====================================================================== C
def part_C():
    gate = json.load(open(GATE, encoding='utf-8')) if os.path.exists(GATE) else {}
    log(f'\n######## --part C  {datetime.datetime.now():%Y-%m-%d %H:%M}  関門: {gate}')
    if not gate.get('go_C'):
        log('  関門を通っていないので、C は行わない')
        return
    d = load()
    X, G, y = d['X'], d['G'], d['y']
    up = rises(d, TH1)
    L = last_rise(up)
    E = nights_days(d)
    U = E[E.usable]
    nt = U[U.kind == 'night'].set_index(['i', 't']).decline
    dy = U[U.kind == 'day'].set_index(['i', 't']).decline
    mn, mx = d['R'].min(1), d['R'].max(1)
    wet5 = d['AP'] >= 5
    usual = np.full(120, np.nan)
    for i in range(120):
        v = [-G[i, u] for u in range(W1, NBIN) if L[i, u] >= 0 and u - L[i, u] > 16 and not up[i, u] and np.isfinite(G[i, u])
             and not wet5[i, (u // 4 + D0) - 3 - (D0 - 3):(u // 4 + D0) - (D0 - 3) + 1].any()]
        if len(v) >= 8:
            usual[i] = np.median(v)
    n_le0 = int((usual <= 0).sum())
    usual = np.where(usual <= 0, np.nan, usual)
    rows = []
    for i in range(120):
        us = np.flatnonzero(up[i])
        if not len(us):
            continue
        for e in np.split(us, np.flatnonzero(np.diff(us) > 2) + 1):
            a, b = e[0], e[-1]
            seg = X[i, a:min(b + 3, NBIN)]
            pk = a + int(np.nanargmax(seg))
            day = pk // 4 + D0
            if not 1 <= day <= 57:
                continue
            nx = us[us > b]
            nx = int(nx[0]) if len(nx) else NBIN
            # ピークの区間より後に始まる最初の2夜(18〜24時の区間)・2日(6〜12時の区間)
            tn = [t for t in range(day, day + 4) if b0(t) + 3 > pk][:2]
            td = [t for t in range(day, day + 4) if b0(t) + 1 > pk][:2]
            nv = [nt.get((i, t), np.nan) for t in tn if b0(t) + 4 < nx]
            dv = [dy.get((i, t), np.nan) for t in td if b0(t) + 2 < nx]
            nv, dv = [q for q in nv if np.isfinite(q)], [q for q in dv if np.isfinite(q)]
            base = X[i, a - 1]
            r = {'i': i, 'u_start': a, 'u_end': b, 'u_peak': pk, 'peak_day': day, 'theta_base': base, 'theta_peak': X[i, pk],
                 'rise': X[i, pk] - base, 'wet_before': (base - mn[i]) / (mx[i] - mn[i]), 'bins_to_next': nx - pk, 'n_nights': len(nv), 'n_days': len(dv),
                 'night2': np.mean(nv) if nv else np.nan, 'day2': np.mean(dv) if dv else np.nan, 'settle_h': np.nan, 'not_settled': np.nan}
            if pk + 20 <= nx and pk + 20 < NBIN and np.isfinite(usual[i]):
                q = np.nan_to_num(-G[i, pk:pk + 21], nan=np.inf) <= 1.5 * usual[i]
                s = next((k for k in range(4, 18) if q[k:k + 4].all()), None)
                r['settle_h'], r['not_settled'] = (120.0, 1.0) if s is None else (s * 6.0, 0.0)
            rows.append(r)
    V = pd.DataFrame(rows)
    ok = V[['night2', 'rise', 'wet_before']].notna().all(axis=1)
    A = np.column_stack([np.ones(ok.sum()), V.rise[ok], V.wet_before[ok]])
    be = np.linalg.lstsq(A, V.night2[ok].values, rcond=None)[0]
    V.loc[ok, 'night2_resid'] = V.night2[ok].values - A @ be
    g = V.groupby('i')
    F = {'C1': g.night2.median(), 'C2': g.night2_resid.mean(), 'C3': g.settle_h.median(), 'C4': g.day2.median()}
    F = {k: v.reindex(range(120)).values.astype(float) for k, v in F.items()}
    V.insert(0, 'field_id', d['meta'].field_id.values[V.i])
    V.insert(1, 'year', d['meta'].year.values[V.i])
    V.insert(2, 'y', y[V.i])
    V.drop(columns='i').to_csv(os.path.join(OUT, 'events.csv'), index=False, encoding='utf-8-sig')
    log(f'  イベント {len(V)}(多収 {int((V.y == 1).sum())}・低収 {int((V.y == 0).sum())})。使える夜があるもの {int(V.night2.notna().sum())}、昼 {int(V.day2.notna().sum())}、'
        f'C3 に使えるもの {int(V.settle_h.notna().sum())}(多収 {int(V.settle_h[V.y == 1].notna().sum())}・低収 {int(V.settle_h[V.y == 0].notna().sum())})')
    log(f'  C2 の回帰: 切片 {be[0]:.5f}、上昇量 {be[1]:.4f}、直前の湿り具合 {be[2]:.5f}')
    log(f'  普段の減り方: 欠け {int(np.isnan(usual).sum())} 圃場(うち0以下 {n_le0})。120時間以内に落ち着かないイベントの割合: 多収 '
        f'{V.not_settled[V.y == 1].mean():.3f}・低収 {V.not_settled[V.y == 0].mean():.3f}')
    miss = {k: int(np.isnan(v).sum()) for k, v in F.items()}
    ids = [k for k in F if miss[k] <= 20]
    log(f'  欠けた圃場: {miss} → 検定する量 {ids}')
    R, NU, SC = evaluate(F, ids, CSPEC, d)
    for k in F:
        if k not in ids:
            v = F[k]
            R = pd.concat([R, pd.DataFrame([{'id': k, 'desc': CSPEC[k] + '(欠けが多く記述だけ)', 'mean_hi': np.nanmean(v[y == 1]), 'mean_lo': np.nanmean(v[y == 0]),
                                             'median_hi': np.nanmedian(v[y == 1]), 'median_lo': np.nanmedian(v[y == 0]),
                                             'n_missing_hi': int(np.isnan(v[y == 1]).sum()), 'n_missing_lo': int(np.isnan(v[y == 0]).sum())}])], ignore_index=True)
    log('\n==== C: 1特徴 LR(置換1000回) ====\n' + R.drop(columns=['desc', 'n_perm']).round(5).to_string(index=False))
    log(f'  比較の数 {len(ids)}、p < 0.05 は {int((R.p < .05).sum())} 個 {R[R.p < .05].id.tolist()}')
    p0 = os.path.join(OUT, 'single_lr.csv')
    T = pd.read_csv(p0, encoding='utf-8-sig')
    pd.concat([T[~T.id.str.startswith('C')], R], ignore_index=True).to_csv(p0, index=False, encoding='utf-8-sig')
    ff = pd.read_csv(os.path.join(OUT, 'field_features.csv'), encoding='utf-8-sig')
    for k in F:
        ff[k] = F[k]
    ff['usual_decline'] = usual
    ff.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    t0 = ff.T0.values.astype(float)
    rm = V[V.night2.notna()].groupby('i').rise.median().reindex(range(120)).values
    CR = pd.DataFrame([dict(zip(['a', 'b', 'rho_all', 'rho_within', 'n'], (k, nm) + within_rho(F[k], u, d['g'])))
                       for k, nm, u in [(k, 'T0', t0) for k in F] + [('C1', '上昇量のイベント中央値', rm), ('C1', 'C4', F['C4']), ('C3', '普段の減り方', usual)]])
    CR.to_csv(os.path.join(OUT, 'corr_C.csv'), index=False, encoding='utf-8-sig')
    log('\n==== C: Spearman ====\n' + CR.round(3).to_string(index=False))
    m = np.isfinite(F['C1'])
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage53'))
    import run_stage53 as s53
    CL, sdw = s53.clr_models(y[m], d['g'][m], pd.DataFrame({'T0': t0[m], 'C1': F['C1'][m]}),
                             [('T0 のみ', ['T0']), ('C1 のみ', ['C1']), ('T0 + C1', ['T0', 'C1'])])
    CL.to_csv(os.path.join(OUT, 'clr.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== C: CLR({int(m.sum())} 件、層の中で標準化、記述) ====\n' + CL.round(4).to_string(index=False))
    plot_C(F, R, y)


# ====================================================================== 図
def mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def style(ax, axis='y'):
    ax.grid(axis=axis, color='#e6e4df', lw=.6)
    ax.set_axisbelow(True)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)


def save(fig, nm):
    fig.savefig(os.path.join(OUT, nm), dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_A(d, F, S, thr, M, R):
    plt = mpl()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    yy = np.arange(len(R))
    sig = R.p < .05
    ax.hlines(yy, .5, R.auc, color='#d9d7d1', lw=1.5)
    ax.scatter(R.auc[sig], yy[sig], s=60, color=C_HI, zorder=3, label='全体 AUC(p < 0.05)')
    ax.scatter(R.auc[~sig], yy[~sig], s=60, facecolor='white', edgecolor=C_HI, linewidth=1.6, zorder=3, label='全体 AUC(p ≥ 0.05)')
    ax.scatter(R.null_q95, yy, marker='|', s=160, color=INK, zorder=2, label='置換の95%点')
    ax.axvline(.5, color=MUTED, lw=.8)
    x1 = max(R.auc.max(), R.null_q95.max()) + .02
    for q, r in zip(yy, R.itertuples()):
        ax.text(x1, q, f'{r.auc:.3f}(p {r.p:.3f})', va='center', fontsize=9, color=INK)
    ax.set_xlim(min(.45, R.auc.min() - .02), x1 + .06)
    ax.set_yticks(yy, [f'{r.id}  {r.desc}' for r in R.itertuples()], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('全体 AUC(1特徴 LR、置換1000回)')
    style(ax, 'x')
    ax.legend(frameon=False, fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(.4, 1.12))
    fig.suptitle('段階57: 6時間単位の longstretch1 の AUC', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_auc.png')

    fig, axes = plt.subplots(3, 2, figsize=(14, 7.5), sharex=True, height_ratios=[1.5, 1.2, 1.2])
    x = 1 + np.arange(236) / 4 + .125
    for c, (fid, nm, col) in enumerate([(269, '多収', C_HI), (272, '低収', C_LO)]):
        i = int(np.flatnonzero((d['meta'].field_id.values == fid) & (d['meta'].year.values == 2016))[0])
        pm = M['p1'][i, W1:]
        b = (S['T1'][i][:-1] - thr['T1'][i] > 0).astype(int)
        sp = max(s50.aeon_spans(b), key=lambda q: q['stretch'])
        a0, a1 = x[min(sp['ones'])] - .125, x[max(sp['ones'])] + .125
        for r_ in range(3):
            ax = axes[r_, c]
            ax.axvspan(a0, a1, color='#1f8f84', alpha=.15, lw=0)
            style(ax)
        ax = axes[0, c]
        ax.plot(x, d['X'][i, W1:], color=col, lw=1.6)
        u = rises(d, TH1)[i, W1:]
        ax.scatter(x[u], d['X'][i, W1:][u], s=14, color=INK, marker='^', zorder=3, label='上昇した区間')
        ax.set_title(f'圃場{fid}(2016年、{nm})  T1 の longstretch1 = {F["T1"][i]:.2f}日、日単位 T0 = {F["T0"][i]:.0f}日', fontsize=10, loc='left', color=INK)
        ax.set_ylabel('θ(6時間平均)')
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + .16 * (hi - lo))
        ax.legend(frameon=False, fontsize=8.5, loc='upper center')
        ax = axes[1, c]
        ax.bar(x, np.nan_to_num(d['G'][i, W1:]), width=.25, color=np.where(pm, '#c9a227', '#c4c2bb'))
        ax.axhline(0, color=MUTED, lw=.6)
        ax.set_ylabel('G(24時間前との差)')
        ax = axes[2, c]
        ax.bar(x, S['T1'][i], width=.25, color='#8f8d88')
        ax.axhline(thr['T1'][i], color='#e34948', ls='--', lw=1.2)
        ax.set_ylabel('雨の直後の減少 min(G, 0)')
        ax.set_xlabel('開花後の日数')
        ax.set_xticks([1, 7, 14, 21, 28, 35, 42, 49, 56, 60])
    for r_ in (1, 2):
        lo = min(axes[r_, 0].get_ylim()[0], axes[r_, 1].get_ylim()[0])
        hi = max(axes[r_, 0].get_ylim()[1], axes[r_, 1].get_ylim()[1])
        for c in (0, 1):
            axes[r_, c].set_ylim(lo, hi)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='#1f8f84', alpha=.15, label='longstretch1 の区間(T1)'), Patch(color='#c9a227', label='雨の直後(72時間以内)の G'),
                        Patch(color='#c4c2bb', label='それ以外の G'), plt.Line2D([], [], color='#e34948', ls='--', label='しきい値(圃場平均)')],
               loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.suptitle('段階57: 6時間単位の θ と、雨の直後の減少', x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, .035, 1, 1))
    save(fig, 'fig_example.png')


def plot_B(V, R, DK):
    plt = mpl()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, k, yl in zip(axes, ['B1', 'B2', 'B3'], ['圃場内 Spearman', '圃場内 Spearman', '夜の減少の差(高い − 低い)']):
        r = R.set_index('id').loc[k]
        v = V[k].values
        ax.scatter(rng.uniform(-.18, .18, len(v)), v, s=16, color='#1f8f84', alpha=.6, edgecolor='white', linewidth=.4)
        ax.errorbar([.35], [r['median']], yerr=[[r['median'] - r.q025], [r.q975 - r['median']]], fmt='o', color=INK, capsize=4, lw=1.6)
        ax.axhline(0, color=MUTED, lw=.9)
        ax.set_xlim(-.4, .6)
        ax.set_xticks([0, .35], ['圃場', '中央値\n(95%区間)'], fontsize=9)
        ax.set_ylabel(yl)
        t = {'B1': '夜の減少 × 上昇からの日数', 'B2': '昼 − 前後の夜 × Makkink', 'B3': 'θ30 より高い夜 − 低い夜'}[k]
        ax.set_title(f'{k} {r.verdict}: {t}\n{len(v)} 圃場、期待の向き {r.frac_expected_sign:.0%}', fontsize=10, loc='left', color=INK)
        style(ax)
    fig.suptitle('段階57: 夜の減少を排水とみなせるかの確認(ラベルは使わない)', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_gate_B.png')
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for nm, col, dx in [('夜', '#2b3a67', -.05), ('昼', '#c9a227', .05)]:
        q = DK[DK.part == nm]
        ax.errorbar(q.k + dx, q.field_median, yerr=[q.field_median - q.q025, q.q975 - q.field_median], color=col, marker='o', lw=2, capsize=3,
                    label=f'{nm}の減少')
        for a, n in zip(q.k, q.n_fields):
            ax.annotate(f'{n}', (a, 0), xytext=(0, -26 if nm == '夜' else -37), textcoords='offset points', ha='center', fontsize=8, color=col,
                        xycoords=('data', 'axes fraction'))
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(range(8), [f'{k}〜{k + 1}日' for k in range(8)])
    ax.set_xlabel('最後の上昇からの日数(下の数字は圃場の数、上段 夜・下段 昼)', labelpad=26)
    ax.set_ylabel('12時間の減少(圃場の平均の中央値)')
    style(ax)
    ax.legend(frameon=False)
    fig.suptitle('段階57: 雨の後の、夜と昼の減少(縦線は市町村単位の95%区間)', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_night_decay.png')


def plot_C(F, R, y):
    plt = mpl()
    rng = np.random.default_rng(0)
    q = R.set_index('id')
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4))
    for ax, k in zip(axes, F):
        for x0, c, col in [(0, 1, C_HI), (1, 0, C_LO)]:
            v = F[k][y == c]
            v = v[np.isfinite(v)]
            ax.boxplot([v], positions=[x0], widths=.5, showfliers=False, medianprops=dict(color=INK), boxprops=dict(color=MUTED),
                       whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(x0 + rng.uniform(-.16, .16, len(v)), v, s=14, color=col, alpha=.8, edgecolor='white', linewidth=.4, zorder=3)
        ax.set_xticks([0, 1], ['多収', '低収'])
        a = q.loc[k]
        ax.set_title(f'{k} {CSPEC[k]}\n' + (f'AUC {a.auc:.3f}、p {a.p:.3f}' if np.isfinite(a.auc) else '記述だけ'), fontsize=10, loc='left', color=INK)
        ax.set_ylabel('時間' if k == 'C3' else 'θ の減少')
        style(ax)
    fig.suptitle('段階57: 雨の後の減少の多収・低収の比較(点は圃場)', x=.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig_C.png')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['trial', 'A', 'B', 'C'])
    {'trial': part_trial, 'A': part_A, 'B': part_B, 'C': part_C}[a_.parse_args().part]()
