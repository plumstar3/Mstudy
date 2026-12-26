"""段階59: longstretch1 の最長の期間は「湿ったままの停滞」か(過湿停滞日数の確認、EXP-068、D-039、探索)。

すべて venv_rocket。開花日は v2(D-038)、入力は data/processed/stage58/、分割と置換ラベルは stage43/。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage59\\run_stage59.py --part trial   longstretch1・W1 の行・θ の確認
  ... --part main    A(試算の再現)→ B(圃場・センサー)→ C(時期)→ D(雨の型)と図
"""
import argparse
import datetime
import os
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage57'))
import run_stage57 as s57  # noqa: E402  fast_auc・within_rho(load は旧の開花日を読むので使わない)
from src.evaluation import permute_within  # noqa: E402

s52, s50 = s57.s52, s57.s50
PROC = os.path.join(ROCKET_DIR, 'data', 'processed')
D43, D58 = os.path.join(PROC, 'stage43'), os.path.join(PROC, 'stage58')
LABELED = os.path.join(PROC, 'field_year_labeled_v2.csv')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage59')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)
T, P, WET = 59, 1000, 5.0
CRIT = ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'th30']
CNAME = {'W1': '上昇の3日後(主)', 'W2': '上昇の2日後', 'W3': '中央値', 'W4': '平均', 'W5': '最小 + 30%', 'W6': '最小 + 40%', 'W7': '最小 + 50%', 'th30': 'θ30'}
BIG3 = [385, 428, 443]
# 指示書の期待値: 湿 多収・低収・p、乾 多収・低収・p、過湿停滞 AUC・p、乾燥停滞 AUC・p
EXP = {'W1': (3.48, 5.54, .010, 9.48, 9.64, .811, .582, .051, .465, .675), 'W2': (2.79, 4.44, .024, 10.16, 10.75, .474, .544, .201, .523, .334),
       'W3': (2.89, 4.81, .007, 10.07, 10.37, .691, .558, .126, .507, .448), 'W4': (3.03, 4.49, .064, 9.92, 10.70, .313, .551, .166, .540, .209),
       'W5': (4.69, 6.36, .041, 8.26, 8.83, .529, .553, .158, .545, .151), 'W6': (3.84, 5.07, .128, 9.12, 10.12, .236, .502, .452, .539, .182),
       'W7': (2.79, 3.98, .127, 10.16, 11.20, .227, .533, .256, .559, .090)}
INK, MUTED, C_HI, C_LO = '#28251f', '#7a7770', '#2a78d6', '#eb6834'
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding='utf-8-sig')


# ====================================================================== データ
def load():
    m = pd.read_csv(os.path.join(D58, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m0 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert m[['field_id', 'year', 'y']].equals(m0[['field_id', 'year', 'y']])
    lab = pd.read_csv(LABELED, encoding='utf-8-sig')[['field_id', 'year', 'flower_date', 'label_muniyear_median']]
    q = m[['field_id', 'year', 'y', 'flower_date']].merge(lab, on=['field_id', 'year'], how='left', suffixes=('', '_l'))
    assert (q.flower_date == q.flower_date_l).all() and (q.label_muniyear_median == q.y).all()
    NP, D = np.load(os.path.join(D58, 'X_NP.npy')), np.load(os.path.join(D58, 'X_D.npy'))
    z = np.load(os.path.join(D43, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~t), np.flatnonzero(t)) for r, f, t in zip(z['repeat'], z['fold'], z['test_mask'])]
    Yp = np.load(os.path.join(D43, 'perms.npy')).astype(int)
    fl = pd.to_datetime(m.flower_date)
    ts = pd.read_csv(os.path.join(PROC, 'soilmoisture_timeseries_fixed.csv'), encoding='utf-8-sig', parse_dates=['date'])
    ser = {k: g.set_index('date').VWC for k, g in ts[ts.field_id != 515].groupby(['field_id', 'year'])}
    TH = np.array([ser[(a, b)].reindex(pd.date_range(f, periods=T + 1)).values for a, b, f in zip(m.field_id, m.year, fl)])
    w = pd.read_csv(os.path.join(PROC, 'weather_field_year.csv'), encoding='utf-8-sig', usecols=['field_id', 'year', 'date', 'APCPRA'],
                    parse_dates=['date'])
    wg = {k: g.set_index('date').APCPRA for k, g in w.merge(m[['field_id', 'year']]).groupby(['field_id', 'year'])}
    AP = np.array([wg[(a, b)].reindex(pd.date_range(f - pd.Timedelta(days=2), periods=T + 2)).values
                   for a, b, f in zip(m.field_id, m.year, fl)])               # t = −2 〜 58
    AP = np.c_[AP, [wg[(a, b)].get(f + pd.Timedelta(days=T), np.nan) for a, b, f in zip(m.field_id, m.year, fl)]]   # 〜 59
    assert np.isfinite(TH).all() and np.isfinite(AP).all()
    s = pd.read_csv(os.path.join(PROC, 'stage38', 'soil_physical.csv'), encoding='utf-8-sig').dropna(subset=['field_id'])
    th30 = m[['field_id', 'year']].merge(s[['field_id', 'year', 'th30']], on=['field_id', 'year'], how='left').th30.values
    assert len(th30) == 120
    return dict(m=m, y=m.y.values.astype(int), g=m.muniyear.values.astype(str), NP=NP, D=D, TH=TH, AP=AP, sp=sp, Yp=Yp, th30=th30, fl=fl)


def run_max(b):
    return s50.longest_plain(b.astype(int))


def after_rise(th, d, k):
    """上昇(1日目以降)の翌日から k 日続けて上昇が無いときの k 日目の θ の中央値と回数。th は1〜59日目。"""
    v = [th[t + k] for t in range(T - k) if d[t] > 0 and (d[t + 1:t + k + 1] <= 0).all()]
    return (np.median(v) if v else np.nan), len(v)


def features(d):
    NP, D, X = d['NP'], d['D'], d['TH'][:, 1:]
    calm = NP > NP.mean(1, keepdims=True)                         # 大きな減少が無い日(値 − 平均 > 0)
    ls, PER = np.zeros(120), np.zeros((120, T), bool)
    for i in range(120):
        b = s50.binary_mean(NP[i])
        assert np.array_equal(b.astype(bool), calm[i, :-1])
        sp_ = s50.aeon_spans(b)
        k = int(np.argmax([s['stretch'] for s in sp_]))
        ls[i] = sp_[k]['stretch']
        PER[i, sp_[k]['ones']] = True
    lo, hi = X.min(1), X.max(1)
    a3, a2 = [after_rise(X[i], D[i], 3) for i in range(120)], [after_rise(X[i], D[i], 2) for i in range(120)]
    C = {'W1': np.array([a[0] for a in a3]), 'W2': np.array([a[0] for a in a2]), 'W3': np.median(X, 1), 'W4': X.mean(1),
         **{f'W{j}': lo + r * (hi - lo) for j, r in ((5, .3), (6, .4), (7, .5))}, 'th30': d['th30']}
    F = pd.DataFrame({'field_id': d['m'].field_id, 'year': d['m'].year, 'muniyear': d['g'], 'y': d['y'], 'longstretch1': ls, 'period_len': PER.sum(1).astype(float),
                      'period_start': PER.argmax(1) + 1, 'n_events_W1': [a[1] for a in a3], 'n_events_W2': [a[1] for a in a2]})
    WM = {}
    for c in CRIT:
        wet = X > C[c][:, None]
        na = np.isnan(C[c])
        WM[c] = wet
        for nm, v in (('crit', C[c]), ('wet', (PER & wet).sum(1)), ('dry', (PER & ~wet).sum(1)), ('wet59', wet.sum(1)),
                      ('wetstag', [run_max(q) for q in wet & calm]), ('drystag', [run_max(q) for q in ~wet & calm])):
            F[f'{nm}_{c}'] = np.where(na, np.nan, np.asarray(v, float))
    return F, PER, calm, WM


# ====================================================================== 検定
def center(v, g):
    return v - pd.Series(v).groupby(g).transform('mean').values


def diff_test(v, d, sel=None, Yp=None):
    """層の中で中心化した値の、多収の平均 − 低収の平均。両側の p。"""
    sel = np.ones(120, bool) if sel is None else sel
    y, g, c = d['y'][sel], d['g'][sel], center(np.asarray(v, float)[sel], d['g'][sel])
    if Yp is None:
        Yp = d['Yp'] if sel.all() else np.array([permute_within(y, g, np.random.default_rng([0, i])) for i in range(P)])
    Yp = Yp.astype(float)
    n1 = y.sum()
    assert (Yp.sum(1) == n1).all()

    def st(Y):
        return (Y @ c) / n1 - ((1 - Y) @ c) / (len(y) - n1)
    ob = float(st(y.astype(float)[None])[0])
    nu = st(Yp)
    p = (1 + np.sum(np.abs(nu) >= abs(ob) - 1e-12)) / (1 + len(nu))
    raw = np.asarray(v, float)[sel]
    return {'n': int(sel.sum()), 'mean_hi': raw[y == 1].mean(), 'mean_lo': raw[y == 0].mean(), 'diff_within': ob, 'p': p}


def auc_test(v, d):
    v = np.asarray(v, float)
    a, _ = s57.fast_auc(v, d['y'], d['sp'], d['Yp'])
    a = np.nanmean(a, 0)
    r = s52.single_lr(v, d['y'], d['sp'], d['Yp'], 0)
    assert abs(np.nanmean(r['auc'][:, 0]) - a[0]) < 1e-9
    return {'auc': a[0], 'null_q95': np.quantile(a[1:], .95), 'p': s52.pval(a[1:], a[0]), 'mean_hi': np.nanmean(v[d['y'] == 1]),
            'mean_lo': np.nanmean(v[d['y'] == 0]), 'coef': float(np.mean(r['coefs'])), 'n_missing': int(np.isnan(v).sum())}


def crit_row(F, d, c):
    sel = F[f'wet_{c}'].notna().values
    w, r = diff_test(F[f'wet_{c}'], d, sel), diff_test(F[f'dry_{c}'], d, sel)
    a, b = auc_test(F[f'wetstag_{c}'], d), auc_test(F[f'drystag_{c}'], d)
    L = diff_test(F.period_len, d, sel)
    comp = {'criterion': c, 'name': CNAME[c], 'n': w['n'], 'wet_hi': w['mean_hi'], 'wet_lo': w['mean_lo'], 'wet_diff_within': w['diff_within'], 'wet_p': w['p'],
            'dry_hi': r['mean_hi'], 'dry_lo': r['mean_lo'], 'dry_diff_within': r['diff_within'], 'dry_p': r['p'],
            'wet_share_raw': (w['mean_lo'] - w['mean_hi']) / (L['mean_lo'] - L['mean_hi']), 'wet_share_within': w['diff_within'] / L['diff_within'],
            'wet59_hi': F[f'wet59_{c}'][d['y'] == 1].mean(), 'wet59_lo': F[f'wet59_{c}'][d['y'] == 0].mean()}
    lr = [{'criterion': c, 'quantity': q, **x} for q, x in (('過湿停滞日数', a), ('乾燥停滞日数', b))]
    bad = []
    if c in EXP:
        e = EXP[c]
        got = (w['mean_hi'], w['mean_lo'], w['p'], r['mean_hi'], r['mean_lo'], r['p'], a['auc'], a['p'], b['auc'], b['p'])
        tol = (.01, .01, .002, .01, .01, .002, .002, .002, .002, .002)
        nm = ('湿 多収', '湿 低収', '湿 p', '乾 多収', '乾 低収', '乾 p', '過湿 AUC', '過湿 p', '乾燥 AUC', '乾燥 p')
        bad = [(c, n_, x, round(float(k), 4)) for n_, x, k, t in zip(nm, e, got, tol) if abs(x - k) > t + 1e-9]
    return comp, lr, bad


def base_rows(F, d):
    """期間の長さと longstretch1(期待値あり)。"""
    L, S, A = diff_test(F.period_len, d), diff_test(F.longstretch1, d), auc_test(F.longstretch1, d)
    bad = [(n_, x, round(float(k), 4)) for n_, x, k, t in (
        ('期間 多収', 12.95, L['mean_hi'], .01), ('期間 低収', 15.19, L['mean_lo'], .01), ('期間 p', .008, L['p'], .002), ('ls1 多収', 13.67, S['mean_hi'], .01),
        ('ls1 低収', 15.88, S['mean_lo'], .01), ('ls1 AUC', .632, A['auc'], .002), ('ls1 p', .003, A['p'], .002)) if abs(x - k) > t + 1e-9]
    return L, S, A, bad


def part_trial():
    log(f'\n######## 試運転 {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = load()
    dd = float(np.abs(np.diff(d['TH'], axis=1) - d['D']).max())
    F, PER, calm, WM = features(d)
    z = np.load(os.path.join(ROCKET_DIR, 'outputs', 'stage55', 'runs', 'S02.npz'))
    log(f'  θ から作った日変化と stage58/X_D.npy の最大差 {dd:.2e}。longstretch1 が段階55・58の値と全件一致 {np.array_equal(F.longstretch1.values, z["v"])}')
    log(f'  基準の機会が無い圃場: W1 {int(F.crit_W1.isna().sum())}、W2 {int(F.crit_W2.isna().sum())}。機会の数 W1 {F.n_events_W1.min()}〜{F.n_events_W1.max()}(中央値 {F.n_events_W1.median()})。θ30 がある圃場 {int(F.crit_th30.notna().sum())}')
    L, S, A, bad = base_rows(F, d)
    c, lr, b2 = crit_row(F, d, 'W1')
    log(f'  期間の長さ {L}\n  longstretch1 {S}\n  AUC {A}\n  W1 {c}\n  {lr}')
    big = F[F.wet_W1 >= 20]
    log(f'  59日全体の湿った日(W1){c["wet59_hi"]:.2f} / {c["wet59_lo"]:.2f}(期待 33.2 / 34.0)、過湿停滞日数の平均 {lr[0]["mean_hi"]:.2f} / {lr[0]["mean_lo"]:.2f}(期待 5.59 / 7.22)')
    log(f'  湿った日が20日以上の圃場 {big[["field_id", "year", "y", "wet_W1"]].values.tolist()}')
    ok = dd < 1e-12 and np.array_equal(F.longstretch1.values, z['v']) and not bad and not b2 and sorted(big.field_id) == BIG3 and (big.y == 0).all()
    log(f'  期待値と合わない項目: {bad + b2}。試運転の判定: {"すべて一致" if ok else "合わない。先に進まず報告する"}')
    if not ok:
        raise SystemExit(1)


# ====================================================================== 本番
def sensor(F, d, PER):
    X, D = d['TH'][:, 1:], d['D']
    flat = [run_max(q) for q in (np.abs(D) < 0.0005) & PER]
    rise = np.array([D[i][D[i] > 0].mean() for i in range(120)])
    top = np.array([(X[i, PER[i]] >= 0.98 * X[i].max()).mean() for i in range(120)])
    S = pd.DataFrame({'field_id': F.field_id, 'year': F.year, 'y': F.y, 'flat_run_days': flat, 'rise_mean_D': rise, 'top98_frac': top, 'NP_mean': d['NP'].mean(1)})
    for c in ('flat_run_days', 'rise_mean_D', 'top98_frac', 'NP_mean'):
        S[f'pct_{c}'] = S[c].rank(pct=True)
    return S


def hourly(d, idx):
    h = pd.read_csv(os.path.join(ROCKET_DIR, '大豆元データ', 'soilmoisture_hourly_v2.csv'), encoding='utf-8-sig',
                    usecols=['field_id', 'year', 'datetime', 'VWC', 'interpolated'], parse_dates=['datetime'])
    out = {}
    for i in idx:
        q = h[(h.field_id == d['m'].field_id[i]) & (h.year == d['m'].year[i])].set_index('datetime')
        out[i] = q.reindex(pd.date_range(d['fl'][i] + pd.Timedelta(days=1), periods=T * 24, freq='h'))
    return out


def sensor_flags(d, PER, S, H):
    rows = []
    for i, q in H.items():
        per = np.repeat(PER[i], 24)
        v = q.VWC.values
        same = np.r_[False, np.abs(np.diff(v)) < 1e-9] & per
        dv = np.r_[np.nan, np.diff(v)]
        inp = np.where(per, dv, np.nan)
        days = np.flatnonzero(PER[i])
        X = d['TH'][i, 1:]
        cap = PER[i] & (X >= 0.98 * X.max())
        rain = d['AP'][i, 3:] >= WET                                      # 1〜59日目
        still = cap & rain & (np.abs(d['D'][i]) < 0.0005)
        a = S.flat_run_days[i] >= 5
        b = run_max(same) + 1 >= 72 if same.any() else False
        c = bool((inp <= -0.05).any())                                    # 上昇でない(下向きの)段差
        e = bool(cap.sum() / PER[i].sum() >= .5 and still.any())
        rows.append({'field_id': int(d['m'].field_id[i]), 'place_days': f'{days[0] + 1}〜{days[-1] + 1}', 'flat_run_days': S.flat_run_days[i],
                     'same_hours_max': run_max(same) + 1 if same.any() else 0, 'hour_drop_max': float(np.nanmin(inp)), 'hour_rise_max': float(np.nanmax(inp)),
                     'missing_hours': int(np.isnan(v[per]).sum()), 'interpolated_hours': int(q.interpolated.eq(True).values[per].sum()),
                     'top98_frac': S.top98_frac[i], 'rainy_top_days': int((cap & rain).sum()), 'rainy_top_still_days': int(still.sum()),
                     'flag_a_flat': bool(a), 'flag_b_hourly': bool(b), 'flag_c_step': c, 'flag_d_cap': e})
    return pd.DataFrame(rows)


def rain_types(d):
    """(120, 59): 0 = 雨が続く、1 = 雨の後、2 = 雨が無いのに湿っている。AP の列 = t + 2。"""
    w = d['AP'] >= WET
    t = np.arange(1, T + 1) + 2
    a = w[:, t] | w[:, t - 1]
    b = ~a & (w[:, t - 2] | w[:, t - 3])
    return np.where(a, 0, np.where(b, 1, 2))


def part_main():
    log(f'\n######## 本番 {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = load()
    y, g = d['y'], d['g']
    F, PER, calm, WM = features(d)
    # ---- A
    comp, lr = [], []
    L, S0, A0, bad = base_rows(F, d)
    for c in CRIT:
        a, b, e = crit_row(F, d, c)
        comp.append(a), lr.extend(b), bad.extend(e)
    comp = pd.DataFrame(comp)
    lr = pd.DataFrame([{'criterion': '—', 'quantity': 'longstretch1', **A0}] + lr)
    save(comp, 'composition.csv')
    log(f'\n==== A: 試算の再現 ====\n  期間の長さ {L}\n  longstretch1 {S0}')
    log(comp.round(4).to_string(index=False) + '\n' + lr.round(4).to_string(index=False))
    log(f'  期待値と合わない項目: {bad}')
    na = 2 + 1 + 4 * len(CRIT)
    pa = [L['p'], S0['p'], A0['p'], *comp.wet_p, *comp.dry_p, *lr.p[1:]]
    assert len(pa) == na
    # ---- B
    keep = ~F.field_id.isin(BIG3).values
    assert keep.sum() == 117
    rows = []
    for nm, v in (('期間中の湿った日', F.wet_W1), ('期間中の乾いた日', F.dry_W1), ('期間の長さ', F.period_len), ('longstretch1', F.longstretch1)):
        rows.append({'check': 'B1 3圃場を除く', 'quantity': nm, **diff_test(v, d, keep)})
    rows.append({'check': 'B2 15日で切る', 'quantity': '期間中の湿った日', **diff_test(np.minimum(F.wet_W1, 15), d)})
    n_cut = int((F.wet_W1 > 15).sum())
    pB = [r['p'] for r in rows]
    for k in np.unique(g):
        s = g != k
        rows.append({'check': 'B3 集団を1つ除く', 'quantity': '期間中の湿った日', 'removed': k, **diff_test(F.wet_W1, d, s, d['Yp'][:, s] if s.any() else None)})
    B = pd.DataFrame(rows)
    save(B, 'robust_B.csv')
    log('\n==== B1・B2 ====\n' + B[~B.check.str.startswith('B3')].drop(columns='removed').round(4).to_string(index=False) + f'\n  15日を超えて切った圃場 {n_cut} 件')
    b3 = B[B.check.str.startswith('B3')]
    log(f'==== B3: {len(b3)} 集団を1つずつ ==== 差 {b3["diff_within"].min():.3f}〜{b3["diff_within"].max():.3f}(全件 {comp.wet_diff_within[0]:.3f})、p {b3.p.min():.3f}〜{b3.p.max():.3f}、'
        f'p < 0.05 の割合 {(b3.p < .05).mean():.3f}。p ≥ 0.05 になる集団 {b3[b3.p >= .05][["removed", "diff_within", "p"]].round(3).values.tolist()}')
    S = sensor(F, d, PER)
    save(S, 'sensor_check.csv')
    idx = [int(np.flatnonzero(F.field_id == k)[0]) for k in BIG3]
    H = hourly(d, idx)
    fl = sensor_flags(d, PER, S, H)
    save(fl, 'sensor_flags_3fields.csv')
    log('\n==== B4: センサーの確認 ====\n  全120件: ' + S[['flat_run_days', 'rise_mean_D', 'top98_frac']].quantile([.05, .5, .95, 1]).round(4).to_string())
    log(S.loc[idx].round(4).T.to_string() + '\n' + fl.T.to_string())
    rho = []
    for a in ('wetstag_W1', 'wet_W1'):
        for b in ('rise_mean_D', 'NP_mean'):
            r1, r2, _ = s57.within_rho(F[a].values, S[b].values, g)
            rho.append({'quantity': a, 'with': b, 'rho_all': r1, 'rho_within': r2})
    rho = pd.DataFrame(rho)
    save(rho, 'corr_B5.csv')
    log('\n==== B5 ====\n' + rho.round(3).to_string(index=False))
    # ---- C
    W = PER & WM['W1']
    f1, f2 = W[:, :29].sum(1).astype(float), W[:, 29:].sum(1).astype(float)
    F['wet_front'], F['wet_back'] = f1, f2
    ws = WM['W1'] & calm
    F['wetstag_front'], F['wetstag_back'] = [run_max(q) for q in ws[:, :29]], [run_max(q) for q in ws[:, 29:]]
    rc = [{'part': '主', 'quantity': q, **diff_test(v, d)} for q, v in (('湿った日・前半(1〜29日)', f1), ('湿った日・後半(30〜59日)', f2), ('前半 − 後半', f1 - f2))]
    rc += [{'part': '副(AUC)', 'quantity': f'過湿停滞日数・{n_}', 'n': 120, **auc_test(F[c], d)} for n_, c in (('前半だけ', 'wetstag_front'), ('後半だけ', 'wetstag_back'))]
    pC = [r['p'] for r in rc]
    for n_, a, b in (('W1 1〜14日', 0, 14), ('W2 15〜34日', 14, 34), ('W3 35〜59日', 34, 59)):
        v = W[:, a:b].sum(1)
        rc.append({'part': '記述', 'quantity': f'湿った日・{n_}', 'n': 120, 'mean_hi': v[y == 1].mean(), 'mean_lo': v[y == 0].mean()})
    for n_, a, b in (('前半', 0, 29), ('後半', 29, 59)):
        v = PER[:, a:b].sum(1)
        rc.append({'part': '記述', 'quantity': f'期間の日数・{n_}', 'n': 120, 'mean_hi': v[y == 1].mean(), 'mean_lo': v[y == 0].mean()})
    C = pd.DataFrame(rc)
    save(C, 'timing_C.csv')
    lr = pd.concat([lr, pd.DataFrame([{'criterion': 'W1', **{k: v for k, v in r.items() if k not in ('part', 'n')}} for r in rc[3:5]])])
    save(lr, 'stagnation_lr.csv')
    log('\n==== C ====\n' + C.round(4).to_string(index=False))
    # ---- D
    R = rain_types(d)
    rd = []
    for sc, M in (('期間中の湿った日', W), ('59日全体の湿っていて大きな減少が無い日', ws), ('参考: 59日すべて', np.ones_like(W))):
        for k, n_ in enumerate(('雨が続く', '雨の後', '雨が無いのに湿っている')):
            v = (M & (R == k)).sum(1)
            if sc == '期間中の湿った日':
                F[f'wet_rain{k}'] = v
            rd.append({'scope': sc, 'type': n_, 'mean_hi': v[y == 1].mean(), 'mean_lo': v[y == 0].mean(), 'lo_minus_hi': v[y == 0].mean() - v[y == 1].mean(),
                       'lo_minus_hi_within': -(lambda c: c[y == 1].mean() - c[y == 0].mean())(center(v.astype(float), g))})
    Dd = pd.DataFrame(rd)
    for c in ('lo_minus_hi', 'lo_minus_hi_within'):
        Dd[f'share_{c}'] = Dd[c] / Dd.groupby('scope')[c].transform('sum')
    Dd.loc[Dd.scope.str.startswith('参考'), ['share_lo_minus_hi', 'share_lo_minus_hi_within']] = np.nan
    save(Dd, 'rain_type_D.csv')
    log('\n==== D(記述) ====\n' + Dd.round(3).to_string(index=False))
    save(F, 'field_features.csv')
    log(f'\n比較の数: A {na} 個中 p < 0.05 は {sum(p < .05 for p in pa)} 個(試算を見た後の再現)。B(B1・B2){len(pB)} 個中 {sum(p < .05 for p in pB)} 個、C {len(pC)} 個中 {sum(p < .05 for p in pC)} 個。B3 の {len(b3)} 回は同じ検定の繰り返しなので別に数える')
    figs(F, d, PER, comp, C, Dd, H, idx)
    log(f'終了 {datetime.datetime.now():%Y-%m-%d %H:%M}')


# ====================================================================== 図
def style(ax, axis='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color='#e6e4df', lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


def done(fig, name, title, top=0.93):
    fig.suptitle(title, x=0.01, ha='left', fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def pair_bars(ax, labels, hi, lo, fmt='{:.2f}'):
    x = np.arange(len(labels))
    for dx, v, c, n_ in ((-.2, hi, C_HI, '多収'), (.2, lo, C_LO, '低収')):
        ax.bar(x + dx, v, .37, color=c, label=n_)
        for a, b in zip(x + dx, v):
            ax.text(a, b, fmt.format(b), ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(x, labels)
    style(ax)


def figs(F, d, PER, comp, C, Dd, H, idx):
    y = d['y']
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, (c, n_) in zip(axs, (('period_len', '期間の長さ'), ('wet_W1', '期間中の湿った日'), ('dry_W1', '期間中の乾いた日'))):
        for k, (v, col_) in enumerate(((1, C_HI), (0, C_LO))):
            q = F[c][y == v]
            ax.boxplot(q, positions=[k], widths=.5, showfliers=False, medianprops={'color': INK}, boxprops={'color': MUTED}, whiskerprops={'color': MUTED}, capprops={'color': MUTED})
            ax.scatter(k + rng.uniform(-.16, .16, len(q)), q, s=16, color=col_, alpha=.65, lw=0)
            ax.scatter([k], [q.mean()], marker='D', s=48, color=col_, edgecolor='white', zorder=4)
        ax.set_xticks([0, 1], [f'{a}\n平均 {F[c][y == v].mean():.2f}' for a, v in (('多収', 1), ('低収', 0))])
        ax.set_title(n_, loc='left', fontsize=11, color=INK)
        style(ax)
    axs[0].set_ylabel('日数')
    done(fig, 'fig_wet_dry.png', '大きな減少が無い最長の期間の内訳(湿りの基準 W1、ひし形 = 平均)')

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    yy = np.arange(len(comp))
    for dy, k, c, n_ in ((-.19, 'wet', '#1b7f79', '湿った日'), (.19, 'dry', '#c08a2b', '乾いた日')):
        v = -comp[f'{k}_diff_within']
        ax.barh(yy + dy, v, .35, color=c, label=n_)
        for a, b, p in zip(yy + dy, v, comp[f'{k}_p']):
            ax.text(max(b, 0) + .04, a, f'{b:+.2f}(p {p:.3f})', va='center', fontsize=8.5, color=INK)
    ax.set_yticks(yy, [f'{r.criterion if r.criterion != "th30" else ""} {r.name_}(n = {r.n})' for r in comp.rename(columns={'name': 'name_'}).itertuples()])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set_xlim(min(-.3, ax.get_xlim()[0]), ax.get_xlim()[1] + .7)
    ax.set_xlabel('低収 − 多収(市町村×年の中の差、日)')
    ax.legend(frameon=False, loc='lower right')
    style(ax, 'x')
    done(fig, 'fig_criteria.png', '湿りの基準ごとの、期間中の湿った日・乾いた日の差')

    fig, axs = plt.subplots(3, 3, figsize=(15, 8), sharex=True, gridspec_kw={'height_ratios': [2.2, 1.2, 1]})
    t = np.arange(1, T + 1)
    for j, i in enumerate(idx):
        day = np.flatnonzero(PER[i]) + 1
        for ax in axs[:, j]:
            ax.axvspan(day[0] - .5, day[-1] + .5, color='#f3e3b8', alpha=.6, lw=0)
            style(ax)
        a = axs[0, j]
        a.plot(1 + np.arange(T * 24) / 24 - .5, H[i].VWC.values, color='#9db8d9', lw=.9, label='1時間データ')
        a.plot(t, d['TH'][i, 1:], color=C_HI, lw=1.6, marker='o', ms=2.5, label='日平均')
        a.axhline(F.crit_W1[i], color='#1b7f79', ls='--', lw=1.2, label='湿りの基準 W1')
        if np.isfinite(d['th30'][i]):
            a.axhline(d['th30'][i], color=MUTED, ls=':', lw=1.2, label='θ30')
        a.set_title(f'圃場 {F.field_id[i]}({F.muniyear[i]}、低収) 湿った日 {F.wet_W1[i]:.0f}日 / 期間 {F.period_len[i]:.0f}日', loc='left', fontsize=10, color=INK)
        axs[1, j].bar(t, d['NP'][i], color=C_LO, width=.8)
        axs[1, j].axhline(d['NP'][i].mean(), color=INK, lw=.9, ls='--')
        axs[2, j].bar(t, d['AP'][i, 3:], color='#5b7fa6', width=.8)
        axs[2, j].axhline(WET, color=MUTED, lw=.8, ls=':')
        axs[2, j].set_xlabel('開花後日数')
    for ax, n_ in zip(axs[:, 0], ('θ', 'NP(破線 = 平均)', '降水量 mm(点線 = 5)')):
        ax.set_ylabel(n_)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    for a in axs[0, 1:]:
        for q, w in zip(*a.get_legend_handles_labels()):
            if w not in l_:
                h_.append(q), l_.append(w)
    fig.legend(h_, l_, frameon=False, ncol=4, loc='upper right', fontsize=9)
    done(fig, 'fig_three_fields.png', '期間中の湿った日が20日以上の3圃場(黄色 = 最長の期間)', .95)

    q = C.set_index('quantity')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 1.3]})
    ks = ['湿った日・前半(1〜29日)', '湿った日・後半(30〜59日)']
    pair_bars(axs[0], [f'{a}\np {q.p[k]:.3f}' for a, k in zip(('前半 1〜29日', '後半 30〜59日'), ks)], q.mean_hi[ks], q.mean_lo[ks])
    ks = ['湿った日・W1 1〜14日', '湿った日・W2 15〜34日', '湿った日・W3 35〜59日']
    pair_bars(axs[1], ['1〜14日', '15〜34日', '35〜59日'], q.mean_hi[ks], q.mean_lo[ks])
    axs[0].set_ylabel('期間中の湿った日(平均)')
    axs[0].set_title(f'前半と後半(差の差の p {q.p["前半 − 後半"]:.3f})', loc='left', fontsize=11)
    axs[1].set_title('段階40の窓(記述)', loc='left', fontsize=11)
    axs[1].legend(frameon=False)
    done(fig, 'fig_timing.png', '期間中の湿った日の時期')

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, s in zip(axs, Dd.scope.unique()[:2]):
        e = Dd[Dd.scope == s]
        pair_bars(ax, list(e.type), e.mean_hi, e.mean_lo)
        ax.set_title(s, loc='left', fontsize=11)
    axs[0].set_ylabel('日数(平均)')
    axs[1].legend(frameon=False)
    done(fig, 'fig_rain_type.png', '湿ったまま大きな減少が無い日の、雨の型(記述)')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['trial', 'main'])
    {'trial': part_trial, 'main': part_main}[a_.parse_args().part]()
