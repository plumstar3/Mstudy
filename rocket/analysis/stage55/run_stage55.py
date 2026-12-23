"""段階55: longstretch1 の入力の比較(N と NP)と、乾いた日の大きな減少の確認(EXP-064、D-035、探索)。

すべて venv_rocket。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage55\\run_stage55.py --part trial
      S01・S02 の再現(置換200回)、566・426・140日の件数、S06 = S07、1時間データの対応、所要時間
  ... --part perm --ids S01,S02 --jobs 12
      (任意)置換の計算だけを分けて同時に行う。--part main は保存済みの設定を読み込む
  ... --part main
      A(S01〜S22、置換1000回、outputs/stage55/runs/ に保存して再開できる)、差のブートストラップ、B、C、図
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
for s_ in ['stage52', 'stage27']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', s_))
import run_stage52 as s52  # noqa: E402  load・single_lr・pval・wilson(と s50 の binary_mean・aeon_spans)
import run_stage27 as s27  # noqa: E402  pair_sums・boot_diff

s50 = s52.s50
WEATHER = os.path.join(ROCKET_DIR, 'data', 'processed', 'weather_field_year.csv')
HOURLY = os.path.join(ROCKET_DIR, '大豆元データ', 'soilmoisture_hourly_v2.csv')
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage55')
RUNS = os.path.join(OUT, 'runs')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(RUNS, exist_ok=True)

T = 59
P = 1000
WET = 5.0
W0 = -3                                            # 気象の行列は t = −3 〜 59(列 = t − W0)
INK, MUTED = '#28251f', '#7a7770'
C_HI, C_LO, C_BAR = '#2a78d6', '#eb6834', '#8f8d88'

# ID: (系列, しきい値の種類, 表示, 期待 AUC, 期待 p, 期待 多収, 期待 低収)
SPEC = {
    'S01': ('N', 'own', '圃場平均', 0.522, 0.385, 12.8, 13.6),
    'S02': ('NP', 'own', '圃場平均', 0.632, 0.003, 13.7, 15.9),
    'S03': ('NP', 'common', '共通', 0.640, 0.003, 14.3, 17.5),
    'S04': ('N', 'common:NP', 'NP の共通', 0.601, 0.038, 12.8, 14.8),
    'S05': ('N', 'own:NP', 'NP の圃場平均', 0.542, 0.281, 11.0, 11.7),
    'S06': ('NP', 'own:N', 'N の圃場平均', 0.605, 0.023, 14.7, 16.9),
    'S07': ('N_zero566', 'own:N', 'N の圃場平均', 0.605, 0.023, 14.7, 16.9),
    'S08': ('N_zero426', 'own:N', 'N の圃場平均', 0.548, 0.217, 14.1, 15.7),
    'S09': ('N_zero140', 'own:N', 'N の圃場平均', 0.556, 0.183, 13.2, 14.2),
    'S10': ('N_zero426', 'own:NP', 'NP の圃場平均', 0.558, 0.194, 11.6, 12.5),
    'S11': ('N_zero426', 'own', '圃場平均', 0.535, 0.304, 13.1, 14.1),
    'S12': ('N_zero426', 'common', '共通', 0.563, 0.163, 14.4, 16.7),
    'S13': ('N_base', 'own', '圃場平均', 0.568, 0.136, 15.1, 16.6),
    'S14': ('N_base', 'common', '共通', 0.532, 0.320, 17.6, 18.8),
    'S15': ('NP_add5', 'own', '圃場平均', 0.587, 0.052, 13.3, 14.6),
    'S16': ('NP_add5', 'common', '共通', 0.587, 0.064, 14.2, 16.7),
    'S17': ('NP_rain5', 'own', '圃場平均', 0.532, 0.310, 13.5, 14.3),
    'S18': ('NP_rain5', 'common', '共通', 0.570, 0.106, 14.1, 15.9),
    'S19': ('Night', 'own', '圃場平均', 0.575, 0.091, 14.4, 16.6),
    'S20': ('Night', 'common', '共通', 0.567, 0.095, 16.3, 18.9),
    'S21': ('Day', 'own', '圃場平均', 0.423, 0.885, 13.2, 13.4),
    'S22': ('Day', 'common', '共通', 0.585, 0.055, 15.7, 18.0),
}
DIFF = ['S01', 'S04', 'S11', 'S13', 'S15', 'S17', 'S19']


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


# ====================================================================== longstretch1
def longstretch(x, thr):
    """aeon と同じ数え方(段階50の aeon_spans)の最大値。0/1 は値 − しきい値 > 0、59日目は使わない。"""
    b = (x[:-1] - thr > 0).astype(int)
    return max(s['stretch'] for s in s50.aeon_spans(b))


# ====================================================================== データ
def load():
    meta, y, NP, R, D, TH, sp, Yp, ok_r, ok_d = s52.load()
    assert ok_r and ok_d
    N = np.load(os.path.join(D43, 'X_N.npy'))
    assert np.allclose(N, np.minimum(D, 0))
    lab = pd.read_csv(LABELED, encoding='utf-8-sig', usecols=['field_id', 'year', 'flower_date'])
    m = meta.merge(lab, on=['field_id', 'year'], how='left')
    fl = pd.to_datetime(m.flower_date)
    key = [(int(a), int(b)) for a, b in zip(m.field_id, m.year)]
    # 気象 t = W0..59
    w = pd.read_csv(WEATHER, encoding='utf-8-sig', usecols=['field_id', 'year', 'date', 'APCPRA', 'GSR'], parse_dates=['date'])
    w = w.merge(m[['field_id', 'year']], on=['field_id', 'year'])
    wg = {k: g.set_index('date') for k, g in w.groupby(['field_id', 'year'])}
    AP, GS = np.full((120, T - W0 + 1), np.nan), np.full((120, T - W0 + 1), np.nan)
    for i, k in enumerate(key):
        q = wg[k].reindex(pd.date_range(fl[i] + pd.Timedelta(days=W0), periods=T - W0 + 1))
        AP[i], GS[i] = q.APCPRA.values, q.GSR.values
    assert np.isfinite(AP).all() and np.isfinite(GS).all()
    # 1時間 [i, t, h]、t = 0..60
    h = pd.read_csv(HOURLY, encoding='utf-8-sig', usecols=['field_id', 'year', 'datetime', 'VWC'])
    h = h.merge(m[['field_id', 'year']], on=['field_id', 'year'])
    h['datetime'] = pd.to_datetime(h.datetime)
    hg = {k: g.set_index('datetime').VWC for k, g in h.groupby(['field_id', 'year'])}
    H = np.full((120, 61 * 24), np.nan)
    miss = [k for k in key if k not in hg]
    for i, k in enumerate(key):
        if k in hg:
            H[i] = hg[k].reindex(pd.date_range(fl[i], periods=61 * 24, freq='h')).values
    return dict(meta=meta, m=m, fl=fl, y=y, NP=NP, N=N, R=R, D=D, TH=TH, sp=sp, Yp=Yp, AP=AP, GS=GS, H=H, miss=miss)


def ap(d, t):
    """t 日(1日ごとの配列 1..59)の APCPRA。t は整数の配列。"""
    return d['AP'][:, np.asarray(t) - W0]


def classify(d):
    N, NP, D = d['N'], d['NP'], d['D']
    days = np.arange(1, T + 1)
    big = N <= N.mean(1, keepdims=True)
    dry = (N < 0) & (NP == 0)
    today = ap(d, days) >= WET
    prev = np.zeros_like(today)
    for k in (1, 2, 3):
        prev |= ap(d, days - k) >= WET
    near = today | prev
    return dict(big=big, dry=dry, dry_big=dry & big, today=today, prev=prev, near=near, post_big=(NP < 0) & big,
                dry_small_norain=dry & ~big & ~near)


def series(d, c):
    N, NP, D, H = d['N'], d['NP'], d['D'], d['H']
    X, info = {'N': N, 'NP': NP}, {}
    X['N_zero426'] = np.where(c['dry_big'] & ~c['near'], 0.0, N)
    X['N_zero140'] = np.where(c['dry_big'] & c['near'], 0.0, N)
    X['N_zero566'] = np.where(c['dry_big'], 0.0, N)
    q = c['dry'] & ~c['near']
    b = np.array([np.median(N[i, q[i]]) if q[i].sum() >= 3 else np.nan for i in range(len(N))])
    info['n_base_filled'] = int(np.isnan(b).sum())
    b = np.where(np.isnan(b), np.nanmedian(b), b)
    info['b'] = b
    X['N_base'] = np.minimum(N - b[:, None], 0)
    add = c['prev'] & ~c['today'] & (N < 0)
    info['n_add5'] = int((add & (NP == 0)).sum())
    X['NP_add5'] = np.where(add | (NP < 0), N, 0.0)
    # 雨の日(t = −2..59)を D > 0 または 5 mm 以上に。t ≤ 0 は APCPRA だけ
    t_all = np.arange(-2, T + 1)
    rain = ap(d, t_all) >= WET
    rain[:, 3:] |= D > 0
    after = np.zeros((len(N), T), bool)
    for k in (1, 2, 3):
        after |= rain[:, np.arange(1, T + 1) - k + 2]
    keep = (after & ~rain[:, 3:]) | ((NP < 0) & ~c['today'])
    X['NP_rain5'] = np.where(keep, N, 0.0)
    info['n_rain5_add'] = int((keep & (N < 0) & (NP == 0)).sum())
    info['n_rain5_drop'] = int((~keep & (NP < 0)).sum())
    t = np.arange(1, T + 1)
    h6, h18, h18p = H[:, t * 24 + 6], H[:, t * 24 + 18], H[:, (t - 1) * 24 + 18]
    info['n_night_missing'] = int(np.isnan(h6 - h18p).sum())
    info['n_day_missing'] = int(np.isnan(h18 - h6).sum())
    X['Night'] = np.nan_to_num(np.minimum(h6 - h18p, 0), nan=0.0)
    X['Day'] = np.nan_to_num(np.minimum(h18 - h6, 0), nan=0.0)
    return X, info


def features(X):
    F, TR = {}, {}
    for k, (sname, kind, *_r) in SPEC.items():
        x = X[sname]
        base = X[kind.split(':')[1]] if ':' in kind else x
        thr = base.mean(1) if kind.startswith('own') else np.full(len(x), base.mean())
        TR[k] = thr
        F[k] = np.array([longstretch(x[i], thr[i]) for i in range(len(x))], float)
    return F, TR


# ====================================================================== 試運転
def part_trial():
    log(f'\n######## --part trial  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    log(f'  python {sys.version.split()[0]}、numpy {np.__version__}、pandas {pd.__version__}')
    log('  import: 段階52の load・single_lr・pval・wilson、段階50の binary_mean・aeon_spans、段階27の pair_sums・boot_diff')
    log('  探索。チャットで結果を見た後に書いた設定(事前登録ではない、D-035)')
    d = load()
    log(f'  120件(多収 {int(d["y"].sum())}・低収 {int((1 - d["y"]).sum())})。気象は t = −3〜59 で欠けなし。1時間データに無い圃場: {d["miss"]}')
    c = classify(d)
    X, info = series(d, c)
    n = {k: int(v.sum()) for k, v in {'566': c['dry_big'], '426': c['dry_big'] & ~c['near'], '140': c['dry_big'] & c['near']}.items()}
    ok_n = n == {'566': 566, '426': 426, '140': 140}
    log(f'  乾いた日の大きな減少 {n["566"]} 日、うち雨が無い {n["426"]} 日、5 mm の雨が近い {n["140"]} 日(期待 566・426・140): 一致 {ok_n}')
    F, TR = features(X)
    same_bin = all(np.array_equal(s50.binary_mean(x), (x[:-1] - x.mean() > 0).astype(int)) for k in ('N', 'NP') for x in X[k])
    f52 = pd.read_csv(os.path.join(ROCKET_DIR, 'outputs', 'stage52', 'field_features.csv'), encoding='utf-8-sig')
    log(f'  しきい値 = 系列の平均のとき段階50の binary_mean と同じ 0/1: {same_bin}。S02 = 段階52の A0(aeon の保存値と同じ)全120件: '
        f'{np.array_equal(F["S02"], f52.A0.values.astype(float))}')
    c49 = pd.read_csv(os.path.join(ROCKET_DIR, 'outputs', 'stage49', 'catch22_features_N.csv'), encoding='utf-8-sig')
    col = [q for q in c49.columns if 'longstretch1' in q]
    if col:
        log(f'  S01 = 段階49の N の longstretch1 全120件: {np.array_equal(F["S01"], c49[col[0]].values.astype(float))}')
    log(f'  S06 = S07 全120件: {np.array_equal(F["S06"], F["S07"])}')
    # 1時間データの対応
    dm = np.nanmean(d['H'].reshape(120, 61, 24), axis=2)
    dh = np.diff(dm[:, :60], axis=1)
    full = np.isfinite(d['H'].reshape(120, 61, 24)).all(2)
    ok2 = full[:, :59] & full[:, 1:60]
    r = np.corrcoef(dh[ok2], d['D'][ok2])[0, 1]
    dif = np.abs(dh - d['D'])[ok2]
    log(f'  1時間データの日平均の日変化と D: 24時間そろう2日の組 {int(ok2.sum())}/{ok2.size}、相関 {r:.5f}、|差| の中央値 {np.median(dif):.2e}・'
        f'99%点 {np.quantile(dif, .99):.2e}・最大 {dif.max():.4f}')
    log(f'  系列の作成: N_base の b を補った圃場 {info["n_base_filled"]}、NP_add5 で足した日 {info["n_add5"]}、NP_rain5 で足した日 {info["n_rain5_add"]}・'
        f'消えた日 {info["n_rain5_drop"]}、Night で欠けた日 {info["n_night_missing"]}・Day {info["n_day_missing"]}')
    ok_lr = True
    for k, a0, p0 in [('S01', 0.522, 0.358), ('S02', 0.632, 0.005)]:
        t0 = datetime.datetime.now()
        res = s52.single_lr(F[k], d['y'], d['sp'], d['Yp'], 200)
        a = float(np.nanmean(res['auc'][:, 0]))
        p = s52.pval(np.nanmean(res['auc'][:, 1:], axis=0), a)
        sec = (datetime.datetime.now() - t0).total_seconds()
        ok = abs(a - a0) < 0.0006 and abs(p - p0) < 0.0006
        ok_lr &= ok
        log(f'  {k}: 置換200回 AUC {a:.4f}・p {p:.4f}(段階49・45: {a0}・{p0})一致 {ok}  [{sec:.0f} 秒]')
    log(f'  所要時間の見込み: 1000回 × 21設定で約 {sec * 5 * 21 / 60:.0f} 分')
    log('  longstretch1 の平均(多収 / 低収)と期待: ' + '、'.join(
        f'{k} {F[k][d["y"] == 1].mean():.1f}/{F[k][d["y"] == 0].mean():.1f}(期待 {SPEC[k][5]}/{SPEC[k][6]})' for k in SPEC))
    log(f'  本番に進めるか(件数と S01・S02): {ok_n and ok_lr}')


# ====================================================================== A
def part_A(d, F, TR):
    y, sp, Yp, meta = d['y'], d['sp'], d['Yp'], d['meta']
    rows, SC, done = [], {}, {}
    for k in SPEC:
        fn = os.path.join(RUNS, f'{k}.npz')
        dup = next((q for q in done if np.array_equal(F[q], F[k])), None)
        if os.path.exists(fn):
            z = np.load(fn)
            res = {q: z[q] for q in z.files}
            assert np.array_equal(res['v'], F[k])
        else:
            t0 = datetime.datetime.now()
            res = done[dup] if dup else s52.single_lr(F[k], y, sp, Yp, P)
            res = {**res, 'v': F[k]}
            np.savez(fn, **res)
            log(f'  {k}: ' + (f'{dup} と全120件で同じ値なので計算を使い回す' if dup else f'{(datetime.datetime.now() - t0).total_seconds():.0f} 秒'))
        done[k] = res
        SC[k] = res['S']
        a = float(np.nanmean(res['auc'][:, 0]))
        null = np.nanmean(res['auc'][:, 1:], axis=0)
        p = s52.pval(null, a)
        lo, hi = s52.wilson(p, len(null))
        s, _, tn, ea, ep, eh, el = SPEC[k]
        rows.append({'id': k, 'series': s, 'threshold': tn, 'auc': a, 'null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': len(null),
                     'wilson_lo': lo, 'wilson_hi': hi, 'mean_hi': F[k][y == 1].mean(), 'mean_lo': F[k][y == 0].mean(),
                     'coef_mean': float(np.mean(res['coefs'])), 'same_as': dup or '',
                     'exp_auc': ea, 'exp_p': ep, 'd_auc': a - ea, 'd_p': p - ep, 'd_mean_hi': F[k][y == 1].mean() - eh,
                     'd_mean_lo': F[k][y == 0].mean() - el, 'mismatch': abs(a - ea) > 0.002 or abs(p - ep) > 0.01})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, 'single_lr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== A: 1特徴 LR(置換1000回) ====')
    log(S.drop(columns=['n_perm']).round(4).to_string(index=False))
    u = S[S.same_as == '']
    log(f'  比較の数: 設定 {len(S)}、異なるもの {len(u)}。異なるもののうち p < 0.05: {int((u.p < .05).sum())} 個 {u[u.p < .05].id.tolist()}')
    log(f'  期待値と AUC 0.002・p 0.01 を超えて違うもの: {S[S.mismatch].id.tolist()}')
    # 集団の向き
    g = meta.muniyear.values.astype(str)
    gd = []
    for k in SPEC:
        dd = np.array([F[k][(g == q) & (y == 1)].mean() - F[k][(g == q) & (y == 0)].mean() for q in np.unique(g)
                       if 0 < y[g == q].sum() < (g == q).sum()])
        gd.append({'id': k, 'n_groups': len(dd), 'hi_shorter': int((dd < -1e-9).sum()), 'hi_longer': int((dd > 1e-9).sum()),
                   'equal': int((np.abs(dd) <= 1e-9).sum()), 'median_diff': float(np.median(dd))})
    G = pd.DataFrame(gd)
    G.to_csv(os.path.join(OUT, 'group_direction.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 集団の向き(両クラスがある集団、多収で短い / 長い / 同じ) ====')
    log(G.round(2).to_string(index=False))
    # 差
    Cs, N0 = {}, None
    for k in ['S02'] + DIFF:
        C, N0 = s27.pair_sums(SC[k][None], meta, sp)
        Cs[k] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, 2000)
    A = S.set_index('id').auc
    B = pd.DataFrame([{'comparison': f'{k} − S02', 'series': SPEC[k][0], 'threshold': SPEC[k][2], 'diff_fold_mean': A[k] - A['S02'],
                       'diff_pooled': pooled[k] - pooled['S02'], 'q025': (boot[k] - boot['S02']).quantile(.025),
                       'q975': (boot[k] - boot['S02']).quantile(.975), 'frac_pos': (boot[k] > boot['S02']).mean()} for k in DIFF])
    B['ci_contains_0'] = (B.q025 <= 0) & (B.q975 >= 0)
    B.to_csv(os.path.join(OUT, 'diff_vs_NP.csv'), index=False, encoding='utf-8-sig')
    log('\n==== S02(NP・圃場平均)との AUC の差(市町村単位のクラスターブートストラップ2000回、記述) ====')
    log(B.round(4).to_string(index=False))
    ff = meta[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'flower_source']].copy()
    for k in SPEC:
        ff[k], ff[f'thr_{k}'] = F[k], TR[k]
    ff.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    return S


# ====================================================================== B
def part_B(d, c):
    from scipy.stats import spearmanr
    H, N = d['H'], d['N']
    sets = {'乾いた日の大きな減少・雨が無い': c['dry_big'] & ~c['near'], '対照: 雨の直後の大きな減少': c['post_big'],
            '対照: 乾いた日の小さな減少・雨が無い': c['dry_small_norain']}
    hour = {}
    rows, prof = [], []
    for nm, mask in sets.items():
        ii, tt = np.nonzero(mask)
        tt = tt + 1
        L = np.stack([H[i, (t - 1) * 24:(t + 1) * 24] for i, t in zip(ii, tt)])          # 前日0時〜当日23時
        ok = np.isfinite(L).all(1)
        mx = -np.diff(L, axis=1).min(axis=1)
        tot = L[:, 0] - L[:, -1]
        rat = np.where(tot > 0, mx / np.where(tot > 0, tot, 1), np.nan)
        sudden = ok & (tot > 0) & (rat >= .5) & (mx >= .01)
        sud0 = ok & (tot <= 0) & (mx >= .01)
        Q = np.stack([H[i, t * 24:t * 24 + 25] for i, t in zip(ii, tt)])                 # 当日0時〜翌日0時
        okq = np.isfinite(Q).all(1)
        dq = Q[okq] - Q[okq][:, :1]
        me = dq.mean(0)
        day = -(me[18] - me[6])
        allq = -me[24]
        rows.append({'set': nm, 'n_days': len(ii), 'n_fields': len(np.unique(ii)), 'n_48h': int(ok.sum()), 'n_sudden': int(sudden.sum()),
                     'n_total_le0': int((ok & (tot <= 0)).sum()), 'n_sudden_total_le0': int(sud0.sum()),
                     'max1h_median': float(np.median(mx[ok])), 'max1h_max': float(mx[ok].max()), 'ratio_median': float(np.nanmedian(rat[ok])),
                     'ratio_max': float(np.nanmax(rat[ok])), 'n_25h': int(okq.sum()), 'drop_6_18': day, 'drop_other': allq - day,
                     'share_6_18': day / allq})
        prof += [{'set': nm, 'n': int(okq.sum()), 'hour': k, 'mean_change': me[k], 'q25': np.quantile(dq[:, k], .25),
                  'median': np.median(dq[:, k]), 'q75': np.quantile(dq[:, k], .75)} for k in range(25)]
        hour[nm] = (ii, tt, ok, mx, tot, rat, sudden)
        for cl, cn in [(1, '多収'), (0, '低収')]:
            q = okq & (d['y'][ii] == cl)
            e = (Q[q] - Q[q][:, :1]).mean(0)
            log(f'    {nm} {cn}: {int(q.sum())}日、6〜18時の割合 {(e[6] - e[18]) / -e[24]:.3f}')
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(OUT, 'hourly_summary.csv'), index=False, encoding='utf-8-sig')
    PR = pd.DataFrame(prof)
    PR.to_csv(os.path.join(OUT, 'hourly_profile.csv'), index=False, encoding='utf-8-sig')
    log('\n==== B-1・B-2: 急な落下と1日の中の進み方 ====')
    log(B.round(4).T.to_string())
    # 日射
    q = c['dry'] & ~c['near']
    GS = d['GS'][:, np.arange(1, T + 1) - W0]
    rho = [(i, int(q[i].sum()), spearmanr(-N[i, q[i]], GS[i, q[i]])[0]) for i in range(120) if q[i].sum() >= 8]
    RH = pd.DataFrame(rho, columns=['i', 'n_days', 'rho'])
    RH.insert(0, 'field_id', d['meta'].field_id.values[RH.i])
    RH.insert(1, 'year', d['meta'].year.values[RH.i])
    RH.drop(columns='i').to_csv(os.path.join(OUT, 'gsr_corr.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== B-3: 減少量(−N)と GSR の圃場内 Spearman ====\n  {len(RH)} 圃場、中央値 {RH.rho.median():+.3f}、四分位 '
        f'[{RH.rho.quantile(.25):+.3f}, {RH.rho.quantile(.75):+.3f}]、正の圃場 {int((RH.rho > 0).sum())}(期待: 110圃場、+0.09)')
    return PR, B, hour


# ====================================================================== C
def part_C(d, c, hour):
    y, D, N = d['y'], d['D'], d['N']
    db = c['dry_big']
    kind = np.where(c['today'], '当日', np.where(c['prev'], '1〜3日前', '当日〜3日前に無い'))
    log('\n==== C-1: 乾いた日の大きな減少と5 mm 以上の雨の近さ ====')
    for k in ['当日', '1〜3日前', '当日〜3日前に無い']:
        q = db & (kind == k)
        log(f'  {k}: {int(q.sum())} 日(多収 {int(q[y == 1].sum())} = {q[y == 1].sum() / db[y == 1].sum():.1%}、'
            f'低収 {int(q[y == 0].sum())} = {q[y == 0].sum() / db[y == 0].sum():.1%})')
    log(f'  全体: 多収 {int(db[y == 1].sum())} 日(圃場あたり {db[y == 1].sum(1).mean():.2f})、低収 {int(db[y == 0].sum())} 日({db[y == 0].sum(1).mean():.2f})')
    ii, tt = np.nonzero(db)
    dd = pd.DataFrame({'field_id': d['meta'].field_id.values[ii], 'year': d['meta'].year.values[ii], 'muniyear': d['meta'].muniyear.values[ii],
                       'y': y[ii], 't': tt + 1, 'date': [(d['fl'][i] + pd.Timedelta(days=int(t) + 1)).date() for i, t in zip(ii, tt)],
                       'N': N[ii, tt], 'N_field_mean': N.mean(1)[ii], 'rain_near': kind[ii, tt],
                       **{f'APCPRA_t{-k if k else 0}': ap(d, tt + 1 - k)[ii, np.arange(len(ii))] for k in range(4)}})
    L = np.stack([d['H'][i, t * 24:(t + 2) * 24] for i, t in zip(ii, tt)])
    ok = np.isfinite(L).all(1)
    dd['hourly_48h_complete'] = ok
    dd['max_1h_drop'] = np.where(ok, -np.diff(L, axis=1).min(1), np.nan)
    dd['total_drop_48h'] = np.where(ok, L[:, 0] - L[:, -1], np.nan)
    tot = dd.total_drop_48h
    dd['ratio'] = (dd.max_1h_drop / tot).where(tot > 0)
    dd['sudden'] = (dd.ratio >= .5) & (dd.max_1h_drop >= .01)
    dd['drop_6_18'] = [d['H'][i, (t + 1) * 24 + 6] - d['H'][i, (t + 1) * 24 + 18] for i, t in zip(ii, tt)]
    dd.to_csv(os.path.join(OUT, 'dry_days.csv'), index=False, encoding='utf-8-sig')
    # 検出
    t = np.arange(1, T)                              # 59日目は翌日が無いので除く
    A = ap(d, t)
    up = (D[:, :-1] > 0) | (D[:, 1:] > 0)
    rows = []
    for lo, hi, nm in [(0, 1, '1 mm 未満(参考)'), (1, 5, '1〜5 mm'), (5, 10, '5〜10 mm'), (10, 20, '10〜20 mm'), (20, np.inf, '20 mm 以上')]:
        q = (A >= lo) & (A < hi)
        rows.append({'class': nm, 'n_days': int(q.sum()), 'frac_up': up[q].mean(), 'n_hi': int(q[y == 1].sum()), 'frac_up_hi': up[y == 1][q[y == 1]].mean(),
                     'n_lo': int(q[y == 0].sum()), 'frac_up_lo': up[y == 0][q[y == 0]].mean()})
    RD = pd.DataFrame(rows)
    RD.to_csv(os.path.join(OUT, 'rain_detect.csv'), index=False, encoding='utf-8-sig')
    log('\n==== C-2: 降水量の階級ごとの、当日か翌日に θ が上がった割合(期待 52.1・78.1・89.9・95.8%) ====')
    log(RD.round(4).to_string(index=False))
    i = int(np.flatnonzero((d['meta'].field_id.values == 272) & (d['meta'].year.values == 2016))[0])
    log('\n==== C-3: 圃場272(2016年) ====')
    log(pd.DataFrame({'t': range(43, 53), 'APCPRA': ap(d, np.arange(43, 53))[i], 'theta': d['TH'][i, 43:53], 'D': D[i, 42:52], 'NP': d['NP'][i, 42:52],
                      'dry': c['dry'][i, 42:52], 'dry_big': db[i, 42:52]}).round(4).to_string(index=False))
    return i


# ====================================================================== 図
def plots(d, c, X, F, S, PR, i272):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    y = d['y']
    rng = np.random.default_rng(0)
    St = S.set_index('id')

    def style(ax, axis='y'):
        ax.grid(axis=axis, color='#e6e4df', lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, k, nm in zip(axes, ['S01', 'S02'], ['N(減少のすべて)', 'NP(雨の直後3日の減少)']):
        for x0, cl, col in [(0, 1, C_HI), (1, 0, C_LO)]:
            v = F[k][y == cl]
            ax.boxplot([v], positions=[x0], widths=0.5, showfliers=False, medianprops=dict(color=INK), boxprops=dict(color=MUTED),
                       whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(x0 + rng.uniform(-.16, .16, len(v)), v, s=16, color=col, alpha=.8, edgecolor='white', linewidth=.5, zorder=3)
        ax.set_xticks([0, 1], [f'{n_}\n平均 {F[k][y == q].mean():.1f}日' for q, n_ in [(1, '多収'), (0, '低収')]])
        ax.set_title(f'{nm}\nAUC {St.auc[k]:.3f}、p {St.p[k]:.3f}', fontsize=10, loc='left', color=INK)
        style(ax)
    axes[0].set_ylabel('longstretch1(日)')
    fig.suptitle('段階55: N と NP の longstretch1(しきい値は圃場平均、点は圃場)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_longstretch_N_NP.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(6, 18, color='#f2dc8f', alpha=.35, lw=0)
    ax.text(12, 0.0012, '6〜18時', ha='center', fontsize=9, color=MUTED)
    for (nm, q), col in zip(PR.groupby('set', sort=False), ['#1f8f84', '#2a78d6', '#8f8d88']):
        ax.plot(q.hour, q.mean_change, color=col, lw=2, label=f'{nm}(n {q.n.iloc[0]}日)')
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel('当日の時刻(24 = 翌日0時)')
    ax.set_ylabel('0時からの θ の変化(平均)')
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    fig.suptitle('段階55: 1日の中の θ の下がり方(1時間データ)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_hourly_profile.png'), dpi=150)
    plt.close(fig)

    t = np.arange(1, T + 1)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, height_ratios=[1, 1.6, 1.3])
    for ax in axes:
        ax.axvspan(44.5, 49.5, color='#f2dc8f', alpha=.35, lw=0)
        style(ax)
    a = ap(d, t)[i272]
    axes[0].bar(t, a, color='#2a78d6', width=.8)
    axes[0].axhline(WET, color=MUTED, lw=.8, ls=':')
    axes[0].set_ylabel('降水量 APCPRA\n(mm/日)')
    for q in (45, 46):
        axes[0].text(q + (0.6 if q == 46 else 0), a[q - 1] + 1, f'{a[q - 1]:.1f}', ha='center', fontsize=8, color=INK)
    axes[0].margins(y=.15)
    axes[1].plot(t, d['R'][i272], color=INK, lw=2)
    up = d['D'][i272] > 0
    axes[1].scatter(t[up], d['R'][i272][up], marker='v', s=36, color=C_HI, zorder=3, label='θ が上がった日(元の雨の日)')
    axes[1].set_ylabel('θ(体積含水率)')
    axes[1].legend(frameon=False, fontsize=9, loc='lower right')
    N, NP = d['N'][i272], d['NP'][i272]
    db = c['dry_big'][i272]
    for q, col, nm in [(NP < 0, C_BAR, '雨の直後の減少(NP)'), (db, '#e34948', '乾いた日の大きな減少'),
                       (c['dry'][i272] & ~db, '#f0b3a6', '乾いた日の小さな減少')]:
        axes[2].bar(t[q], N[q], color=col, width=.8, label=nm)
    axes[2].axhline(N.mean(), color=INK, lw=1.2, ls='--', label='N の59日平均')
    axes[2].set_ylabel('N(減少)')
    axes[2].set_xlabel('開花後の日数')
    axes[2].legend(frameon=False, fontsize=9, loc='lower right')
    axes[2].set_xticks([1, 7, 14, 21, 28, 35, 42, 45, 49, 56, 59])
    fig.suptitle('段階55: 圃場272(2016年、低収)。45日目の雨で θ が上がらず、47〜49日目が乾いた日に分類される', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_field272.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    yy = np.arange(len(S))
    sig = S.p < .05
    ax.hlines(yy, .5, S.auc, color='#d9d7d1', lw=1.5)
    ax.scatter(S.auc[sig], yy[sig], s=60, color=C_HI, zorder=3, label='全体 AUC(p < 0.05)')
    ax.scatter(S.auc[~sig], yy[~sig], s=60, facecolor='white', edgecolor=C_HI, linewidth=1.6, zorder=3, label='全体 AUC(p ≥ 0.05)')
    ax.scatter(S.null_q95, yy, marker='|', s=160, color=INK, zorder=2, label='置換の95%点')
    ax.axvline(.5, color=MUTED, lw=.8)
    ax.set_yticks(yy, [f'{r.id}  {r.series}・{r.threshold}' for r in S.itertuples()], fontsize=9)
    for q, r in zip(yy, S.itertuples()):
        ax.text(.668, q, f'{r.auc:.3f}(p {r.p:.3f})', va='center', fontsize=8.5, color=INK)
    ax.set_xlim(.40, .73)
    ax.invert_yaxis()
    ax.set_xlabel('全体 AUC(1特徴 LR、置換1000回)')
    style(ax, 'x')
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.45, 1.06), ncol=3)
    fig.suptitle('段階55: S01〜S22 の AUC と置換の95%点(S06 と S07 は同じ値)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_auc.png'), dpi=150)
    plt.close(fig)


def part_perm(ids, jobs):
    """置換の計算だけを設定ごとに分けて行い、runs/ に保存する(計算は part_A と同じ。main が読み込む)。"""
    s52.N_JOBS = jobs
    d = load()
    F, _ = features(series(d, classify(d))[0])
    for k in ids:
        fn = os.path.join(RUNS, f'{k}.npz')
        if os.path.exists(fn):
            continue
        t0 = datetime.datetime.now()
        res = s52.single_lr(F[k], d['y'], d['sp'], d['Yp'], P)
        np.savez(fn, **res, v=F[k])
        log(f'  perm {k}: {(datetime.datetime.now() - t0).total_seconds():.0f} 秒(並列 {jobs})')


def part_main():
    t0 = datetime.datetime.now()
    log(f'\n######## --part main  {t0:%Y-%m-%d %H:%M}')
    d = load()
    c = classify(d)
    X, info = series(d, c)
    log(f'  N_base の b: 中央値 {np.median(info["b"]):.5f}、補った圃場 {info["n_base_filled"]}。共通のしきい値: ' +
        '、'.join(f'{k} {X[k].mean():.5f}' for k in X))
    F, TR = features(X)
    log(f'  S06 = S07 全120件: {np.array_equal(F["S06"], F["S07"])}')
    S = part_A(d, F, TR)
    log('')
    PR, B, hour = part_B(d, c)
    i272 = part_C(d, c, hour)
    plots(d, c, X, F, S, PR, i272)
    log(f'\n  完了 {datetime.datetime.now():%Y-%m-%d %H:%M}({(datetime.datetime.now() - t0).total_seconds() / 60:.1f} 分)')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['trial', 'perm', 'main'])
    a_.add_argument('--ids', default='', help='perm: カンマ区切りの設定')
    a_.add_argument('--jobs', type=int, default=12)
    o = a_.parse_args()
    if o.part == 'perm':
        part_perm(o.ids.split(','), o.jobs)
    else:
        {'trial': part_trial, 'main': part_main}[o.part]()
