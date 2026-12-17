"""段階52: longstretch1 の頑健さ(A)と、雨の後の排水の速さ(B)(EXP-061、D-032、探索)。

すべて venv_rocket。リポジトリのルートから実行する。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage52\\run_stage52.py --part trial
      特徴量を作り、A0 が段階45・段階50と一致するか、B の使えるイベントの数を確かめる
      (使えるイベントが0件の圃場が20件を超えたら止める)
  ... --part main
      1特徴 LR(置換200回、特徴量ごとに outputs/stage52/runs/ に保存して再開できる)と、記述・CLR・図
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
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D38 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D51 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage51')
O45 = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
O50 = os.path.join(ROCKET_DIR, 'outputs', 'stage50')
TS = os.path.join(ROCKET_DIR, 'data', 'processed', 'soilmoisture_timeseries_fixed.csv')
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage52')
RUNS = os.path.join(OUT, 'runs')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(RUNS, exist_ok=True)

for sub in ('stage46', 'stage50'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', sub))
import run_stage46 as s46  # noqa: E402  clr_fit・lr_p・center(import 時に出力はしない)
import run_stage50 as s50  # noqa: E402  binary_mean・aeon_spans・longest_plain

T = 59
P = 200
J_LS = 7
N_JOBS = 16
MAX_MISSING_B = 20
DRY = 5
PERM_FEATS = ['A0', 'A1', 'A2', 'A3', 'B1', 'B2', 'B3']
DESC = {'A0': 'aeon の longstretch1(基準)', 'A1': '素直な数え方・1日目からの区間を除く(主)',
        'A2': '共通のしきい値・素直な数え方', 'A3': '共通のしきい値・1日目からの区間を除く',
        'A4': 'A1 + 59日目で終わる区間も除く(参考)',
        'A2s': 'A2 のしきい値を負の NP の中央値に(感度)', 'A3s': 'A3 のしきい値を負の NP の中央値に(感度)',
        'B1': '早い排水の割合 (θp − θ3)/(θp − θ5)(主)', 'B2': '上昇に対する3日間の減少 (θp − θ3)/(θp − θbase)',
        'B3': '半減の日数(5日超は6)'}
INK, MUTED = '#28251f', '#7a7770'
C_HI, C_LO = '#2a78d6', '#eb6834'


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


# ====================================================================== データ
def load():
    meta = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    y = meta.y.values.astype(int)
    NP = np.load(os.path.join(D43, 'X_NP.npy'))
    R = np.load(os.path.join(D43, 'X_R.npy'))
    D = np.load(os.path.join(D43, 'X_D.npy'))
    z = np.load(os.path.join(D43, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in zip(z['repeat'], z['fold'], z['test_mask'])]
    Yp = np.load(os.path.join(D43, 'perms.npy')).astype(int)
    lab = pd.read_csv(LABELED, encoding='utf-8-sig', dtype={'muniCd': str})
    m = meta.merge(lab[['field_id', 'year', 'flower_date', 'label_muniyear_median']], on=['field_id', 'year'], how='left')
    assert (m.label_muniyear_median == m.y).all()
    # θ(0) を fixed 版から
    ts = pd.read_csv(TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515]
    ts['date'] = pd.to_datetime(ts.date)
    ser = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    TH = np.full((len(meta), T + 1), np.nan)
    for i, r in m.iterrows():
        TH[i] = ser[(r.field_id, r.year)].reindex(pd.date_range(pd.Timestamp(r.flower_date), periods=T + 1)).values
    ok_r = np.allclose(TH[:, 1:], R)
    ok_d = np.allclose(np.diff(TH, axis=1), D)
    return meta, y, NP, R, D, TH, sp, Yp, ok_r, ok_d


# ====================================================================== A
def runs_of(b):
    """1 の区間 (開始, 終了) の一覧(0始まりの位置)。"""
    out, t = [], 0
    while t < len(b):
        if b[t]:
            s = t
            while t + 1 < len(b) and b[t + 1]:
                t += 1
            out.append((s, t))
        t += 1
    return out


def longest(b, drop_first=False, drop_last=False):
    rr = [(s, e) for s, e in runs_of(b) if not (drop_first and s == 0) and not (drop_last and e == len(b) - 1)]
    return float(max(e - s + 1 for s, e in rr)) if rr else np.nan


def features_A(NP, ls_saved):
    n = len(NP)
    thr_mean = float(NP.mean())
    thr_med = float(np.median(NP[NP < 0]))
    A = {k: np.full(n, np.nan) for k in ['A0', 'A0_re', 'A1', 'A2', 'A3', 'A4', 'A2s', 'A3s']}
    for i in range(n):
        x = NP[i]
        bf = (x - x.mean() > 0)
        bc = (x - thr_mean > 0)
        bs = (x - thr_med > 0)
        A['A0'][i] = ls_saved[i]
        A['A0_re'][i] = max(sp['stretch'] for sp in s50.aeon_spans(s50.binary_mean(x)))
        A['A1'][i] = longest(bf, drop_first=True)
        A['A2'][i] = longest(bc)
        A['A3'][i] = longest(bc, drop_first=True)
        A['A4'][i] = longest(bf, drop_first=True, drop_last=True)
        A['A2s'][i] = longest(bs)
        A['A3s'][i] = longest(bs, drop_first=True)
    return pd.DataFrame(A), thr_mean, thr_med


# ====================================================================== B
def features_B(meta, TH, D):
    ev = pd.read_csv(os.path.join(D38, 'rain_events.csv'), encoding='utf-8-sig')
    idx = {(r.field_id, r.year): i for i, r in meta.iterrows()}
    rows = []
    for r in ev.itertuples():
        i = idx[(r.field_id, r.year)]
        ts_, te_ = int(r.t_start), int(r.t_end)
        row = {'field_id': r.field_id, 'year': r.year, 'y': int(meta.y[i]), 't_start': ts_, 't_end': te_}
        reason = ''
        if ts_ < 1:
            reason = '最初の雨の日が窓より前'
        elif te_ + DRY > T:
            reason = f'ピーク後{DRY}日が窓の外'
        elif (D[i, te_:te_ + DRY] > 0).any():          # D[i, t-1] = Δθ(t)、t = te+1 … te+5
            reason = f'ピーク後{DRY}日以内に次の雨'
        if not reason:
            tp, tb = TH[i, te_], TH[i, ts_ - 1]
            tk = TH[i, te_ + 1:te_ + DRY + 1]
            row.update({'theta_base': tb, 'theta_peak': tp, **{f'theta_{k}': tk[k - 1] for k in range(1, DRY + 1)}})
            d5, rise = tp - tk[4], tp - tb
            row['B1'] = (tp - tk[2]) / d5 if d5 > 0 else np.nan
            row['B2'] = (tp - tk[2]) / rise if rise > 0 else np.nan
            if rise > 0:
                mid = (tp + tb) / 2
                hit = np.flatnonzero(tk <= mid)
                row['B3'] = float(hit[0] + 1) if len(hit) else 6.0
            else:
                row['B3'] = np.nan
            row['used'] = True
        else:
            row['used'] = False
        row['reason'] = reason
        rows.append(row)
    E = pd.DataFrame(rows)
    fb = []
    for i, r in meta.iterrows():
        e = E[(E.field_id == r.field_id) & (E.year == r.year) & E.used]
        fb.append({'B1': e.B1.median() if e.B1.notna().any() else np.nan,
                   'B2': e.B2.median() if e.B2.notna().any() else np.nan,
                   'B3': e.B3.median() if e.B3.notna().any() else np.nan,
                   'n_ev_used': int(len(e)), 'n_ev_B1': int(e.B1.notna().sum()) if len(e) else 0,
                   'n_ev_all': int(((E.field_id == r.field_id) & (E.year == r.year)).sum())})
    return E, pd.DataFrame(fb)


def build(log_it=True):
    meta, y, NP, R, D, TH, sp, Yp, ok_r, ok_d = load()
    F45 = np.load(os.path.join(O45, 'runs', 'a_features.npz'))['F'][:, J_LS]
    A, thr_mean, thr_med = features_A(NP, F45)
    E, B = features_B(meta, TH, D)
    f50 = pd.read_csv(os.path.join(O50, 'field_longstretch.csv'), encoding='utf-8-sig')
    s39 = pd.read_csv(os.path.join(D39, 'field_summaries.csv'), encoding='utf-8-sig')
    f = pd.concat([meta[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'flower_source']], A, B], axis=1)
    f = f.merge(f50[['field_id', 'year', 'longstretch1_aeon', 'run_start_day']], on=['field_id', 'year'], how='left')
    f = f.merge(s39[['field_id', 'year', 'RISE']], on=['field_id', 'year'], how='left')
    f['R_mean'] = R.mean(1)
    f['n_events'] = f.n_ev_all
    f['NP_mean'] = NP.mean(1)
    return dict(meta=meta, y=y, NP=NP, R=R, D=D, TH=TH, sp=sp, Yp=Yp, ok_r=ok_r, ok_d=ok_d, A=A, E=E, B=B, f=f,
                thr_mean=thr_mean, thr_med=thr_med)


# ====================================================================== 試運転
def part_trial():
    log(f'\n######## --part trial  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    log('\n==== 最初に: import と入力 ====')
    log('  import: 段階46の clr_fit・lr_p・center、段階50の binary_mean・aeon_spans(aeon の数え方の再現)。'
        'LR の評価は段階45の a_single_task と同じ構成をこのスクリプトに書いた(段階45のスクリプトは aeon を import するため、'
        'venv_rocket では import できない)。欠けを埋める SimpleImputer(median) を先頭に置いた(欠けの無い特徴量では何もしない)')
    d = build()
    f, E = d['f'], d['E']
    log(f'  θ(0〜59): θ(1〜59) が段階43の R と一致 {d["ok_r"]}、Δθ が段階43の D と一致 {d["ok_d"]}')
    assert d['ok_r'] and d['ok_d']
    log('  雨のイベントの定義(段階38の rain_events.csv): 雨の日 = Δθ > 0(t = −2〜59)。連続する雨の日を1つのイベントにまとめる'
        '(雨の日の間に1日でも雨でない日があれば別のイベント)。t_start・t_end は最初と最後の雨の日。雨の直後の日(最大3日、次の雨で打ち切り)が'
        '窓の中(t = 1〜59)に1日以上あるイベントだけが入っている(n_post_days ≥ 1)')
    log(f'  イベント {len(E)} 個(120件)。最初の雨の日が t ≤ 0 のもの {int((E.t_start < 1).sum())} 個')
    # A0
    ok_a0 = np.allclose(f.A0, f.A0_re) and np.allclose(f.A0, f.longstretch1_aeon)
    log(f'\n==== A ====')
    log(f'  A0(段階45の保存値)が aeon の数え方の再現(段階50の関数)と段階50の field_longstretch.csv に一致: {ok_a0}')
    assert ok_a0
    log(f'  共通のしきい値: 全120件・全日の NP の平均 {d["thr_mean"]:.5f}、感度: 負の NP の中央値 {d["thr_med"]:.5f}')
    for k in ['A0', 'A1', 'A2', 'A3', 'A4', 'A2s', 'A3s']:
        v = f[k]
        log(f'  {k}: 欠け 多収 {int(v[f.y == 1].isna().sum())}・低収 {int(v[f.y == 0].isna().sum())}、平均 多収 {v[f.y == 1].mean():.2f} / '
            f'低収 {v[f.y == 0].mean():.2f}、範囲 {v.min():.0f}〜{v.max():.0f}')
    log(f'  A1 と A0 が同じ値の圃場 {int((f.A1 == f.A0).sum())}、最長の区間が1日目から始まる圃場(段階50) '
        f'{int((f.run_start_day == 1).sum())}')
    # B
    log(f'\n==== B: 使えるイベント ====')
    log('  除いた理由ごとのイベント数: ' + '、'.join(f'{k or "使う"} {v}' for k, v in E.reason.value_counts().items()))
    u = E[E.used]
    log(f'  使うイベント {len(u)} 個のうち、θ_peak − θ_5 ≤ 0(B1 に使わない) {int(u.B1.isna().sum())} 個、'
        f'θ_peak − θ_base ≤ 0(B2・B3 に使わない) {int(u.B2.isna().sum())} 個')
    for c, nm in [(1, '多収'), (0, '低収')]:
        g = f[f.y == c]
        log(f'  {nm}: 圃場ごとの使えるイベントの数 平均 {g.n_ev_used.mean():.2f}・中央値 {g.n_ev_used.median():.0f}・'
            f'分布 {g.n_ev_used.value_counts().sort_index().to_dict()}、0件 {int((g.n_ev_used == 0).sum())}、B1 が欠け {int(g.B1.isna().sum())}')
    n0 = int((f.n_ev_used == 0).sum())
    nB1 = int(f.B1.isna().sum())
    log(f'  使えるイベントが0件の圃場 {n0}(B1 が欠け {nB1})、止める基準 {MAX_MISSING_B} を超えるか: {max(n0, nB1) > MAX_MISSING_B}')
    f.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    E.to_csv(os.path.join(OUT, 'event_drainage.csv'), index=False, encoding='utf-8-sig')
    if max(n0, nB1) > MAX_MISSING_B:
        log('  → 止める(本番には進まない)')
        sys.exit(2)
    # 段階45の A0 の再現(置換200回)
    t0 = datetime.datetime.now()
    res = single_lr(f.A0.values, d['y'], d['sp'], d['Yp'], P)
    a, null = res['auc'][:, 0].mean(), np.nanmean(res['auc'][:, 1:], axis=0)
    z = np.load(os.path.join(O45, 'runs', f'a_single_{J_LS:02d}.npz'))
    same = np.allclose(res['auc'], z['auc'][:, :P + 1], equal_nan=True)
    log(f'\n  A0 の1特徴 LR(置換200回): 全体 AUC {a:.4f}、p {pval(null, a):.4f}(段階45: 0.632・p 0.005)。fold × ラベルの AUC が'
        f'段階45の a_single_07.npz と一致 {same}。所要 {(datetime.datetime.now() - t0).total_seconds():.0f} 秒')
    assert same


# ====================================================================== 1特徴 LR
def lr_task(v, tr, te, Ylab):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    L = Ylab.shape[0]
    auc, bacc = np.full(L, np.nan), np.full(L, np.nan)
    coef0, S0 = np.nan, None
    F = v[:, None]
    for i in range(L):
        c = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        c.fit(F[tr], Ylab[i, tr])
        s, pd_ = c.decision_function(F[te]), c.predict(F[te]) == 1
        yt = Ylab[i, te]
        if 0 < yt.sum() < len(yt):
            auc[i] = roc_auc_score(yt, s)
        pos = yt == 1
        bacc[i] = np.nanmean([pd_[pos].mean() if pos.any() else np.nan, (~pd_[~pos]).mean() if (~pos).any() else np.nan])
        if i == 0:
            coef0, S0 = float(c[-1].coef_.ravel()[0]), s
    return auc, bacc, coef0, S0


def single_lr(v, y, sp, Yp, nP):
    from joblib import Parallel, delayed
    Ylab = np.vstack([y[None, :], Yp[:nP]])
    res = Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(lr_task)(v, tr, te, Ylab) for r, f_, tr, te in sp)
    S = np.full((20, len(y)), np.nan)
    for (r, f_, tr, te), q in zip(sp, res):
        S[r, te] = q[3]
    return {'auc': np.array([q[0] for q in res]), 'bacc': np.array([q[1] for q in res]),
            'coefs': np.array([q[2] for q in res]), 'S': S}


def pval(null, a):
    return (1 + np.sum(null >= a)) / (1 + len(null))


def wilson(p, n, zq=1.959964):
    c = (p + zq ** 2 / (2 * n)) / (1 + zq ** 2 / n)
    hw = zq * np.sqrt(p * (1 - p) / n + zq ** 2 / (4 * n * n)) / (1 + zq ** 2 / n)
    return c - hw, c + hw


def obs_only_auc(v, y, sp, obs):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = []
    for r, f_, tr, te in sp:
        tr2, te2 = tr[obs[tr]], te[obs[te]]
        yt = y[te2]
        if not (0 < yt.sum() < len(yt)):
            out.append(np.nan)
            continue
        c = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        c.fit(v[tr2, None], y[tr2])
        out.append(roc_auc_score(yt, c.decision_function(v[te2, None])))
    return float(np.nanmean(out))


# ====================================================================== 本番
def part_main():
    from scipy.stats import spearmanr
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    log(f'\n######## --part main  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = build()
    f, E, y, sp, Yp = d['f'], d['E'], d['y'], d['sp'], d['Yp']
    g = f.muniyear.values.astype(str)
    obs = (f.flower_source == 'obs').values
    rows = []
    for k in PERM_FEATS + ['A4', 'A2s', 'A3s']:
        nP = P if k in PERM_FEATS else 0
        fn = os.path.join(RUNS, f'{k}.npz')
        if os.path.exists(fn):
            z = np.load(fn)
            res = {q: z[q] for q in z.files}
        else:
            t0 = datetime.datetime.now()
            res = single_lr(f[k].values.astype(float), y, sp, Yp, nP)
            np.savez(fn, **res)
            log(f'  {k}: 計算 {(datetime.datetime.now() - t0).total_seconds():.0f} 秒(置換 {nP} 回)')
        a = float(np.nanmean(res['auc'][:, 0]))
        b = float(np.nanmean(res['bacc'][:, 0]))
        v = f[k].values.astype(float)
        vi = SimpleImputer(strategy='median').fit_transform(v[:, None])
        cf = float(LogisticRegression(C=1.0, max_iter=1000).fit(StandardScaler().fit_transform(vi), y).coef_.ravel()[0])
        row = {'feature': k, 'desc': DESC[k], 'permuted': nP > 0, 'auc': a, 'bacc': b,
               'n_missing_hi': int(np.isnan(v[y == 1]).sum()), 'n_missing_lo': int(np.isnan(v[y == 0]).sum()),
               'mean_hi': float(np.nanmean(v[y == 1])), 'mean_lo': float(np.nanmean(v[y == 0])),
               'median_hi': float(np.nanmedian(v[y == 1])), 'median_lo': float(np.nanmedian(v[y == 0])),
               'coef_full': cf, 'direction': '多収で大きい' if cf > 0 else ('多収で小さい' if cf < 0 else '0'),
               'frac_folds_same_sign': float(np.mean(np.sign(res['coefs']) == np.sign(cf))),
               'auc_obs92': obs_only_auc(v, y, sp, obs)}
        if nP:
            null = np.nanmean(res['auc'][:, 1:], axis=0)
            nb = np.nanmean(res['bacc'][:, 1:], axis=0)
            p = pval(null, a)
            lo, hi = wilson(p, len(null))
            row.update({'auc_null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': len(null), 'wilson_lo': lo,
                        'wilson_hi': hi, 'p_bacc': pval(nb, b)})
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, 'single_lr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 1特徴 LR ====')
    cols = ['feature', 'auc', 'auc_null_q95', 'p', 'wilson_lo', 'wilson_hi', 'bacc', 'p_bacc', 'direction', 'frac_folds_same_sign',
            'mean_hi', 'mean_lo', 'n_missing_hi', 'n_missing_lo', 'auc_obs92']
    log(S[cols].round(4).to_string(index=False))
    sel = S[S.permuted]
    log(f'  置換で p を出した比較 {len(sel)} 個、p < 0.05 は {int((sel.p < 0.05).sum())} 個(偶然でも平均 {0.05 * len(sel):.2f} 個)')
    # ---- 集団ごとの向き
    gd = []
    both = f.groupby('muniyear').y.agg(lambda s: s.nunique() == 2)
    for k in PERM_FEATS + ['A4', 'A2s', 'A3s']:
        dd = []
        for mu in both[both].index:
            q = f[f.muniyear == mu]
            hi, lo = q[q.y == 1][k].mean(), q[q.y == 0][k].mean()
            if np.isfinite(hi) and np.isfinite(lo):
                dd.append(hi - lo)
        dd = np.array(dd)
        gd.append({'feature': k, 'n_groups': len(dd), 'n_hi_larger': int((dd > 0).sum()), 'n_hi_smaller': int((dd < 0).sum()),
                   'n_equal': int((dd == 0).sum()), 'median_diff': float(np.median(dd)) if len(dd) else np.nan})
    GD = pd.DataFrame(gd)
    GD.to_csv(os.path.join(OUT, 'group_direction.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 集団ごとの「多収の平均 − 低収の平均」(両クラスがある集団) ====')
    log(GD.round(3).to_string(index=False))
    # ---- 相関
    mr = np.stack([np.load(os.path.join(D51, 'scores', f'MR_NP_s{k}.npz'))['S'][0] for k in range(10)])   # (10, 20, 120)
    mr_mean = mr.mean(axis=(0, 1))
    f['MR_NP_score'] = mr_mean
    pairs = [(b, a) for b in ['B1', 'B2', 'B3'] for a in ['A0', 'A1', 'R_mean', 'n_events', 'RISE', 'MR_NP_score']]
    pairs += [('A1', 'A0'), ('A2', 'A0'), ('A3', 'A0'), ('A0', 'MR_NP_score'), ('A1', 'MR_NP_score')]
    cr = []
    for a_, b_ in pairs:
        x, z_ = f[a_].values.astype(float), f[b_].values.astype(float)
        m = np.isfinite(x) & np.isfinite(z_)
        r_all = spearmanr(x[m], z_[m])[0]
        r_w = spearmanr(s46.center(x[m], g[m]), s46.center(z_[m], g[m]))[0]
        cr.append({'a': a_, 'b': b_, 'n': int(m.sum()), 'rho': r_all, 'rho_within': r_w})
    CR = pd.DataFrame(cr)
    CR.to_csv(os.path.join(OUT, 'corr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== Spearman(全体・市町村×年の中で中心化した後) ====')
    log(CR.round(3).to_string(index=False))
    # ---- CLR
    m = f.B1.notna().values
    yy, gg = y[m], g[m]
    raw = f.loc[m, ['A0', 'B1']].astype(float)
    C = pd.DataFrame({c: s46.center(raw[c].values, gg) for c in raw.columns})
    G = len(np.unique(gg))
    sdw = np.sqrt((C ** 2).sum(0) / (len(C) - G))
    Z = (C / sdw).values
    clr = []
    _, _, l0, _, _ = s46.clr_fit(yy, Z[:, :0], gg)
    for name, cols_ in [('A0 のみ', [0]), ('B1 のみ', [1]), ('A0 + B1', [0, 1])]:
        b, se, ll, conv, sc = s46.clr_fit(yy, Z[:, cols_], gg)
        for j, c in enumerate(cols_):
            others = [q for q in cols_ if q != c]
            _, _, ll_d, _, _ = s46.clr_fit(yy, Z[:, others], gg)
            stat, p = s46.lr_p(ll, ll_d, 1)
            clr.append({'model': name, 'term': ['A0', 'B1'][c], 'coef': b[j], 'se': se[j], 'OR': np.exp(b[j]),
                        'OR_lo': np.exp(b[j] - 1.959964 * se[j]), 'OR_hi': np.exp(b[j] + 1.959964 * se[j]),
                        'lr_stat': stat, 'p_lr_ref': p, 'converged': conv, 'n': int(m.sum()), 'n_strata': G})
    CL = pd.DataFrame(clr)
    CL.to_csv(os.path.join(OUT, 'clr.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== CLR(B1 がある {int(m.sum())} 件・{G} 層、層の中で標準化、p は参考) ====')
    log(f'  層の中の SD: A0 {sdw["A0"]:.4g}、B1 {sdw["B1"]:.4g}')
    log(CL.round(4).to_string(index=False))
    b_one = CL[(CL.model == 'A0 のみ')].coef.iloc[0]
    b_two = CL[(CL.model == 'A0 + B1') & (CL.term == 'A0')].coef.iloc[0]
    log(f'  A0 の係数 {b_one:.4f} → B1 を入れて {b_two:.4f}(比 {b_two / b_one:.3f})。絶対値が半分以下か: {abs(b_two) <= abs(b_one) / 2}')
    f.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    E.to_csv(os.path.join(OUT, 'event_drainage.csv'), index=False, encoding='utf-8-sig')
    plots(f, E, S)
    log(f'\n  完了 {datetime.datetime.now():%Y-%m-%d %H:%M}')


# ====================================================================== 図
def plots(f, E, S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    rng = np.random.default_rng(0)

    def strip(ax, k, title, ylabel):
        for x0, c, col in [(0, 1, C_HI), (1, 0, C_LO)]:
            v = f.loc[f.y == c, k].dropna().values
            ax.boxplot([v], positions=[x0], widths=0.5, showfliers=False,
                       medianprops=dict(color=INK), boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED),
                       capprops=dict(color=MUTED))
            ax.scatter(x0 + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.8, zorder=3, edgecolor='white',
                       linewidth=0.5)
        ax.set_xticks([0, 1], [f'多収(n={int(f.loc[f.y == 1, k].notna().sum())})', f'低収(n={int(f.loc[f.y == 0, k].notna().sum())})'])
        r = S.set_index('feature').loc[k]
        ax.set_title(f'{title}\nAUC {r.auc:.3f}' + (f'、p {r.p:.3f}' if r.permuted else ''), fontsize=10, color=INK)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', color='#e6e4df', lw=0.6)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    strip(axes[0], 'A1', 'A1: 1日目からの区間を除いた最長(主)', '日数')
    strip(axes[1], 'B1', 'B1: 早い排水の割合(主)', '(θp − θ3)/(θp − θ5)')
    strip(axes[2], 'B2', 'B2: 上昇に対する3日間の減少', '(θp − θ3)/(θp − θbase)')
    strip(axes[3], 'B3', 'B3: 半減の日数(6 = 5日超)', '日')
    fig.suptitle('段階52: A1・B1〜B3 のクラス別の分布(点は圃場、B は使えるイベントの中央値)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_dist.png'), dpi=150)
    plt.close(fig)

    # ピーク後の θ の推移
    u = E[E.used & (E.theta_peak - E.theta_base > 0)].copy()
    rise = (u.theta_peak - u.theta_base).values
    cur = np.column_stack([np.zeros(len(u))] + [((u[f'theta_{k}'] - u.theta_peak) / rise).values for k in range(1, 6)])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for c, col, nm in [(1, C_HI, '多収'), (0, C_LO, '低収')]:
        q = cur[u.y.values == c]
        med, lo, hi = np.median(q, 0), np.percentile(q, 25, 0), np.percentile(q, 75, 0)
        ax.fill_between(range(6), lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(range(6), med, color=col, lw=2, marker='o', ms=5, label=f'{nm}(イベント {len(q)} 個)')
    ax.axhline(-0.5, color=MUTED, lw=0.8, ls=':')
    ax.text(5.05, -0.5, '半減', va='center', fontsize=8, color=MUTED)
    ax.set_xlabel('ピーク(最後の雨の日)からの日数 k')
    ax.set_ylabel('(θ_k − θ_peak) / (θ_peak − θ_base)')
    ax.set_title('段階52: 雨の後の θ の下がり方(中央値、帯は四分位)', fontsize=10, color=INK, loc='left')
    ax.legend(frameon=False, fontsize=9)
    ax.grid(color='#e6e4df', lw=0.6)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_drainage_curve.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['trial', 'main'], required=True)
    a = ap.parse_args()
    {'trial': part_trial, 'main': part_main}[a.part]()


if __name__ == '__main__':
    main()
