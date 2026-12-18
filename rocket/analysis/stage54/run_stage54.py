"""段階54: 大きな上昇の後に何が起きたか / MR_NP の A3 以外の情報(EXP-063、D-034、探索)。

すべて venv_rocket。リポジトリのルートから実行する。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage54\\run_stage54.py --part trial
      段階53の A3・U3・A_cnt・U_cnt の再現、イベントの数・3分類の件数(止める規則)、B の観測値の再現
  ... --part main
      F1〜F3 の1特徴 LR(置換200回、outputs/stage54/runs/ に保存して再開できる)、記述、CLR、B の置換、図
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
D38 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38')
D51 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage51')
O53 = os.path.join(ROCKET_DIR, 'outputs', 'stage53')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage54')
RUNS = os.path.join(OUT, 'runs')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(RUNS, exist_ok=True)

sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage53'))
import run_stage53 as s53  # noqa: E402  build・within_spearman・clr_models・within_auc(と s52・s46)

s52 = s53.s52
s46 = s53.s46
P = 200
K = 3
T = 59
FEATS = ['F1', 'F2', 'F3']
DESC = {'F1': '続いた割合(主、仮説: 多収で大きい)', 'F2': '停滞の割合(仮説: 低収で大きい)', 'F3': '途切れた割合(雨の降り方)'}
CLS = ['続いた', '途切れた', '停滞']
INK, MUTED = '#28251f', '#7a7770'
C_HI, C_LO = '#2a78d6', '#eb6834'
C_CLS = {'続いた': '#2a78d6', '途切れた': '#9a9890', '停滞': '#eb6834'}


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


# ====================================================================== イベント
def events(d):
    meta, NP, D, f = d['meta'], d['NP'], d['D'], d['f']
    c_p, c_np = d['thr_p'], d['thr_np']
    _, _, _, R, _, TH, _, _, _, _ = s52.load()
    ev = pd.read_csv(os.path.join(D38, 'rain_events.csv'), encoding='utf-8-sig')
    idx = {(r.field_id, r.year): i for i, r in meta.iterrows()}
    rain = D > 0                                   # rain[i, t-1] = 雨の日 t
    big_np = NP <= c_np                            # 大きな減少の日(段階53の A_cnt と同じ)
    n_eq = int((NP == c_np).sum())
    rows = []
    n_noin, n_late = 0, 0
    for r in ev.itertuples():
        i = idx[(r.field_id, r.year)]
        ts_, te_ = int(r.t_start), int(r.t_end)
        days_in = [t for t in range(max(ts_, 1), te_ + 1)]
        pmax = max((D[i, t - 1] for t in days_in), default=np.nan)
        if not days_in or not (np.nanmax([max(D[i, t - 1], 0) for t in days_in]) > c_p):
            if not days_in:
                n_noin += 1
            continue
        if te_ >= T - K + 1:                       # 57日目以降
            n_late += 1
            continue
        post = []
        for t in range(te_ + 1, te_ + K + 1):
            if rain[i, t - 1]:
                break
            post.append(t)
        cont = any(big_np[i, t - 1] for t in post)
        cls = '続いた' if cont else ('途切れた' if len(post) < K else '停滞')
        pre_lo = te_ - 7
        if pre_lo >= 1:
            n_pre = int(rain[i, pre_lo - 1:te_ - 1].sum())
            period = '雨の続く時期' if n_pre >= 3 else '乾いた時期'
        else:
            n_pre, period = np.nan, '不明'
        th_peak = TH[i, te_]
        th_base = TH[i, ts_ - 1] if ts_ - 1 >= 0 else np.nan
        th_k = [TH[i, te_ + k] for k in range(1, K + 1)]
        rise = th_peak - th_base
        rank = float((R[i] < th_peak).sum() + 0.5 * ((R[i] == th_peak).sum() - 1)) / (T - 1)
        rows.append({'field_id': r.field_id, 'year': r.year, 'i': i, 'y': int(meta.y[i]), 'muniyear': meta.muniyear[i],
                     't_start': ts_, 't_end': te_, 'max_P': max(pmax, 0), 'n_post_days': len(post),
                     **{f'NP_{k}': (NP[i, te_ + k - 1] if k <= len(post) else np.nan) for k in range(1, K + 1)},
                     'cls': cls, 'n_rain_pre7': n_pre, 'period': period, 'theta_base': th_base, 'theta_peak': th_peak,
                     **{f'theta_{k}': th_k[k - 1] for k in range(1, K + 1)}, 'peak_rank': rank,
                     'retain': (th_peak - th_k[-1]) / rise if (cls == '停滞' and np.isfinite(rise) and rise > 0) else np.nan})
    E = pd.DataFrame(rows)
    fb = []
    for i in range(len(meta)):
        e = E[E.i == i]
        nn = len(e)
        fb.append({'n_big_ev': nn, **{f'n_{c}': int((e.cls == c).sum()) for c in CLS},
                   'F1': (e.cls == '続いた').mean() if nn else np.nan, 'F2': (e.cls == '停滞').mean() if nn else np.nan,
                   'F3': (e.cls == '途切れた').mean() if nn else np.nan})
    F = pd.concat([f.reset_index(drop=True), pd.DataFrame(fb)], axis=1)
    F['R_mean'] = R.mean(1)
    info = dict(n_eq=n_eq, n_noin=n_noin, n_late=n_late, n_ev_all=len(ev), TH=TH, R=R)
    return E, F, info


def mr_rank_from(S, sp):
    from scipy.stats import rankdata
    Rk = np.full_like(S, np.nan)
    for r, f_, tr, te in sp:
        Rk[r, te] = (rankdata(S[r, te]) - 1) / (len(te) - 1)
    return Rk.mean(0)


def resid_auc(mr, a3, y, g):
    mrc, a3c = s46.center(mr, g), s46.center(a3, g)
    beta = float((mrc * a3c).sum() / (a3c ** 2).sum())
    return s53.within_auc(mrc - beta * a3c, y, g)[0], beta


def check_np_post(E, d):
    """イベントに割り当てた後の日 = NP が 0 でない日を含むか(NP の雨の直後の日の定義と同じか)の確認。"""
    NP = d['NP']
    ok = True
    for e in E.itertuples():
        for k in range(1, K + 1):
            v = getattr(e, f'NP_{k}')
            if np.isfinite(v):
                ok &= v <= 0
    return ok


# ====================================================================== 試運転
def part_trial():
    log(f'\n######## --part trial  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    log('\n==== 最初に ====')
    log('  import: 段階53の build(A3・U3・L3・U_cnt・A_cnt・MR_NP のスコア)・within_spearman・clr_models・within_auc、'
        '段階52の load・single_lr・pval・wilson・obs_only_auc、段階46の clr_fit・center')
    d = s53.build()
    f = d['f']
    f53 = pd.read_csv(os.path.join(O53, 'field_features.csv'), encoding='utf-8-sig')
    ok = all(np.allclose(f[k].values.astype(float), f53[k].values.astype(float), equal_nan=True)
             for k in ['A3', 'U3', 'L3', 'U_cnt', 'A_cnt', 'U3s', 'MR_NP_rank']) and (f.field_id.values == f53.field_id.values).all()
    log(f'  しきい値 c_P {d["thr_p"]:.5f}、c_NP {d["thr_np"]:.5f}(段階53と同じ計算)')
    log(f'  A3・U3・L3・U_cnt・A_cnt・U3s・MR_NP のスコアが outputs/stage53/field_features.csv と全120件で一致: {ok}')
    assert ok
    E, F, info = events(d)
    log(f'\n==== 大きな上昇のイベント ====')
    log(f'  段階38の雨のイベント {info["n_ev_all"]} 個のうち、大きな上昇のイベント {len(E) + info["n_late"]} 個'
        f'(窓の中に雨の日が無いイベント {info["n_noin"]} 個は対象外)。終わりの日が57日目以降で除いたもの {info["n_late"]} 個、使うもの {len(E)} 個')
    log(f'  NP がちょうど c_NP に等しい日: {info["n_eq"]} 日(NP ≤ c_NP と NP < c_NP の違いが出る日)')
    log(f'  後の日の NP がすべて ≤ 0: {check_np_post(E, d)}')
    for c, nm in [(1, '多収'), (0, '低収')]:
        v = F.loc[F.y == c, 'n_big_ev']
        log(f'  {nm}: 圃場ごとのイベント数 平均 {v.mean():.2f}・中央値 {v.median():.0f}・範囲 {v.min()}〜{v.max()}、0件の圃場 {int((v == 0).sum())}')
    n0 = int((F.n_big_ev == 0).sum())
    log(f'  イベントが0件の圃場: {n0}(止める規則: 10件を超えたら止める)')
    cnt = E.cls.value_counts()
    log('  3分類の全体の件数: ' + '、'.join(f'{c} {int(cnt.get(c, 0))}' for c in CLS) + '(止める規則: 停滞が20件未満なら止める)')
    log('  クラス別: ' + ' / '.join(f'{nm} ' + '、'.join(f'{c} {int(((E.y == cc) & (E.cls == c)).sum())}' for c in CLS)
                                     for cc, nm in [(1, '多収'), (0, '低収')]))
    log('  時期: ' + '、'.join(f'{k} {v}' for k, v in E.period.value_counts().items()))
    stop = n0 > 10 or int(cnt.get('停滞', 0)) < 20
    log(f'  止める規則に当たるか: {stop}')
    # B の観測値
    g = f.muniyear.values.astype(str)
    w, beta = resid_auc(f.MR_NP_rank.values, f.A3.values.astype(float), d['y'], g)
    rr = pd.read_csv(os.path.join(O53, 'residual_within_auc.csv'), encoding='utf-8-sig')
    w53 = float(rr.within_auc.iloc[2])
    log(f'\n  B の観測値: 残差の層の中の AUC {w:.4f}(b = {beta:.5f})、段階53 {w53:.4f}。一致 {np.isclose(w, w53)}')
    assert np.isclose(w, w53)
    S = np.stack([np.load(os.path.join(D51, 'scores', f'MR_NP_s{k}.npz'))['S'] for k in range(10)]).mean(0)   # (201, 20, n)
    w0, _ = resid_auc(mr_rank_from(S[0], d['sp']), f.A3.values.astype(float), d['y'], g)
    log(f'  段階51の S[0] から作り直した観測値 {w0:.4f}。置換のスコアの形 {S.shape}(S[1 + i] = 置換ラベル i)')
    t0 = datetime.datetime.now()
    s52.single_lr(F.F1.values.astype(float), d['y'], d['sp'], d['Yp'], 10)
    sec = (datetime.datetime.now() - t0).total_seconds()
    log(f'  所要時間の見込み: 1特徴 LR(置換10回){sec:.0f} 秒 → 置換200回 × 3特徴で約 {sec * 20 * 3 / 60:.1f} 分')
    return stop


# ====================================================================== 本番
def part_main():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    log(f'\n######## --part main  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    d = s53.build()
    y, sp, Yp = d['y'], d['sp'], d['Yp']
    E, F, info = events(d)
    g = F.muniyear.values.astype(str)
    obs = (F.flower_source == 'obs').values
    E.drop(columns='i').to_csv(os.path.join(OUT, 'events.csv'), index=False, encoding='utf-8-sig')
    log(f'  events.csv: {len(E)} 個')
    for k in FEATS:
        v = F[k]
        log(f'  {k}: 欠け 多収 {int(v[F.y == 1].isna().sum())}・低収 {int(v[F.y == 0].isna().sum())}')
    rows = []
    for k in FEATS:
        fn = os.path.join(RUNS, f'{k}.npz')
        if os.path.exists(fn):
            z = np.load(fn)
            res = {q: z[q] for q in z.files}
        else:
            t0 = datetime.datetime.now()
            res = s52.single_lr(F[k].values.astype(float), y, sp, Yp, P)
            np.savez(fn, **res)
            log(f'  {k}: 計算 {(datetime.datetime.now() - t0).total_seconds():.0f} 秒(置換 {P} 回)')
        a = float(np.nanmean(res['auc'][:, 0]))
        b = float(np.nanmean(res['bacc'][:, 0]))
        v = F[k].values.astype(float)
        vi = SimpleImputer(strategy='median').fit_transform(v[:, None])
        cf = float(LogisticRegression(C=1.0, max_iter=1000).fit(StandardScaler().fit_transform(vi), y).coef_.ravel()[0])
        null = np.nanmean(res['auc'][:, 1:], axis=0)
        nb = np.nanmean(res['bacc'][:, 1:], axis=0)
        p = s52.pval(null, a)
        lo, hi = s52.wilson(p, len(null))
        rows.append({'feature': k, 'desc': DESC[k], 'auc': a, 'auc_null_q95': float(np.quantile(null, .95)), 'p': p,
                     'n_perm': len(null), 'wilson_lo': lo, 'wilson_hi': hi, 'bacc': b, 'p_bacc': s52.pval(nb, b),
                     'coef_full': cf, 'direction': '多収で大きい' if cf > 0 else ('多収で小さい' if cf < 0 else '0'),
                     'frac_folds_same_sign': float(np.mean(np.sign(res['coefs']) == np.sign(cf))),
                     'mean_hi': float(np.nanmean(v[y == 1])), 'mean_lo': float(np.nanmean(v[y == 0])),
                     'median_hi': float(np.nanmedian(v[y == 1])), 'median_lo': float(np.nanmedian(v[y == 0])),
                     'n_missing_hi': int(np.isnan(v[y == 1]).sum()), 'n_missing_lo': int(np.isnan(v[y == 0]).sum()),
                     'auc_obs92': s52.obs_only_auc(v, y, sp, obs)})
    S = pd.DataFrame(rows)
    log('\n==== 1特徴 LR ====')
    log(S.drop(columns='desc').round(4).to_string(index=False))
    # 集団の向き
    both = F.groupby('muniyear').y.agg(lambda s: s.nunique() == 2)
    gd = []
    for k in FEATS:
        dd = []
        for mu in both[both].index:
            q = F[F.muniyear == mu]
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
    F['n_rain'] = F['n_rain'].astype(float)
    pairs = [(a_, b_) for a_ in FEATS for b_ in ['A3', 'A_cnt', 'U_cnt', 'n_rain', 'R_mean', 'n_big_ev']] + \
            [('F1', 'F2'), ('F1', 'F3'), ('F2', 'F3'), ('F1', 'MR_NP_rank')]
    CR = pd.DataFrame([dict(zip(['a', 'b', 'n', 'rho', 'rho_within'], (a_, b_) + s53.within_spearman(F, a_, b_))) for a_, b_ in pairs])
    CR.to_csv(os.path.join(OUT, 'corr.csv'), index=False, encoding='utf-8-sig')
    log('\n==== Spearman(全体・市町村×年の中で中心化した後) ====')
    log(CR.round(3).to_string(index=False))
    # 記述: クラス × 時期 × 分類
    es = []
    for per in ['全体', '雨の続く時期', '乾いた時期', '不明', 'ピークが上位3分の1']:
        if per == '全体':
            q = E
        elif per == 'ピークが上位3分の1':
            q = E[E.peak_rank >= 2 / 3]
        else:
            q = E[E.period == per]
        for c, nm in [(1, '多収'), (0, '低収')]:
            qq = q[q.y == c]
            row = {'subset': per, 'class': nm, 'n_events': len(qq), 'n_fields': qq.field_id.astype(str).add('_')
                   .add(qq.year.astype(str)).nunique()}
            for cl in CLS:
                row[f'pooled_{cl}'] = float((qq.cls == cl).mean()) if len(qq) else np.nan
                pf = qq.groupby(['field_id', 'year']).cls.apply(lambda s, cl=cl: (s == cl).mean())
                row[f'field_median_{cl}'] = float(pf.median()) if len(pf) else np.nan
                row[f'field_mean_{cl}'] = float(pf.mean()) if len(pf) else np.nan
            es.append(row)
    ES = pd.DataFrame(es)
    ES.to_csv(os.path.join(OUT, 'event_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n==== クラス × 時期 × 分類(イベントを合わせた割合 pooled、圃場ごとの値の中央値・平均、検定なし) ====')
    log(ES.round(3).to_string(index=False))
    st = E[E.cls == '停滞']
    log('\n  停滞のイベントの (θ_peak − θ_3)/(θ_peak − 直前の θ): ' + '、'.join(
        f'{nm} n {int(st[st.y == c].retain.notna().sum())}・中央値 {st[st.y == c].retain.median():.3f}・'
        f'四分位 [{st[st.y == c].retain.quantile(.25):.3f}, {st[st.y == c].retain.quantile(.75):.3f}]' for c, nm in [(1, '多収'), (0, '低収')]))
    log('  イベントの最大の P の中央値: ' + '、'.join(f'{nm} {E[E.y == c].max_P.median():.4f}' for c, nm in [(1, '多収'), (0, '低収')]) +
        '。分類別: ' + '、'.join(f'{cl} {E[E.cls == cl].max_P.median():.4f}' for cl in CLS))
    log('  後の日の数(打ち切り後)の分布: ' + '、'.join(f'{k}日 {v}' for k, v in E.n_post_days.value_counts().sort_index().items()))
    # CLR
    m = F[['A3', 'F1']].notna().all(axis=1).values
    CL, sdw = s53.clr_models(y[m], g[m], F.loc[m, ['A3', 'F1']].reset_index(drop=True),
                             [('A3 のみ', ['A3']), ('F1 のみ', ['F1']), ('A3 + F1', ['A3', 'F1'])])
    ys, gs = y[m], g[m]
    n_eff = int(sum((gs == s).sum() for s in np.unique(gs) if 0 < ys[gs == s].sum() < (gs == s).sum()))
    s_eff = int(sum(1 for s in np.unique(gs) if 0 < ys[gs == s].sum() < (gs == s).sum()))
    CL['n_used'], CL['n_strata_used'] = n_eff, s_eff
    CL.to_csv(os.path.join(OUT, 'clr.csv'), index=False, encoding='utf-8-sig')
    log(f'\n==== CLR(F1 がそろう {int(m.sum())} 件のうち両クラスがある層 {s_eff}・{n_eff} 件、層の中で標準化、p は参考) ====')
    log('  層の中の SD: ' + '、'.join(f'{c} {sdw[c]:.4g}' for c in ['A3', 'F1']))
    log(CL.round(4).to_string(index=False))
    a1 = CL[CL.model == 'A3 のみ'].coef.iloc[0]
    a2 = CL[(CL.model == 'A3 + F1') & (CL.term == 'A3')].coef.iloc[0]
    log(f'  A3 の係数 {a1:.4f} → F1 を入れて {a2:.4f}(比 {a2 / a1:.3f})。絶対値が半分以下か: {abs(a2) <= abs(a1) / 2}')
    # B
    S51 = np.stack([np.load(os.path.join(D51, 'scores', f'MR_NP_s{k}.npz'))['S'] for k in range(10)]).mean(0)
    a3 = F.A3.values.astype(float)
    w_obs, beta = resid_auc(F.MR_NP_rank.values, a3, y, g)
    nullB, betas = np.zeros(P), np.zeros(P)
    for i in range(P):
        nullB[i], betas[i] = resid_auc(mr_rank_from(S51[1 + i], sp), a3, Yp[i], g)
    pB = s52.pval(nullB, w_obs)
    loB, hiB = s52.wilson(pB, P)
    mr_null = np.array([s53.within_auc(mr_rank_from(S51[1 + i], sp), Yp[i], g)[0] for i in range(P)])
    w_mr = s53.within_auc(F.MR_NP_rank.values, y, g)[0]
    RB = pd.DataFrame([{'quantity': '残差(MR_NP − b × A3)の層の中の AUC', 'obs': w_obs, 'b_obs': beta, 'null_mean': nullB.mean(),
                        'null_q95': float(np.quantile(nullB, .95)), 'p': pB, 'n_perm': P, 'wilson_lo': loB, 'wilson_hi': hiB,
                        'null_b_mean': betas.mean()},
                       {'quantity': '参考: MR_NP のスコアそのものの層の中の AUC', 'obs': w_mr, 'b_obs': np.nan, 'null_mean': mr_null.mean(),
                        'null_q95': float(np.quantile(mr_null, .95)), 'p': s52.pval(mr_null, w_mr), 'n_perm': P,
                        'wilson_lo': np.nan, 'wilson_hi': np.nan, 'null_b_mean': np.nan}])
    RB.to_csv(os.path.join(OUT, 'residual_perm.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(RUNS, 'residual_null.npy'), nullB)
    log('\n==== B: MR_NP の残差の層の中の AUC の置換検定(段階51の置換スコア、置換ラベル i = 0〜199) ====')
    log(RB.round(4).to_string(index=False))
    S['counted'] = True
    S = pd.concat([S, pd.DataFrame([{'feature': 'B_resid', 'desc': '残差の層の中の AUC', 'auc': w_obs, 'p': pB,
                                     'auc_null_q95': float(np.quantile(nullB, .95)), 'n_perm': P, 'counted': True}])], ignore_index=True)
    S.to_csv(os.path.join(OUT, 'single_lr.csv'), index=False, encoding='utf-8-sig')
    log(f'\n  置換で p を出した比較 4 個(F1・F2・F3・B)、p < 0.05 は {int((S.p < 0.05).sum())} 個(偶然でも平均 0.2 個)')
    F.to_csv(os.path.join(OUT, 'field_features.csv'), index=False, encoding='utf-8-sig')
    plots(E, F, S, info)
    log(f'\n  完了 {datetime.datetime.now():%Y-%m-%d %H:%M}')


# ====================================================================== 図
def plots(E, F, S, info):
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

    # 1. 分類の割合(時期別、帯グラフ)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels, ypos = [], 0
    for per in ['全体', '雨の続く時期', '乾いた時期']:
        q0 = E if per == '全体' else E[E.period == per]
        for c, nm in [(1, '多収'), (0, '低収')]:
            q = q0[q0.y == c]
            left = 0
            for cl in CLS:
                w = (q.cls == cl).mean()
                ax.barh(ypos, w, left=left, color=C_CLS[cl], edgecolor='white', linewidth=2, height=0.7,
                        label=cl if ypos == 0 else None)
                if w > 0.06:
                    ax.text(left + w / 2, ypos, f'{w:.0%}', ha='center', va='center', color='white', fontsize=9)
                left += w
            labels.append(f'{per}・{nm}(n {len(q)})')
            ypos += 1
        ypos += 0.4
    yt = [0, 1, 2.4, 3.4, 4.8, 5.8]
    ax.set_yticks(yt, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('イベントの割合')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12), fontsize=9)
    for s_ in ['top', 'right']:
        ax.spines[s_].set_visible(False)
    fig.suptitle('段階54: 大きな上昇の後3日の分類(イベント単位、時期は直前7日の雨の日の数、不明は除く)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_event_class.png'), dpi=150)
    plt.close(fig)

    # 2. F1〜F3 のクラス別分布
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, k in zip(axes, FEATS):
        for x0, c, col in [(0, 1, C_HI), (1, 0, C_LO)]:
            v = F.loc[F.y == c, k].dropna().values
            ax.boxplot([v], positions=[x0], widths=0.5, showfliers=False, medianprops=dict(color=INK),
                       boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(x0 + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.8, zorder=3, edgecolor='white', linewidth=0.5)
        ax.set_xticks([0, 1], ['多収', '低収'])
        r = St.loc[k]
        ax.set_title(f'{k}: {DESC[k]}\nAUC {r.auc:.3f}、p {r.p:.3f}', fontsize=10, color=INK)
        ax.set_ylabel('圃場の中の割合')
        style(ax)
        ax.grid(axis='x', visible=False)
    fig.suptitle('段階54: 圃場ごとの F1〜F3 のクラス別の分布(点は圃場)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_F_dist.png'), dpi=150)
    plt.close(fig)

    # 3. イベント後の θ の平均の推移(θ − θ_peak を上昇量で割る、k = 0〜3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (c, nm) in zip(axes, [(1, '多収'), (0, '低収')]):
        for cl in CLS:
            q = E[(E.y == c) & (E.cls == cl)]
            rise = q.theta_peak - q.theta_base
            q = q[rise > 0]
            rise = rise[rise > 0]
            M = np.column_stack([np.zeros(len(q))] + [(q[f'theta_{k}'] - q.theta_peak) / rise for k in range(1, K + 1)])
            if not len(M):
                continue
            med = np.median(M, 0)
            ax.fill_between(range(K + 1), np.quantile(M, .25, 0), np.quantile(M, .75, 0), color=C_CLS[cl], alpha=0.15, lw=0)
            ax.plot(range(K + 1), med, color=C_CLS[cl], lw=2, marker='o', ms=5, label=f'{cl}(n {len(M)})')
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(K + 1), ['ピーク'] + [f'+{k}日' for k in range(1, K + 1)])
        ax.set_title(nm, fontsize=10, color=INK, loc='left')
        ax.legend(frameon=False, fontsize=9)
        style(ax)
    axes[0].set_ylabel('(θ − θ_peak) / (θ_peak − 直前の θ)')
    fig.suptitle('段階54: 大きな上昇の後の θ(中央値と四分位、上昇量で割った値。途切れたは次の雨の上昇を含む)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_theta_after.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['trial', 'main'], required=True)
    a = ap.parse_args()
    {'trial': part_trial, 'main': part_main}[a.part]()


if __name__ == '__main__':
    main()
