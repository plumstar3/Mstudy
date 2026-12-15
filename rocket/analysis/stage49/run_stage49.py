"""
段階49: Catch22(catch24)の24特徴を1つずつ D・N に当てる(段階45 A の D・N 版、EXP-058、D-029、探索)。

  1. 変換: 段階43の Catch22Classifier と同じ設定で、D・N の全120件を1回だけ変換(×2・×0.5 も)
  2. 特徴の性質: 尺度によらないか・取りうる値の数・全件で一定か(一定の特徴は検定から外す)
  3. 1特徴ずつの LR(主): 置換200回
  4. 1つ抜き・RF の重要度(記述): 段階45と同じ、乱数0・1・2
  5. Spearman 相関(全体 / 市町村×年の中で中心化)と24特徴どうしの相関行列
  6. 3で p < 0.05 の特徴は置換1000回で p を出し直す(同じデータの中、独立した確認ではない)

入力・分割・置換は段階43の data/processed/stage43/ をそのまま使い、段階45の関数を import する。

実行(リポジトリのルートから、すべて venv_aeon):
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage49\\run_stage49.py --part trial    (段階45の NP の再現・所要時間)
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage49\\run_stage49.py --part main     (本番。特徴量ごとに保存し再開できる)
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage49\\run_stage49.py --part summary  (まとめと図だけ作り直す)
出力: rocket/outputs/stage49/
"""
import os
import sys

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage44'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage45'))
import run_stage43 as s43  # noqa: E402  (スレッド数の設定もここで入る)
import run_stage44 as s44  # noqa: E402
import run_stage45 as s45  # noqa: E402

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage49')
RUNS = os.path.join(OUT, 'runs')
O43 = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
O45 = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
INPUTS = ['D', 'N']
P_MAIN = 200
P_RECHECK = 1000
SEEDS = [0, 1, 2]
RHO_TH = 0.7          # D-025 のしきい値(D-029)
RHO_TH_ALT = 0.5      # 指示書の既定(記述だけ)
KNOWN = ['n_events', 'RISE_mean', 'N_mean', 'NP_mean', 'D_sum', 'R_mean']
KNOWN_JA = {'n_events': '雨のイベント数', 'RISE_mean': 'RISE の平均(上昇量)', 'N_mean': 'N の平均',
            'NP_mean': 'NP の平均', 'D_sum': 'D の和(θ59 − θ0)', 'R_mean': 'R の平均(水準)'}
REF = ['NP_longstretch1', 'NP_FirstMin_ac']
J_LS1 = 7     # SB_BinaryStats_mean_longstretch1
J_FMA = 3     # CO_FirstMin_ac


def run_file(k, j, P):
    return os.path.join(RUNS, f'single_{k}_{j:02d}_P{P}.npz')


def features(k, X, y):
    f = os.path.join(RUNS, f'features_{k}.npz')
    if os.path.exists(f):
        z = np.load(f)
        return z['F'], z['F2'], z['Fh']
    F = s45.c22_transform(X[k], y)
    F2 = s45.c22_transform(X[k] * 2.0, y)
    Fh = s45.c22_transform(X[k] * 0.5, y)
    np.savez(f, F=F, F2=F2, Fh=Fh)
    return F, F2, Fh


def single(k, F, j, y, sp, Yp, P, log=None, t0=None):
    f = run_file(k, j, P)
    if os.path.exists(f):
        z = np.load(f)
        return z['auc'], z['bacc'], z['coefs']
    auc, bacc, coefs = s45.a_single(F, j, y, sp, Yp, P)
    np.savez(f, auc=auc, bacc=bacc, coefs=coefs, P=P)
    if log is not None:
        log(f'    {k} {j:2d} {s45.c22_names()[j]}: 全体 AUC {np.nanmean(auc[:, 0]):.4f}(置換 {P} 回)  [{time.time() - t0:.0f} 秒]')
    return auc, bacc, coefs


# ====================================================================== 試運転
def part_trial(log):
    meta, y, X, sp, Yp = s43.load_data()
    log('\n==== 試運転(venv_aeon): 段階45の NP の1特徴 LR の再現と所要時間 ====')
    log('  import する関数: 段階45の c22_names・c22_transform・a_single・a_dropone・C22_DESC・Z_BEFORE・pval、'
        '段階43の load_data・fold_metrics(a_single の中)・open_log・_mpl・style、段階44の wilson。'
        '入力・分割・置換は段階43の data/processed/stage43/(D・N・NP・R の開花後1〜59日、120件)')
    t0 = time.time()
    F = s45.c22_transform(X['NP'], y)
    t_tf = time.time() - t0
    F45 = np.load(os.path.join(O45, 'runs', 'a_features.npz'))['F']
    log(f'  NP の変換 {t_tf:.1f} 秒。段階45の保存した特徴量と一致 {bool(np.allclose(F, F45, equal_nan=True))}')
    names = s45.c22_names()
    rows = []
    for j in [J_LS1, J_FMA]:
        t0 = time.time()
        auc, bacc, coefs = s45.a_single(F, j, y, sp, Yp, P_MAIN)
        w = time.time() - t0
        q = np.load(os.path.join(O45, 'runs', f'a_single_{j:02d}.npz'))
        same = bool(np.allclose(auc, q['auc'], equal_nan=True) and np.allclose(bacc, q['bacc'], equal_nan=True)
                    and np.allclose(coefs, q['coefs'], equal_nan=True))
        a = float(np.nanmean(auc[:, 0]))
        p = s45.pval(np.nanmean(auc[:, 1:], axis=0), a)
        log(f'  NP {names[j]}: 全体 AUC {a:.4f}、p {p:.4f}(置換 {P_MAIN} 回)、段階45の保存値と fold・置換まで一致 {same}  [{w:.1f} 秒]')
        rows.append({'item': f'single_NP_{j}', 'wall_s': w, 'P': P_MAIN})
    t0 = time.time()
    dauc, _, ok = s45.a_dropone(X['D'], s45.c22_transform(X['D'], y), y, sp[:20], [0])
    w = time.time() - t0
    z43 = np.load(os.path.join(O43, 'runs', 'catch22_D.npz'), allow_pickle=True)
    same = bool(np.allclose(dauc[0, :, 0], z43['fold_auc'][list(z43['seeds']).index(0), :20], atol=1e-12))
    log(f'  1つ抜き(D・乱数0・20 fold): {w:.1f} 秒。全特徴の fold の AUC が段階43と一致 {same}、変換とスコアが Catch22Classifier と一致 {ok}')
    rows.append({'item': 'drop_D_20fold', 'wall_s': w, 'P': 0})
    ws = float(np.mean([r['wall_s'] for r in rows[:2]]))
    est = (2 * 24 * ws + 2 * 3 * 5 * w + 4 * ws * P_RECHECK / P_MAIN + 2 * 30) / 3600
    log(f'  所要時間の見込み: 1特徴(置換200回)約 {ws:.1f} 秒 × 48、1つ抜き 約 {w * 15:.0f} 秒 × 2、'
        f'置換1000回の確かめ直し(4特徴と仮定)、変換を合わせて 約 {est:.2f} 時間')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'trial_timing.csv'), index=False, encoding='utf-8-sig')


# ====================================================================== 本番
def part_main(log):
    meta, y, X, sp, Yp = s43.load_data()
    os.makedirs(RUNS, exist_ok=True)
    names = s45.c22_names()
    log('\n==== 本番(venv_aeon) ====')
    for k in INPUTS:
        t0 = time.time()
        F, F2, Fh = features(k, X, y)
        nu = np.array([len(np.unique(F[:, j])) for j in range(24)])
        const = [names[j] for j in range(24) if nu[j] == 1]
        log(f'\n[{k}] 変換 {time.time() - t0:.0f} 秒。全件で一定の特徴(検定から外す): {const if const else "なし"}')
        t0 = time.time()
        for j in range(24):
            if nu[j] == 1:
                continue
            single(k, F, j, y, sp, Yp, P_MAIN, log, t0)
        fd = os.path.join(RUNS, f'dropone_{k}.npz')
        if not os.path.exists(fd):
            t0 = time.time()
            dauc, dimp, ok = s45.a_dropone(X[k], F, y, sp, SEEDS)
            np.savez(fd, auc=dauc, imp=dimp, ok=ok)
            log(f'  1つ抜き・重要度: 乱数 {SEEDS}、変換とスコアが Catch22Classifier と一致 {ok}  [{time.time() - t0:.0f} 秒]')
    # 確かめ直し
    log('\n[置換1000回の確かめ直し(200回で p < 0.05 の特徴)]')
    t0 = time.time()
    for k in INPUTS:
        F = features(k, X, y)[0]
        for j in range(24):
            f = run_file(k, j, P_MAIN)
            if not os.path.exists(f):
                continue
            q = np.load(f)
            a = float(np.nanmean(q['auc'][:, 0]))
            p = s45.pval(np.nanmean(q['auc'][:, 1:], axis=0), a)
            if p < 0.05:
                auc, _, _ = single(k, F, j, y, sp, Yp, P_RECHECK, log, t0)
                same = bool(np.allclose(auc[:, :P_MAIN + 1], q['auc'], equal_nan=True))
                log(f'      最初の200回が置換200回の計算と一致 {same}')
    summarize(log)


# ====================================================================== まとめ
def known_vars(meta, X):
    fs = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39', 'field_summaries.csv'), encoding='utf-8-sig')
    ev = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38', 'rain_events.csv'), encoding='utf-8-sig')
    assert np.array_equal(fs.field_id.values, meta.field_id.values) and np.array_equal(fs.year.values, meta.year.values)
    nev = meta[['field_id', 'year']].merge(ev.groupby(['field_id', 'year']).size().rename('n').reset_index(), how='left').n
    assert nev.notna().all()
    F45 = np.load(os.path.join(O45, 'runs', 'a_features.npz'))['F']
    return {'n_events': nev.values.astype(float), 'RISE_mean': fs.RISE.values.astype(float),
            'N_mean': X['N'][:, 0, :].mean(1), 'NP_mean': X['NP'][:, 0, :].mean(1),
            'D_sum': X['D'][:, 0, :].sum(1), 'R_mean': X['R'][:, 0, :].mean(1),
            'NP_longstretch1': F45[:, J_LS1], 'NP_FirstMin_ac': F45[:, J_FMA]}


def summarize(log):
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    meta, y, X, sp, Yp = s43.load_data()
    names = s45.c22_names()
    grp = meta.muniyear.values
    V = known_vars(meta, X)

    def cen(v):
        return v - pd.Series(v).groupby(grp).transform('mean').values

    def rho(a, b):
        if np.nanstd(a) == 0 or np.nanstd(b) == 0:
            return np.nan
        return float(spearmanr(a, b).statistic)

    log('\n==== まとめ ====')
    log('[既知の量どうしの Spearman(全体 / 市町村×年の中)]')
    vv = pd.DataFrame({f'{a}~{b}': [rho(V[a], V[b]), rho(cen(V[a]), cen(V[b]))]
                       for i, a in enumerate(KNOWN) for b in KNOWN[i + 1:]}, index=['all', 'within']).T
    log(vv.round(3).to_string())
    feat_rows, single_rows, drop_rows, rfi_rows, corr_rows, rec_rows = [], [], [], [], [], []
    for k in INPUTS:
        z = np.load(os.path.join(RUNS, f'features_{k}.npz'))
        F, F2, Fh = z['F'], z['F2'], z['Fh']
        for j, nm in enumerate(names):
            inv = bool(np.allclose(F[:, j], F2[:, j], rtol=1e-6, atol=1e-10) and np.allclose(F[:, j], Fh[:, j], rtol=1e-6, atol=1e-10))
            nu = int(len(np.unique(F[:, j])))
            feat_rows.append({'input': k, 'j': j, 'name': nm, 'desc': s45.C22_DESC[nm], 'z_normalised_before': nm in s45.Z_BEFORE,
                              'scale_invariant': inv, 'n_unique': nu, 'constant': nu == 1, 'n_zero': int(np.sum(F[:, j] == 0)),
                              'mean_hi': float(F[y == 1, j].mean()), 'mean_lo': float(F[y == 0, j].mean())})
        fe = pd.DataFrame([r for r in feat_rows if r['input'] == k])
        fe.to_csv(os.path.join(OUT, f'catch22_features_{k}.csv'), index=False, encoding='utf-8-sig')
        log(f'\n[{k} 特徴量の表]')
        log(fe[['j', 'name', 'z_normalised_before', 'scale_invariant', 'n_unique', 'constant', 'n_zero']].to_string(index=False))
        # 1特徴ずつ
        for j, nm in enumerate(names):
            f = run_file(k, j, P_MAIN)
            if not os.path.exists(f):
                single_rows.append({'input': k, 'j': j, 'name': nm, 'tested': False})
                continue
            q = np.load(f)
            auc, bacc, coefs = q['auc'], q['bacc'], q['coefs']
            a = float(np.nanmean(auc[:, 0]))
            null = np.nanmean(auc[:, 1:], axis=0)
            b = float(np.nanmean(bacc[:, 0]))
            nb = np.nanmean(bacc[:, 1:], axis=0)
            cf = float(LogisticRegression(C=1.0, max_iter=1000).fit(StandardScaler().fit_transform(F[:, [j]]), y).coef_.ravel()[0])
            p = s45.pval(null, a)
            lo, hi = s44.wilson(p, len(null))
            r = {'input': k, 'j': j, 'name': nm, 'tested': True, 'auc': a, 'auc_null_q95': float(np.quantile(null, .95)), 'p': p,
                 'n_perm': len(null), 'wilson_lo': lo, 'wilson_hi': hi, 'bacc': b, 'p_bacc': s45.pval(nb, b),
                 'coef_full': cf, 'direction': '多収で大きい' if cf > 0 else ('多収で小さい' if cf < 0 else '0'),
                 'frac_folds_same_sign': float(np.mean(np.sign(coefs) == np.sign(cf))) if cf != 0 else np.nan,
                 'scale_invariant': fe.scale_invariant[j]}
            fr = run_file(k, j, P_RECHECK)
            if os.path.exists(fr):
                q2 = np.load(fr)
                a2 = float(np.nanmean(q2['auc'][:, 0]))
                n2 = np.nanmean(q2['auc'][:, 1:], axis=0)
                p2 = s45.pval(n2, a2)
                l2, h2 = s44.wilson(p2, len(n2))
                r.update({'p_1000': p2, 'auc_null_q95_1000': float(np.quantile(n2, .95)), 'wilson_lo_1000': l2, 'wilson_hi_1000': h2})
                rec_rows.append({'input': k, 'j': j, 'name': nm, 'auc': a2, 'auc_same_as_200': bool(np.isclose(a, a2)),
                                 'p_200': p, 'p_1000': p2, 'auc_null_q95_1000': float(np.quantile(n2, .95)),
                                 'wilson_lo': l2, 'wilson_hi': h2, 'n_perm': len(n2)})
            single_rows.append(r)
        # 1つ抜き・重要度
        q = np.load(os.path.join(RUNS, f'dropone_{k}.npz'))
        dauc, imp = q['auc'], q['imp']
        full_seed = np.nanmean(dauc[:, :, 0], axis=1)
        z43 = np.load(os.path.join(O43, 'runs', f'catch22_{k}.npz'), allow_pickle=True)
        same43 = bool(np.allclose(full_seed, z43['seed_auc'], atol=1e-12))
        dr = []
        for j, nm in enumerate(names):
            ds = np.nanmean(dauc[:, :, j + 1], axis=1)
            dr.append({'input': k, 'j': j, 'name': nm, 'auc_full': float(full_seed.mean()), 'auc_drop': float(ds.mean()),
                       'decrease': float(full_seed.mean() - ds.mean()),
                       'decrease_by_seed': ' '.join(f'{x:.4f}' for x in full_seed - ds),
                       'n_seeds_decrease_pos': int(np.sum(full_seed - ds > 0))})
        dr = pd.DataFrame(dr).sort_values('decrease', ascending=False)
        dr['rank'] = np.arange(1, 25)
        drop_rows.append(dr)
        log(f'\n[{k} 1つ抜き(記述)] 全特徴の全体 AUC {full_seed.mean():.4f}(段階43の保存値と一致 {same43}、'
            f'変換とスコアの確認 {bool(q["ok"])})。低下の上位5: '
            + ', '.join(f'{r.name} {r.decrease:+.4f}' for r in dr.head(5).itertuples()))
        im = imp.mean(axis=(0, 1))
        rf = pd.DataFrame({'input': k, 'j': range(24), 'name': names, 'importance': im,
                           'importance_sd_over_seeds': imp.mean(axis=1).std(axis=0)}).sort_values('importance', ascending=False)
        rf['rank'] = np.arange(1, 25)
        rfi_rows.append(rf)
        # 相関
        for j, nm in enumerate(names):
            r = {'input': k, 'j': j, 'name': nm}
            for vn in KNOWN + REF:
                r[f'rho_{vn}'] = rho(F[:, j], V[vn])
                r[f'rho_{vn}_within'] = rho(cen(F[:, j]), cen(V[vn]))
            wk = [abs(r[f'rho_{v}_within']) for v in KNOWN]
            ak = [abs(r[f'rho_{v}']) for v in KNOWN]
            r['max_abs_rho_known_within'] = float(np.nanmax(wk)) if np.isfinite(wk).any() else np.nan
            r['argmax_known_within'] = KNOWN[int(np.nanargmax(wk))] if np.isfinite(wk).any() else ''
            r['max_abs_rho_known_all'] = float(np.nanmax(ak)) if np.isfinite(ak).any() else np.nan
            r['argmax_known_all'] = KNOWN[int(np.nanargmax(ak))] if np.isfinite(ak).any() else ''
            corr_rows.append(r)
        Rm = pd.DataFrame([[rho(F[:, a], F[:, b]) for b in range(24)] for a in range(24)], index=names, columns=names)
        Rm.to_csv(os.path.join(OUT, f'catch22_corr_matrix_{k}.csv'), encoding='utf-8-sig')
        strong = [(names[a], names[b], Rm.iloc[a, b]) for a in range(24) for b in range(a + 1, 24) if abs(Rm.iloc[a, b]) >= 0.9]
        log(f'[{k} 24特徴どうしの |ρ| ≥ 0.9 の組] {len(strong)} 組: '
            + '; '.join(f'{a_} ~ {b_} {r_:+.2f}' for a_, b_, r_ in strong))
    S = pd.DataFrame(single_rows)
    S.to_csv(os.path.join(OUT, 'catch22_single.csv'), index=False, encoding='utf-8-sig')
    pd.concat(drop_rows).to_csv(os.path.join(OUT, 'catch22_dropone.csv'), index=False, encoding='utf-8-sig')
    pd.concat(rfi_rows).to_csv(os.path.join(OUT, 'catch22_rf_importance.csv'), index=False, encoding='utf-8-sig')
    C = pd.DataFrame(corr_rows)
    C.to_csv(os.path.join(OUT, 'catch22_corr.csv'), index=False, encoding='utf-8-sig')
    R = pd.DataFrame(rec_rows)
    R.to_csv(os.path.join(OUT, 'recheck_1000.csv'), index=False, encoding='utf-8-sig')
    St = S[S.tested]
    for k in INPUTS:
        log(f'\n[{k} 1特徴ずつの LR(置換 {P_MAIN} 回、p は補正前)]')
        log(St[St.input == k].sort_values('auc', ascending=False)[
            ['j', 'name', 'auc', 'auc_null_q95', 'p', 'bacc', 'p_bacc', 'direction', 'frac_folds_same_sign', 'scale_invariant']
        ].round(4).to_string(index=False))
    if len(R):
        log('\n[置換1000回の確かめ直し]')
        log(R.round(4).to_string(index=False))
    # 読み方
    n_test = int(St.shape[0])
    sig = St[St.p < 0.05]
    log(f'\n[読み方(D-029)] 検定した比較 {n_test} 個(D {int((St.input == "D").sum())}・N {int((St.input == "N").sum())})、'
        f'置換200回で p < 0.05 は {len(sig)} 個(偶然でも平均 {0.05 * n_test:.1f} 個)')
    verdict = []
    for r in sig.itertuples():
        c = C[(C.input == r.input) & (C.j == r.j)].iloc[0]
        tag = f'{r.input}・{r.name}(AUC {r.auc:.3f}、p {r.p:.4f}'
        p2 = getattr(r, 'p_1000', np.nan)
        if np.isfinite(p2):
            tag += f'、1000回 p {p2:.4f}'
        tag += ')'
        if np.isfinite(p2) and p2 >= 0.05:
            verdict.append({'input': r.input, 'name': r.name, 'verdict': '候補から外す(200回では p < 0.05、1000回では届かなかった)',
                            'text': tag})
            continue
        mw, aw = c.max_abs_rho_known_within, c.max_abs_rho_known_all
        if mw >= RHO_TH:
            v = f'既知の量の言い換え(層の中で {KNOWN_JA[c.argmax_known_within]} と |ρ| {mw:.2f})'
        elif aw >= RHO_TH:
            v = (f'言い換えの可能性がある(層の中では最大 |ρ| {mw:.2f}〈{KNOWN_JA[c.argmax_known_within]}〉だが、'
                 f'全体では {KNOWN_JA[c.argmax_known_all]} と |ρ| {aw:.2f})')
        else:
            v = f'別の性質(層の中の最大 |ρ| {mw:.2f}〈{KNOWN_JA[c.argmax_known_within]}〉、全体の最大 {aw:.2f})'
        alt = ''
        if (mw >= RHO_TH_ALT) != (mw >= RHO_TH):
            alt = f'。しきい値0.5なら「言い換え」(記述)'
        verdict.append({'input': r.input, 'name': r.name, 'verdict': v + alt, 'text': tag})
    if not len(sig):
        log('  → D・N では単独で効く特徴は見つからなかった')
    for v in verdict:
        log(f'  → {v["text"]}: {v["verdict"]}')
    pd.DataFrame(verdict).to_csv(os.path.join(OUT, 'readings.csv'), index=False, encoding='utf-8-sig')
    # D・N・NP の表
    s45s = pd.read_csv(os.path.join(O45, 'catch22_single.csv'), encoding='utf-8-sig')
    hit = sorted(set(sig.name) | set(s45s.name[s45s.p < 0.05]), key=names.index)
    tab = []
    for nm in hit:
        r = {'name': nm}
        for k in INPUTS:
            q = St[(St.input == k) & (St.name == nm)]
            r[f'{k}_auc'] = float(q.auc.iloc[0]) if len(q) else np.nan
            r[f'{k}_p'] = float(q.p.iloc[0]) if len(q) else np.nan
            r[f'{k}_direction'] = q.direction.iloc[0] if len(q) else '一定'
        q = s45s[s45s.name == nm].iloc[0]
        r.update({'NP_auc': q.auc, 'NP_p': q.p, 'NP_direction': q.direction})
        tab.append(r)
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT, 'hits_by_input.csv'), index=False, encoding='utf-8-sig')
    log('\n[当たった特徴の D・N・NP(段階45)の表]')
    log(tab.round(4).to_string(index=False))
    if len(sig):
        log('\n[当たった特徴と既知の量・NP の2特徴との Spearman(全体 / 層の中)]')
        cc = []
        for r in sig.itertuples():
            c = C[(C.input == r.input) & (C.j == r.j)].iloc[0]
            cc.append({'feature': f'{r.input}・{r.name}', **{f'{v}': f'{c[f"rho_{v}"]:+.2f} / {c[f"rho_{v}_within"]:+.2f}' for v in KNOWN + REF}})
        log(pd.DataFrame(cc).to_string(index=False))
    plot(St, s45s)


def plot(St, s45s):
    plt = s43._mpl()
    names = s45.c22_names()
    order = s45s.sort_values('auc').name.tolist()
    fig, axs = plt.subplots(1, 3, figsize=(16, 8.5), sharey=True)
    yy = np.arange(len(order))
    for ax, k in zip(axs, ['D', 'N', 'NP']):
        if k == 'NP':
            q = s45s.set_index('name').reindex(order)
            ttl = 'NP(段階45の保存値)'
        else:
            q = St[St.input == k].set_index('name').reindex(order)
            ttl = {'D': '一階差分 D = Δθ', 'N': '減少方向のみ N = min(Δθ, 0)'}[k]
        ok = q.auc.notna().values
        col = [s43.C_RED if (o and p < 0.05) else s43.MUTED for o, p in zip(ok, q.p.fillna(1))]
        ax.barh(yy[ok], (q.auc - 0.5).values[ok], left=0.5, color=np.array(col, dtype=object)[ok], height=0.7)
        ax.plot(q.auc_null_q95.values[ok], yy[ok], '|', color=s43.INK, ms=10, mew=1.5, label='置換の95%点')
        for i in np.flatnonzero(~ok):
            ax.text(0.505, i, '全件で一定(検定なし)', va='center', fontsize=7.5, color=s43.MUTED)
        for i in np.flatnonzero(ok):
            r = q.iloc[i]
            ax.text(max(r.auc, r.auc_null_q95) + 0.005, i, f'p={r.p:.3f}{" ↑" if r.coef_full > 0 else " ↓"}', va='center',
                    fontsize=7, color=s43.INK)
        ax.axvline(0.5, color=s43.MUTED, lw=0.8)
        ax.set_xlim(0.3, 0.75)
        ax.set_title(ttl, loc='left', fontsize=10, color=s43.INK)
        ax.set_xlabel('全体 AUC(1特徴だけの LR)')
        s43.style(ax)
    axs[0].set_yticks(yy, order, fontsize=7.5)
    axs[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('段階49: Catch22 の24特徴を1つずつ(赤 = 補正前 p < 0.05、↑ = 多収で大きい、置換200回。並びは NP の AUC 順)',
                 fontsize=11.5, color=s43.INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, 'fig_catch22_single.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['trial', 'main', 'summary'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    log, fh = s43.open_log(os.path.join(OUT, 'run_log.txt'), append=True)
    t0 = time.time()
    log(f'\n######## 段階49 --part {args.part}  {time.strftime("%Y-%m-%d %H:%M:%S")}  Python {sys.version.split()[0]}  '
        f'({sys.executable})  並列数 {s43.N_JOBS}')
    if args.part == 'trial':
        part_trial(log)
    elif args.part == 'main':
        part_main(log)
    else:
        summarize(log)
    log(f'--part {args.part} の時間 {time.time() - t0:.0f} 秒')
    fh.close()


if __name__ == '__main__':
    main()
