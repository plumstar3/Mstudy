"""
段階40: N_post はどの時期の情報が効いているか — 窓の外/中を0にした比較(EXP-049、D-020)。

雨の直後の減少 NP(長さ59、列 c = 開花後 t = c + 1 日目)を、系列の長さを変えずに
  A_Wi  窓 Wi の外を0(その時期だけで当たるか)
  B_Wi  窓 Wi の中を0(その時期を消すと下がるか)
にして、段階39と同じ MiniRocket で評価する(W1 = 1〜14、W2 = 15〜34、W3 = 35〜59)。
補助: 窓ごとの NP の平均(3個)+ LogisticRegression、幅15日のスライディング窓(置換なし)。
参考: 1次差分 D の B(置換なし)、開花日が実測の件だけでの A(置換なし)。設定は docs/decisions.md の D-020。

実行:
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage40\\run_stage40.py --part prep    (入力の作成と確認)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage40\\run_stage40.py --part trial   (確認だけ)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage40\\run_stage40.py --part main    (本番)
出力: rocket/outputs/stage40/(試運転は outputs/stage40/trial/)、入力は rocket/data/processed/stage40/
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
for st in ['stage38', 'stage39']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', st))
import run_stage38 as s38  # noqa: E402
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s6, s13, s27, s29 = s38.s6, s38.s13, s38.s27, s38.s29
O39 = s39.OUT_MAIN
NEW_DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage40')
OUT_MAIN = os.path.join(ROCKET_DIR, 'outputs', 'stage40')
WIN = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}
SLIDE = [(a, a + 14) for a in range(1, 42, 5)] + [(45, 59)]
A_CFG = [f'A_{w}' for w in WIN]
B_CFG = [f'B_{w}' for w in WIN]
NAMES = {'NP_full': 'NP(窓の操作なし、段階39)', **{f'A_{w}': f'NP、{w}(t = {a}〜{b})の外を0' for w, (a, b) in WIN.items()},
         **{f'B_{w}': f'NP、{w}(t = {a}〜{b})の中を0' for w, (a, b) in WIN.items()}}
s38.NAMES.update(NAMES)
COL = {'A': '#2a78d6', 'B': '#eb6834', 'NP_full': '#52514e'}
INK, MUTED = s6.INK, s6.MUTED
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def inmask(a, b):
    m = np.zeros(59, bool)
    m[a - 1:b] = True          # 列 c = t − 1
    return m


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    Dt, E, NP, P, meta = s39.day_table(log)
    TH, meta2 = s38.load_cases()
    th, ok = s38.theta_ext(TH, meta2)
    assert ok and np.array_equal(meta2.field_id.values, meta.field_id.values)
    D = s29.first_diff(th[:, 3:][:, None, :])[:, 0, :]          # 列 c = Δθ(c + 1) = θ(c + 1) − θ(c)
    ok1 = np.array_equal(P, np.maximum(D, 0.0))
    nz = NP != 0
    ok2 = np.array_equal(NP[nz], D[nz]) and (NP <= 0).all()
    log(f'  確認 日数の対応(列 c = 開花後 t = c + 1 日目、Δθ(t) = θ(t) − θ(t−1)): P = max(D, 0) {ok1}、NP の0でない値 = D の同じ位置の値 {ok2}。'
        f'雨の直後の日の表の t は 1〜{Dt.t.max()}(最小 {Dt.t.min()})')
    assert ok1 and ok2 and Dt.t.min() >= 1 and Dt.t.max() <= 59
    rows = []
    for w, (a, b) in list(WIN.items()) + [(f'S{a}-{b}', (a, b)) for a, b in SLIDE]:
        cnt = (NP[:, a - 1:b] != 0).sum(1)
        ev = Dt[(Dt.t >= a) & (Dt.t <= b)].groupby('i').ev.nunique().reindex(range(len(meta)), fill_value=0).values
        rain = (P[:, a - 1:b] > 0).sum(1)
        z = cnt == 0
        rows.append({'window': w, 't_from': a, 't_to': b, 'n_days': b - a + 1, 'np_nonzero_mean': cnt.mean(),
                     'np_nonzero_min': cnt.min(), 'np_nonzero_max': cnt.max(), 'events_mean': ev.mean(), 'events_min': ev.min(),
                     'events_max': ev.max(), 'rain_days_mean': rain.mean(), 'no_np_hi': int((z & (meta.y == 1)).sum()),
                     'no_np_lo': int((z & (meta.y == 0)).sum()),
                     'np_mean_hi': NP[meta.y.values == 1, a - 1:b].mean(), 'np_mean_lo': NP[meta.y.values == 0, a - 1:b].mean()})
    we = pd.DataFrame(rows)
    we.to_csv(os.path.join(out_dir, 'window_events.csv'), index=False, encoding='utf-8-sig')
    log('  [窓ごとの NP が0でない日数・雨のイベント数(雨の直後の日が窓にあるイベント)・窓に NP が無い圃場]')
    log(we.round(3).to_string(index=False))
    os.makedirs(NEW_DATA, exist_ok=True)
    X = {'NP_full': NP, 'D_full': D}
    for w, (a, b) in WIN.items():
        m = inmask(a, b)
        X[f'A_{w}'] = NP * m
        X[f'B_{w}'] = NP * ~m
        X[f'DB_{w}'] = D * ~m
    for a, b in SLIDE:
        m = inmask(a, b)
        X[f'SA_{a}_{b}'] = NP * m
        X[f'SB_{a}_{b}'] = NP * ~m
    for k, v in X.items():
        np.save(os.path.join(NEW_DATA, f'{k}_X.npy'), v[:, None, :])
    # 窓ごとのスカラー特徴量
    F = pd.DataFrame({'field_id': meta.field_id, 'year': meta.year, 'muniyear': meta.muniyear, 'y': meta.y})
    for w, (a, b) in WIN.items():
        F[f'NP_{w}'] = NP[:, a - 1:b].mean(1)
        F[f'P_{w}'] = P[:, a - 1:b].mean(1)
    F.to_csv(os.path.join(NEW_DATA, 'window_means.csv'), index=False, encoding='utf-8-sig')
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    for k in ['NP', 'P']:
        c = [f'{k}_{w}' for w in WIN]
        log(f'  窓ごとの {k} の平均の Spearman 相関:\n' + F[c].corr(method='spearman').round(3).to_string())
    plot_dist(F, out_dir)


def plot_dist(F, out_dir):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    rng = np.random.default_rng(0)
    for ax, (w, (a, b)) in zip(axs, WIN.items()):
        for k, (yy, col, lab) in enumerate([(1, '#2a78d6', '多収'), (0, '#eb6834', '低収')]):
            v = F.loc[F.y == yy, f'NP_{w}'].values
            ax.boxplot([v], positions=[k], widths=0.5, showfliers=False, medianprops={'color': INK})
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=col, alpha=0.6, lw=0)
        ax.set_xticks([0, 1], ['多収', '低収'])
        ax.set_title(f'{w}(開花後 {a}〜{b} 日)', loc='left', fontsize=10.5, color=INK)
        s6.style(ax)
    axs[0].set_ylabel('窓の NP の平均(0の日も含む)')
    fig.suptitle('段階40: 窓ごとの雨の直後の減少の平均(120件、多収・低収別)', fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, 'fig_window_means.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 評価の部品
def eval_noperm(X, meta, sp, seeds):
    """置換なしの評価(乱数ごとの全体 AUC・bacc・alpha と、テストのスコア S)。"""
    y = meta.y.values
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    per = []
    for si, seed in enumerate(seeds):
        feats = s6.fold_features('minirocket', seed, X, sp)
        auc, bac, al = [], [], []
        for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats):
            clf = s6.RidgeNTrain().fit(Ftr, y[tr])
            dec = clf.decision_function(Fte)
            S[si, r, te] = dec
            auc.append(roc_auc_score(y[te], dec) if len(np.unique(y[te])) == 2 else np.nan)
            bac.append(balanced_accuracy_score(y[te], clf.predict(Fte)))
            al.append(np.isclose(clf.alpha_ / len(tr), s6.BASE_ALPHAS[-1]))
        per.append({'seed': seed, 'all_auc': np.nanmean(auc), 'all_bacc': np.mean(bac), 'alpha_at_max': np.mean(al)})
    return {'seed': per, 'S': S}


def load39_np(meta, sp, seeds, X, log):
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)
    assert saved['tag']['seeds'] == list(range(10)) and saved['tag']['P'] == 200 and saved['tag']['n'] == len(meta)
    out = dict(saved['out'])
    re = s6.eval_cached(s6.fold_features('minirocket', 0, X, sp[:10]), meta.y.values, sp[:10])
    f0 = out['folds'][0]
    ok = np.allclose(re.auc.values, f0.auc.values[:10], rtol=0, atol=1e-12) and \
        np.allclose(re.bacc.values, f0.bacc.values[:10], rtol=0, atol=1e-12)
    log(f'  NP_full: 段階39の保存済みの結果を使う。乱数0の先頭10 fold の計算し直しが一致 {ok}')
    assert ok
    out['S'] = out['S'][:len(seeds)]
    out['seed'] = out['seed'][:len(seeds)]
    return out


def row_perm(nm, res, family, null_file):
    r = {x['metric']: x for x in res['summary']}
    a, b = r['all_auc'], r['all_bacc']
    return {'family': family, 'config': nm, 'n': a['n'], 'n_seeds': a['n_seeds'], 'n_perm': a['n_perm'], 'auc': a['mean'],
            'seed_min': a['seed_min'], 'seed_max': a['seed_max'], 'null_mean': a['null_mean'], 'auc_null_q95': a['null_q95'],
            'p_auc': a['p'], 'bacc': b['mean'], 'bacc_null_q95': b['null_q95'], 'p_bacc': b['p'],
            'alpha_at_max': a.get('alpha_at_max'), 'null_file': null_file}


def row_noperm(nm, res, family, n):
    v = pd.DataFrame(res['seed'])
    return {'family': family, 'config': nm, 'n': n, 'n_seeds': len(v), 'auc': v.all_auc.mean(), 'seed_min': v.all_auc.min(),
            'seed_max': v.all_auc.max(), 'bacc': v.all_bacc.mean(), 'alpha_at_max': v.alpha_at_max.mean()}


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, P_lr, n_boot, slide):
    log(f'\n==== 評価(乱数 {seeds}、置換 MiniRocket {P} 回・LR {P_lr} 回、ブートストラップ {n_boot} 回、スライディング窓 {len(slide)} 個) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    L = lambda k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy'))  # noqa: E731
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '120件')
    res, rows = {}, []
    t0 = time.time()
    res['NP_full'] = load39_np(meta, sp, seeds, L('NP_full'), log)
    rows.append(row_perm('NP_full', res['NP_full'], '基準', os.path.join(O39, 'null_NP.npy')))
    # ---- 主の解析1
    log('\n[主の解析1: A(窓の外を0)・B(窓の中を0)、置換あり]')
    for nm in A_CFG + B_CFG:
        res[nm] = s38.run_mr(nm, L(nm), meta, sp, seeds, P, log, out_dir)
        rows.append(row_perm(nm, res[nm], 'A' if nm.startswith('A') else 'B', os.path.join(out_dir, f'null_{nm}.npy')))
    sm = pd.DataFrame(rows)
    for fam in ['A', 'B']:
        m = sm.family == fam
        sm.loc[m, 'p_holm'] = s27.holm(sm.loc[m, 'p_auc'].values)
    log(f'  [{time.time() - t0:.0f}s]')
    # ---- 補助: スライディング窓・D・実測開花日(置換なし)
    log('\n[補助: スライディング窓(置換なし)]')
    extra = []
    for a, b in slide:
        for kind in ['SA', 'SB']:
            nm = f'{kind}_{a}_{b}'
            res[nm] = eval_noperm(L(nm), meta, sp, seeds)
            r = row_noperm(nm, res[nm], 'スライディング ' + ('A' if kind == 'SA' else 'B'), len(meta))
            r.update({'t_from': a, 't_to': b, 't_center': (a + b) / 2})
            extra.append(r)
            log(f'  {nm}: 全体 AUC {r["auc"]:.3f}(乱数 {r["seed_min"]:.3f}〜{r["seed_max"]:.3f})、alpha 上限 {r["alpha_at_max"]:.2f}')
    if slide:   # eval_noperm が eval_cached と同じ値になるかの確認(最初の窓、乱数0)
        a, b = slide[0]
        ref = s6.eval_cached(s6.fold_features('minirocket', seeds[0], L(f'SA_{a}_{b}'), sp), meta.y.values, sp)
        ok = np.isclose(ref.auc.mean(), res[f'SA_{a}_{b}']['seed'][0]['all_auc'], rtol=0, atol=1e-12)
        log(f'  確認 置換なしの評価 = eval_cached(SA_{a}_{b}、乱数{seeds[0]}): {ok}')
        assert ok
    log(f'  [{time.time() - t0:.0f}s]')
    log('\n[参考: 1次差分 D の B(置換なし)]')
    for nm in ['D_full'] + [f'DB_{w}' for w in WIN]:
        res[nm] = eval_noperm(L(nm), meta, sp, seeds)
        r = row_noperm(nm, res[nm], '参考 D', len(meta))
        extra.append(r)
        log(f'  {nm}: 全体 AUC {r["auc"]:.3f}(乱数 {r["seed_min"]:.3f}〜{r["seed_max"]:.3f})、alpha 上限 {r["alpha_at_max"]:.2f}')
    obs = (meta.flower_source == 'obs').values
    mo = meta[obs].reset_index(drop=True)
    spo = make_splits(mo.y.values, mo.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    log(f'\n[参考: 開花日が実測の {len(mo)} 件(多収 {int(mo.y.sum())} / 低収 {int((1 - mo.y).sum())})だけ、置換なし]')
    s38.check_splits(mo, spo, log, '実測開花日')
    reso = {}
    for nm in ['NP_full'] + A_CFG:
        reso[nm] = eval_noperm(L(nm)[obs], mo, spo, seeds)
        r = row_noperm(f'obs_{nm}', reso[nm], '参考 実測開花日', len(mo))
        extra.append(r)
        log(f'  obs_{nm}: 全体 AUC {r["auc"]:.3f}(乱数 {r["seed_min"]:.3f}〜{r["seed_max"]:.3f})、alpha 上限 {r["alpha_at_max"]:.2f}')
    log(f'  [{time.time() - t0:.0f}s]')
    # ---- 主の解析2: スカラー特徴量 + LR
    log('\n[主の解析2(補助): 窓ごとの平均 + LogisticRegression(C = 1)、置換あり]')
    F = pd.read_csv(os.path.join(NEW_DATA, 'window_means.csv'), encoding='utf-8-sig')
    lr_rows, coef_rows = [], []
    for k in ['NP', 'P']:
        sets = [(f'LR_{k}_all3', [f'{k}_{w}' for w in WIN])] + [(f'LR_{k}_{w}', [f'{k}_{w}']) for w in WIN]
        for nm, cols in sets:
            out = s38.run_baseline(nm, F[cols].to_numpy(float), meta, sp, P_lr, len(seeds), log, out_dir)
            r = {x['metric']: x for x in out['summary']}
            lr_rows.append({'family': f'LR {k}' + ('(参考)' if k == 'P' else ''), 'config': nm, 'features': '+'.join(cols),
                            'n': len(meta), 'n_perm': P_lr, 'auc': r['all_auc']['mean'], 'auc_null_q95': r['all_auc']['null_q95'],
                            'p_auc': r['all_auc']['p'], 'bacc': r['all_bacc']['mean'], 'p_bacc': r['all_bacc']['p']})
            res[nm] = out
        est = s5_lr().fit(F[[f'{k}_{w}' for w in WIN]].to_numpy(float), meta.y.values)
        for w, c in zip(WIN, est[-1].coef_[0]):
            coef_rows.append({'family': f'LR {k}', 'feature': f'{k}_{w}', 'std_coef_all3': c})
        for w in WIN:
            e1 = s5_lr().fit(F[[f'{k}_{w}']].to_numpy(float), meta.y.values)
            coef_rows.append({'family': f'LR {k}', 'feature': f'{k}_{w}', 'std_coef_single': e1[-1].coef_[0][0]})
    lr = pd.DataFrame(lr_rows)
    for fam in lr.family.unique():
        m = (lr.family == fam) & ~lr.config.str.endswith('all3')
        lr.loc[m, 'p_holm_single'] = s27.holm(lr.loc[m, 'p_auc'].values)
    co = pd.DataFrame(coef_rows).groupby(['family', 'feature'], as_index=False).first()
    rho = pd.concat([F[[f'{k}_{w}' for w in WIN]].corr(method='spearman').assign(family=k) for k in ['NP', 'P']])
    with open(os.path.join(out_dir, 'scalar_lr.csv'), 'w', encoding='utf-8-sig', newline='') as fh:
        fh.write('# AUC\n')
        lr.to_csv(fh, index=False)
        fh.write('\n# 全件で当てはめた標準化係数(StandardScaler → LR C = 1)\n')
        co.to_csv(fh, index=False)
        fh.write('\n# 窓ごとの平均の Spearman 相関\n')
        rho.to_csv(fh)
    log(lr.round(4).to_string(index=False))
    log(co.round(4).to_string(index=False))
    # ---- 差
    pairs = [(a, 'NP_full') for a in A_CFG + B_CFG] + [('A_W2', 'A_W1'), ('A_W3', 'A_W1'), ('A_W3', 'A_W2')]
    pairs += [(f'{k}_{a}_{b}', 'NP_full') for a, b in slide for k in ['SA', 'SB']]
    d_main, boot = s39.diffs(res, pairs, meta, sp, n_boot, '120件')
    d_D, boot_D = s39.diffs(res, [(f'DB_{w}', 'D_full') for w in WIN] + [('D_full', 'NP_full')], meta, sp, n_boot, '120件 D')
    d_o, boot_o = s39.diffs(reso, [(a, 'NP_full') for a in A_CFG], mo, spo, n_boot, '実測開花日')
    d_o['comparison'] = 'obs: ' + d_o.comparison
    dd = pd.concat([d_main, d_D, d_o], ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat([boot, boot_D, boot_o]).to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    # ---- 保存
    ex = pd.DataFrame(extra)
    allsm = pd.concat([sm, ex], ignore_index=True)
    allsm['name'] = allsm.config.map(lambda c: NAMES.get(c, ''))
    allsm['above_q95'] = allsm.auc > allsm.auc_null_q95
    cols = ['family', 'config', 'name', 'n', 'n_seeds', 'n_perm', 'auc', 'seed_min', 'seed_max', 'null_mean', 'auc_null_q95',
            'p_auc', 'p_holm', 'above_q95', 'bacc', 'bacc_null_q95', 'p_bacc', 'alpha_at_max', 't_from', 't_to', 't_center']
    allsm = allsm.reindex(columns=cols + ['null_file'])
    allsm[cols].to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    sc = ex[ex.family.str.startswith('スライディング')].copy()
    if len(sc):
        sc['kind'] = sc.config.str[:2]
        dm = d_main.set_index('comparison')
        sc['diff_vs_full'] = [dm.loc[f'{c} − NP_full', 'point_fold_mean'] for c in sc.config]
        sc['diff_q025'] = [dm.loc[f'{c} − NP_full', 'boot_q025'] for c in sc.config]
        sc['diff_q975'] = [dm.loc[f'{c} − NP_full', 'boot_q975'] for c in sc.config]
        sc.to_csv(os.path.join(out_dir, 'sliding_curve.csv'), index=False, encoding='utf-8-sig')
        plot_slide(sc, res, out_dir)
    pd.concat([pd.DataFrame(res[n]['seed']).assign(config=n) for n in res if 'seed' in res[n]]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ]')
    log(allsm[cols[:-3]].drop(columns=['name']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
    plot_auc(allsm[allsm.family.isin(['基準', 'A', 'B'])].reset_index(drop=True), out_dir)


def s5_lr():
    return s38.s5.lr()


def plot_auc(s, out_dir):
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, r in s.iterrows():
        nl = np.load(r.null_file)[:, 1]
        vp = ax.violinplot([nl[np.isfinite(nl)]], positions=[i], widths=0.7, showextrema=False)
        for b in vp['bodies']:
            b.set_facecolor('#d8d6cf')
            b.set_alpha(0.8)
        ax.hlines(r.auc_null_q95, i - 0.3, i + 0.3, color=s6.C_RED, lw=2, ls='--')
        ax.scatter(i, r.auc, s=70, color=COL.get(r.family, COL['NP_full']), zorder=3)
        lab = f'{r.auc:.3f}\np={r.p_auc:.3f}' + (f'\nHolm {r.p_holm:.3f}' if pd.notna(r.p_holm) else '')
        ax.text(i + 0.12, r.auc + 0.01, lab, fontsize=8, color=INK)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=':')
    ax.axvline(0.5, color=MUTED, lw=0.6)
    ax.axvline(3.5, color=MUTED, lw=0.6)
    ax.set_ylim(0.28, 0.80)
    lab = ['NP_full'] + [f'A_{w}\n(外を0)' for w in WIN] + [f'B_{w}\n(中を0)' for w in WIN]
    ax.set_xticks(range(len(s)), lab, fontsize=9)
    ax.set_ylabel('全体 AUC')
    ax.set_title('点 = 観測(乱数平均)、灰 = 置換の帰無分布、赤の破線 = 95%点。W1 = 開花後1〜14日、W2 = 15〜34日、W3 = 35〜59日',
                 loc='left', fontsize=10, color=INK)
    s6.style(ax)
    fig.suptitle('段階40: NP の窓の外/中を0にした全体 AUC(120件)', fontsize=12.5, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out_dir, 'fig_auc_null.png'), dpi=150)
    plt.close(fig)


def plot_slide(sc, res, out_dir):
    full = np.mean([x['all_auc'] for x in res['NP_full']['seed']])
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    for kind, lab in [('SA', 'A: 窓の外を0(その窓だけ)'), ('SB', 'B: 窓の中を0(その窓を消す)')]:
        g = sc[sc.kind == kind].sort_values('t_center')
        col = COL['A'] if kind == 'SA' else COL['B']
        axs[0].plot(g.t_center, g.auc, 'o-', color=col, label=lab)
        axs[1].plot(g.t_center, g.diff_vs_full, 'o-', color=col, label=lab)
        axs[1].fill_between(g.t_center, g.diff_q025, g.diff_q975, color=col, alpha=0.15, lw=0)
    axs[0].axhline(full, color=COL['NP_full'], lw=1.2, ls='--', label=f'NP_full {full:.3f}')
    axs[0].axhline(0.5, color=MUTED, lw=0.8, ls=':')
    axs[1].axhline(0, color=MUTED, lw=0.8)
    for ax in axs:
        for a, b in WIN.values():
            ax.axvline(b + 0.5, color=MUTED, lw=0.5, ls=':')
        ax.set_xlabel('窓の中心(開花後の日数、幅15日)')
        s6.style(ax)
    axs[0].set_ylabel('全体 AUC')
    axs[1].set_ylabel('NP_full との差(帯 = ブートストラップ95%区間)')
    axs[0].legend(frameon=False, fontsize=9)
    axs[0].set_title('全体 AUC(置換なし、記述)', loc='left', fontsize=10.5, color=INK)
    axs[1].set_title('NP_full との差(多重比較の補正なし、記述)', loc='left', fontsize=10.5, color=INK)
    fig.suptitle('段階40: 幅15日のスライディング窓(点線 = W1・W2・W3 の境目)', fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, 'fig_sliding_curve.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', nargs='+', default=['prep'], choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    trial = 'trial' in args.part
    out_dir = os.path.join(OUT_MAIN, 'trial') if trial else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    append = 'main' in args.part and 'prep' not in args.part
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'a' if append else 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'段階40({" ".join(args.part)})  並列数 {s13.N_JOBS}  設定は D-020')
    docs = open(os.path.join(ROCKET_DIR, 'docs', 'experiments.md'), encoding='utf-8').read()
    log(f'確認 EXP-049 が docs/experiments.md に無い: {"## EXP-049" not in docs}')
    if 'prep' in args.part:
        part_prep(log, OUT_MAIN)
    if trial:
        part_eval(log, out_dir, [0, 1], 20, 20, 100, SLIDE[:2])
    if 'main' in args.part:
        part_eval(log, out_dir, list(range(10)), 200, 1000, 2000, SLIDE)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
