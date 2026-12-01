"""
A008(AEXP-008): 減少と上昇量の非線形な関係を除いた N_post(Q-003、段階39 の続き)。

段階39 の NP_resid(NP − b_j × 上昇量、原点を通る直線)は残差と上昇量の相関が残っていた。
直線より柔らかい3通りの除き方で、NP の識別力が上昇量と切り離せるかを見る。
入力は段階39 の data/processed/stage39/post_days.csv(雨の直後の日ごとの d・r・j)から作る。
係数と階級は、ラベルを使わず120件すべての日で j ごとに決める(段階39 の NP_resid と同じ扱い)。
  NP_aff   d − (a_j + b_j r)(切片つきの最小二乗)
  NP_bin   d − mean(d | j, r の5分位の階級)
  NP_rank  j ごとの順位 (rank − 0.5)/n にした d を、順位の r に切片つきで回帰した残差
評価は段階39 と同じ(120件、make_splits(y, muniCd, 5, 20, 0)、MiniRocket 乱数0〜9、置換200回)。
基準の NP は段階39 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A008\\run_A008.py --part prep    (入力の作成と相関の確認、数秒)
  venv_rocket\\Scripts\\python auto\\stages\\A008\\run_A008.py --part trial   (乱数2・置換20・ブートストラップ100、確認だけ)
  venv_rocket\\Scripts\\python auto\\stages\\A008\\run_A008.py --part main    (本番)
出力: rocket/auto/outputs/A008/(試運転は trial/)、入力は rocket/auto/data/A008/
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = s39.NEW_DATA
O39 = s39.OUT_MAIN
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A008')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A008')
MAIN = ['NP_aff', 'NP_bin', 'NP_rank']
N_BIN = 5
NAMES = {'NP': 'N_post(基準、段階39 の保存済み)', 'NP_aff': 'NP − (a_j + b_j × 上昇量)(切片つき)',
         'NP_bin': 'NP − 上昇量の5分位の階級ごとの平均', 'NP_rank': '順位の NP − 順位の上昇量への回帰(切片つき)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


# ---------------------------------------------------------------- 入力
def resid_aff(g):
    A = np.column_stack([np.ones(len(g)), g.r.values])
    coef, *_ = np.linalg.lstsq(A, g.d.values, rcond=None)
    return g.d.values - A @ coef, {'a': coef[0], 'b': coef[1]}


def resid_bin(g):
    edges = np.quantile(g.r.values, np.linspace(0, 1, N_BIN + 1))
    b = np.clip(np.searchsorted(edges, g.r.values, side='right') - 1, 0, N_BIN - 1)
    mu = pd.Series(g.d.values).groupby(b).mean()
    return g.d.values - mu.reindex(b).values, {'edges': np.round(edges, 4).tolist(), 'bin_means': np.round(mu.values, 4).tolist(),
                                              'bin_n': np.bincount(b, minlength=N_BIN).tolist()}


def resid_rank(g):
    n = len(g)
    ud = (stats.rankdata(g.d.values) - 0.5) / n
    ur = (stats.rankdata(g.r.values) - 0.5) / n
    A = np.column_stack([np.ones(n), ur])
    coef, *_ = np.linalg.lstsq(A, ud, rcond=None)
    return ud - A @ coef, {'a': coef[0], 'b': coef[1]}


FUNCS = {'NP_aff': resid_aff, 'NP_bin': resid_bin, 'NP_rank': resid_rank}


def build(D, n, log):
    Xs, fits = {}, []
    for nm, fn in FUNCS.items():
        X = np.zeros((n, 59))
        res_all = np.full(len(D), np.nan)
        for j, g in D.groupby('j'):
            res, info = fn(g)
            res_all[g.index.values] = res
            fits.append({'config': nm, 'j': j, 'n_days': len(g), **{k: str(v) for k, v in info.items()},
                         'spearman_resid_r': stats.spearmanr(res, g.r)[0], 'pearson_resid_r': stats.pearsonr(res, g.r)[0]})
        assert np.isfinite(res_all).all()
        X[D.i.values, D.t.values - 1] = res_all
        Xs[nm] = X
        log(f'  {nm}: 日単位の残差と r の Spearman {stats.spearmanr(res_all, D.r)[0]:+.3f}(j ごと: '
            + '、'.join(f'{f["spearman_resid_r"]:+.3f}' for f in fits if f['config'] == nm) + ')')
    return Xs, pd.DataFrame(fits)


def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    D = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    n = len(meta)
    if n != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    d_np = NP[D.i.values, D.t.values - 1]
    maxdiff = np.abs(d_np - D.d.values).max()
    rebuilt = np.zeros_like(NP)
    rebuilt[D.i.values, D.t.values - 1] = d_np
    ok = np.array_equal(rebuilt, NP) and maxdiff < 1e-12
    log(f'  {n} 件(多収 {int(meta.y.sum())})、雨の直後の日 {len(D)} 日(j = 1・2・3: '
        f'{[int((D.j == j).sum()) for j in (1, 2, 3)]})。post_days の d と段階39 の NP_X.npy の差の最大 {maxdiff:.1e}'
        f'(CSV の丸め)、NP_X.npy の値を使い、雨の直後の日以外が0であることを確認 {ok}')
    assert ok
    D['d'] = d_np
    Xs, fit = build(D, n, log)
    fit.to_csv(os.path.join(out_dir, 'resid_fit.csv'), index=False, encoding='utf-8-sig')
    os.makedirs(NEW_DATA, exist_ok=True)
    for k, v in Xs.items():
        np.save(os.path.join(NEW_DATA, f'{k}_X.npy'), v[:, None, :])
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    # 圃場ごとの平均と上昇量の相関(段階39 の feature_corr と同じ形)
    E_rise = D.groupby('ev').r.first().groupby(D.groupby('ev').i.first()).mean()
    f = pd.DataFrame({'NP': s39.field_means(D, NP, n), **{k: s39.field_means(D, v, n) for k, v in Xs.items()}})
    f['NP_resid_s39'] = s39.field_means(D, np.load(os.path.join(D39, 'NP_resid_X.npy'))[:, 0, :], n)
    f['rise_ev'] = E_rise.reindex(range(n)).values
    cols = ['NP', 'NP_resid_s39'] + MAIN + ['rise_ev']
    rho = f[cols].corr(method='spearman')
    u = f[cols].groupby(meta.muniyear.values).transform(lambda c: (c.rank() - 0.5) / c.notna().sum())
    rho_w = u.corr()
    out = pd.concat([rho.assign(kind='Spearman(120件)'), rho_w.assign(kind='層内の正規化順位の Pearson(120件)')])
    out.index.name = 'feature'
    out.to_csv(os.path.join(out_dir, 'feature_corr.csv'), encoding='utf-8-sig')
    f.insert(0, 'year', meta.year.values)
    f.insert(0, 'field_id', meta.field_id.values)
    f.to_csv(os.path.join(out_dir, 'field_summaries.csv'), index=False, encoding='utf-8-sig')
    log('  [圃場ごとの雨の直後の日の平均と、イベントの上昇量の平均の相関(Spearman / 層内)]')
    for c in cols[:-1]:
        flag = '  ← |ρ| > 0.2(除き切れていない)' if abs(rho.loc[c, 'rise_ev']) > 0.2 else ''
        log(f'    {c}: {rho.loc[c, "rise_ev"]:+.3f} / {rho_w.loc[c, "rise_ev"]:+.3f}{flag}')
    log('  [圃場ごとの平均どうしの Spearman]')
    log(rho.round(3).to_string())
    for k, v in Xs.items():
        log(f'  {k}: 0でない日の割合 {np.mean(v != 0):.3f}、範囲 {v.min():+.4f}〜{v.max():+.4f}')


# ---------------------------------------------------------------- 評価
def load_np(seeds, meta, sp, log):
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)
    assert saved['tag']['seeds'] == list(range(10)) and saved['tag']['P'] == 200 and saved['tag']['n'] == len(meta)
    out = saved['out']
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    re = s6.eval_cached(s6.fold_features('minirocket', 0, X, sp[:10]), meta.y.values, sp[:10])
    f0 = out['folds'][0]
    ok = np.allclose(re.auc.values, f0.auc.values[:10], rtol=0, atol=1e-12)
    log(f'  段階39 の NP: 保存済みの結果を使う。乱数0の先頭10 fold の計算し直しが一致 {ok}')
    assert ok
    out = dict(out)
    out['S'] = out['S'][:len(seeds)]
    return out


def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['NP_aff'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm.loc[sm.config == 'NP', 'n_perm'] = 200
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    dd, boot = s39.diffs(res, [(nm, 'NP') for nm in MAIN], meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']) for nm in MAIN]).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False,
                                                                       encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値)')
    log(sm.drop(columns=['name', 'null_file']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
    # W・B(記述)
    rows = []
    for nm in ['NP'] + MAIN:
        r = {x['metric']: x for x in res[nm]['summary']}
        rows.append({'config': nm, **{t: r[t]['mean'] for t in ('W', 'B')},
                     **{f'q95_{t}': r[t].get('null_q95', np.nan) for t in ('W', 'B')},
                     **{f'p_{t}': r[t].get('p', np.nan) for t in ('W', 'B')}})
    wb = pd.DataFrame(rows)
    wb.to_csv(os.path.join(out_dir, 'wb_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[地域内 W・地域間 B(記述)]')
    log(wb.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A008({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0, 1], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 200, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
