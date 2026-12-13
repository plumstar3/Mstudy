"""
A077(AEXP-077): 気象だけの負の対照(Q-097、計算の前に plan_queue.md に記入)。

  WX    (主)開花日 + t(t = 1〜59、NP と同じ日)の圃場ごとのメッシュ気象 APCPRA・TMP_mea・GSR の3チャンネル。
        各チャンネルに MiniRocket(カーネルの乱数 k を共通)を学習 fold で fit し、特徴量を横に並べて
        StandardScaler(with_mean=False) → RidgeClassifierCV(A066 の LS2 と同じ作り方)
  FDOY  (参考)開花日の通日1個 → 学習 fold で標準化 → 同じ Ridge(カーネルの乱数に依らないので1回だけ)
分割は make_splits(y, muniCd, 5, 20, 0)、カーネルの乱数0〜9、置換 default_rng([97, i]) 1000回(2設定で共通)。
差 NP − WX・NP − FDOY は市町村単位のクラスターブートストラップ2000回(NP は段階39 の保存スコア)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A077/run_A077.py --part prep    (入力の作成と記述)
  venv_rocket/Scripts/python auto/stages/A077/run_A077.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A077/run_A077.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A077/(試運転は trial/)、入力は rocket/auto/data/A077/
"""
import argparse
import os
import pickle
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
WDB = os.path.join(ROOT_DIR, 'data', 'processed', 'weather_database_fieldid.db')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A077')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A077')
T = 59
CH = ['APCPRA', 'TMP_mea', 'GSR']


def load_meta():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    return meta


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と記述(ラベルを使わない) ====')
    meta = load_meta()
    flower = pd.to_datetime(meta.flower_date)
    con = sqlite3.connect(WDB)
    cols = [r[1] for r in con.execute('pragma table_info(weather_data)')]
    log(f'  weather_data の列: {cols}')
    ch = list(CH)
    if 'GSR' not in cols:
        ch[2] = 'SSD'
        log('  GSR が無いので SSD に替える')
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, {', '.join(ch)} from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    X = np.full((120, 3, T), np.nan)
    for i, r in meta.iterrows():
        days = pd.date_range(flower[i] + pd.Timedelta(days=1), periods=T)   # t = 1〜59
        try:
            g = w.loc[int(r.field_id)].reindex(days)
        except KeyError:
            continue
        X[i] = g[ch].values.T
    for c in range(3):
        n_miss = int(np.isnan(X[:, c]).sum())
        log(f'  {ch[c]}: 欠け(件×日) {n_miss} / {X[:, c].size}、全く無い件 {int(np.isnan(X[:, c]).all(1).sum())}、'
            f'平均 {np.nanmean(X[:, c]):.3f}、範囲 {np.nanmin(X[:, c]):.3f}〜{np.nanmax(X[:, c]):.3f}')
        if n_miss > 0.01 * X[:, c].size:
            raise SystemExit(f'{ch[c]} の欠けが1%を超えた。止めて記録する')
        if n_miss:
            # 欠けは件の中の線形補間(端は最も近い値)
            for i in np.flatnonzero(np.isnan(X[:, c]).any(1)):
                v = X[i, c]
                ok = ~np.isnan(v)
                X[i, c] = np.interp(np.arange(T), np.flatnonzero(ok), v[ok])
    fdoy = flower.dt.dayofyear.values.astype(float)

    # 記述: 同じ市町村×年の中で気象がどれだけ違うか
    g = meta.muniyear.to_numpy(dtype=str)
    rows = []
    for c in range(3):
        m = X[:, c].mean(1)
        tot = m.var()
        within = sum(((m[g == k] - m[g == k].mean()) ** 2).sum() for k in set(g)) / len(m)
        cors, same_series = [], 0
        npairs = 0
        for k in set(g):
            idx = np.flatnonzero(g == k)
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    u, v = X[idx[a], c], X[idx[b], c]
                    npairs += 1
                    same_series += int(np.allclose(u, v))
                    if u.std() > 0 and v.std() > 0:
                        cors.append(np.corrcoef(u, v)[0, 1])
        rows.append({'channel': ch[c], 'case_mean_var_total': tot, 'within_group_share': within / tot if tot > 0 else np.nan,
                     'within_group_pair_corr_mean': float(np.mean(cors)), 'within_group_pair_corr_min': float(np.min(cors)),
                     'n_within_pairs': npairs, 'n_identical_series_pairs': same_series})
    fd_within = meta.assign(f=fdoy).groupby('muniyear').f.std(ddof=0)
    desc = pd.DataFrame(rows)
    log('  [同じ市町村×年の中の気象の違い(ラベルなし)]')
    log(desc.round(4).to_string(index=False))
    log(f'  開花日の通日: 集団の中の SD の平均 {fd_within.mean():.2f} 日(最大 {fd_within.max():.2f})、'
        f'SD = 0 の集団 {int((fd_within == 0).sum())} / {len(fd_within)}')
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'WX_X.npy'), X)
    np.save(os.path.join(NEW_DATA, 'FDOY.npy'), fdoy)
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame({'channels': [','.join(ch)], 'fdoy_within_sd_mean': [fd_within.mean()],
                  'fdoy_within_sd_max': [fd_within.max()], 'n_groups_sd0': [int((fd_within == 0).sum())]}).to_csv(
        os.path.join(out_dir, 'input_desc_fdoy.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def _fdoy_fold(f, tr, te):
    mu, sd = f[tr].mean(), f[tr].std()
    sd = sd if sd > 0 else 1.0
    return ((f[tr] - mu) / sd)[:, None], ((f[te] - mu) / sd)[:, None]


def sk_fold_job(Ftr, Fte, tr, y, PI):
    """1特徴の fold は gram の固有値分解が退化して a39.fold_job と sklearn が合わないので、sklearn で直接解く。
    戻り値の形は a39.fold_job と同じ(sklearn との差 0、alpha 一致 True、学習し直し0)。"""
    alphas = a39.BASE_ALPHAS * len(tr)
    Yall = np.vstack([y[tr], y[PI][:, tr]])
    w = np.ones(len(tr))
    out = [a39.sk_fit(Ftr, Fte, Yall[j], w, alphas) for j in range(len(Yall))]
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out]) / len(tr), 0.0, True, 0


def collect(nm, res_folds, sp, y, PI, S_row):
    P = len(PI)
    Yall = np.vstack([y, y[PI]])
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res_folds)):
        S_row[r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    max_dev = max(x[2] for x in res_folds)
    al_ok = all(x[3] for x in res_folds)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'{nm}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
    row = {'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res_folds]),
           'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res_folds]),
           'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in res_folds)}
    return row, np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]


def evaluate(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ref_meta = load_meta()
    assert meta.field_id.equals(ref_meta.field_id) and meta.y.equals(ref_meta.y)
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    y = meta.y.values
    X = np.load(os.path.join(NEW_DATA, 'WX_X.npy'))
    fdoy = np.load(os.path.join(NEW_DATA, 'FDOY.npy'))
    assert X.shape == (120, 3, T) and not np.isnan(X).any()
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    s38.check_splits(meta, sp, log, '主 120件(分割の乱数0〜19)')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([97, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    ones = np.ones(len(y))

    # FDOY(乱数に依らない)
    feats = [_fdoy_fold(fdoy, tr, te) for r, f, tr, te in sp]
    rf = Parallel(n_jobs=s13.N_JOBS)(delayed(sk_fold_job)(Ftr, Fte, tr, y, PI)
                                    for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
    Sf = np.full((s6.N_REPEATS, len(y)), np.nan)
    row_f, null_f = collect('FDOY', rf, sp, y, PI, Sf)
    log(f'  FDOY: 全体 AUC {row_f["all_auc"]:.4f}  bacc {row_f["all_bacc"]:.4f}  alpha 上限 {row_f["alpha_at_max"]:.2f}')

    # WX
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, seed_rows = [], []
    for si, seed in enumerate(seeds):
        part = os.path.join(out_dir, f'partial_seed{seed}.pkl')
        tag = {'seed': seed, 'P': P}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            saved = pickle.load(open(part, 'rb'))
            log(f'  乱数{seed}: 途中結果を読み込んだ')
        else:
            t0 = time.time()
            fc = [s6.fold_features('minirocket', seed, X[:, c:c + 1, :], sp) for c in range(3)]
            feats = [(np.hstack([fc[c][k][0] for c in range(3)]), np.hstack([fc[c][k][1] for c in range(3)]))
                     for k in range(len(sp))]
            nfeat = feats[0][0].shape[1]
            del fc
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, ones, PI, 3 if si == 0 else 1)
                                              for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
            del feats
            Sx = np.full((s6.N_REPEATS, len(y)), np.nan)
            row, null = collect('WX', res, sp, y, PI, Sx)
            row.update({'config': 'WX', 'seed': seed, 'n_feat': nfeat})
            saved = {'tag': tag, 'S': Sx, 'null': null, 'row': row}
            pickle.dump(saved, open(part, 'wb'))
            log(f'  乱数{seed}: WX {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}'
                f'(置換 {row["alpha_at_max_perm"]:.2f})  特徴量 {nfeat}  学習し直し {row["n_redo_sklearn"]}  [{time.time() - t0:.0f}s]')
        S[si] = saved['S']
        nulls.append(saved['null'])
        seed_rows.append(saved['row'])
    per = pd.DataFrame(seed_rows)
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')

    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    ref = a39.load_ref(seeds)
    Sf_all = np.repeat(Sf[None], len(seeds), 0)
    res_all = {'WX': {'S': S, 'seed': seed_rows},
               'FDOY': {'S': Sf_all, 'seed': [dict(row_f, seed=s) for s in seeds]},
               'NP': ref}
    nulls_d = {'WX': np.mean(np.stack(nulls), 0), 'FDOY': null_f}
    rows = []
    for nm in ['WX', 'FDOY', 'NP']:
        a = np.mean([x['all_auc'] for x in res_all[nm]['seed']])
        C, Nn = s27.pair_sums(res_all[nm]['S'], meta, sp)
        r = {'config': nm, 'role': {'WX': '主', 'FDOY': '参考', 'NP': '基準(段階39 の保存値)'}[nm], 'auc': a,
             'seed_min': min(x['all_auc'] for x in res_all[nm]['seed']),
             'seed_max': max(x['all_auc'] for x in res_all[nm]['seed']),
             'bacc': np.mean([x['all_bacc'] for x in res_all[nm]['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in res_all[nm]['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm in nulls_d:
            null = nulls_d[nm]
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
        rows.append(r)
        log(f'  {nm}: AUC {a:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})'
            + (f'、帰無の平均 {r["null_mean"]:.4f}・95%点 {r["auc_null_q95"]:.4f}、p {r["p"]:.4f} '
               f'[Wilson {r["wilson_lo"]:.4f}, {r["wilson_hi"]:.4f}]' if 'p' in r else '')
            + f'、bacc {r["bacc"]:.4f}、alpha 上限 {r["alpha_at_max"]:.2f}、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')

    pairs = [('NP', 'WX'), ('NP', 'FDOY'), ('WX', 'FDOY')]
    dd, boot = s39.diffs(res_all, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    Sm = {k: res_all[k]['S'].mean(axis=(0, 1)) for k in ['NP', 'WX', 'FDOY']}
    cr = pd.DataFrame(Sm).corr()
    crs = pd.DataFrame(Sm).corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'score_corr.csv'), encoding='utf-8-sig')
    crs.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log('\n[OOF スコア(乱数・繰り返しの平均)の相関(記述)] Pearson\n' + cr.round(3).to_string()
        + '\nSpearman\n' + crs.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A077({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-097')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        evaluate(log, out_dir, [0], 20, 100)
    else:
        evaluate(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
