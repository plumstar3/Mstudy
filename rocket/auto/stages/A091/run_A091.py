"""
A091(AEXP-091): 気象を入力にした bucket 型の水収支モデルのパラメータで分類(Q-110、計算の前に plan_queue.md に記入)。

件ごとに z_t = θ_t / sd(θ_0〜59)、t = 1〜59 の59式で
  Δz_t = β0 + β1·log1p(P_t) + β2·log1p(P_{t−1}) + β3·z_{t−1} + β4·ET0_t
を最小二乗で当てはめる。ET0 は Makkink 式(mm/日)。
特徴量 BK: k = −β3、a0 = β1、a1 = β2、c = −β4、R²(5個)→ StandardScaler → LR(C = 1)(A009 の run_lr)。
評価: 120件、make_splits(y, muniCd, 5, 20, 0)、置換は市町村×年の中で1000回(A009・A059 と同じ置換)。
差: BK − NP(段階39)を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A091/run_A091.py --part prep    (入力・当てはめ、ラベルとの関係は見ない)
  venv_rocket/Scripts/python auto/stages/A091/run_A091.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A091/run_A091.py --part main    (本番)
出力: rocket/auto/outputs/A091/(試運転は trial/)、入力は rocket/auto/data/A091/
"""
import argparse
import os
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27, s12 = a9.s38, a9.s6, a9.s13, a9.s27, a9.s12
D39 = a9.D39
A030_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
WDB = os.path.join(ROOT_DIR, 'data', 'processed', 'weather_database_fieldid.db')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A091')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A091')
T_PRE = 3            # 配列の位置 = t + 3(t = −3〜59)
T_END = 59
BK_COLS = ['k', 'a0', 'a1', 'c', 'R2']
FEATS = {'BK': BK_COLS}
a9.FEATS.update(FEATS)
MAIN = list(FEATS)


def makkink(tmean, rs):
    """Makkink の基準蒸発散(mm/日)。tmean: ℃、rs: MJ/m²/日。"""
    es = 0.6108 * np.exp(17.27 * tmean / (tmean + 237.3))
    delta = 4098 * es / (tmean + 237.3) ** 2
    gamma = 0.066
    return 0.61 * delta / (delta + gamma) * rs / 2.45 - 0.12


def fit_case(th, pr, et):
    """th, pr, et: 位置 0〜62(t = −3〜59)。t = 1〜59 で当てはめる。"""
    win = th[T_PRE:T_PRE + T_END + 1]                    # t = 0〜59
    z = th / np.std(win)
    t = np.arange(1, T_END + 1) + T_PRE
    dz = z[t] - z[t - 1]
    X = np.column_stack([np.ones(len(t)), np.log1p(pr[t]), np.log1p(pr[t - 1]), z[t - 1], et[t]])
    beta, *_ = np.linalg.lstsq(X, dz, rcond=None)
    fit = X @ beta
    r2 = 1 - np.sum((dz - fit) ** 2) / np.sum((dz - dz.mean()) ** 2)
    return {'b0': beta[0], 'a0': beta[1], 'a1': beta[2], 'k': -beta[3], 'c': -beta[4], 'R2': r2,
            'n_rain5': int(np.sum(pr[t] >= 5)), 'sd_theta': float(np.std(win))}


def load_weather(meta, log):
    con = sqlite3.connect(WDB)
    cols = [r[1] for r in con.execute('pragma table_info(weather_data)')]
    assert 'TMP_mea' in cols and 'GSR' in cols, cols
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, TMP_mea, GSR from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    n = T_PRE + T_END + 1
    TM = np.full((len(meta), n), np.nan)
    RS = np.full((len(meta), n), np.nan)
    for i, r in meta.iterrows():
        days = pd.date_range(pd.Timestamp(r.flower_date) - pd.Timedelta(days=T_PRE), periods=n)
        try:
            g = w.loc[int(r.field_id)].reindex(days)
        except KeyError:
            continue
        TM[i] = g.TMP_mea.values
        RS[i] = g.GSR.values
    for nm, A in [('TMP_mea', TM), ('GSR', RS)]:
        n_miss = int(np.isnan(A).sum())
        log(f'  {nm}: 欠け(件×日) {n_miss} / {A.size}、平均 {np.nanmean(A):.3f}、範囲 {np.nanmin(A):.3f}〜{np.nanmax(A):.3f}')
        if n_miss > 0.01 * A.size:
            raise SystemExit(f'{nm} の欠けが1%を超えた。止めて記録する')
        for i in np.flatnonzero(np.isnan(A).any(1)):
            v = A[i]
            ok = ~np.isnan(v)
            A[i] = np.interp(np.arange(n), np.flatnonzero(ok), v[ok])
    if np.mean(RS) > 50:
        log('  GSR の平均が50を超えたので W/m² とみなし ×0.0864 で MJ/m²/日 にする')
        RS = RS * 0.0864
    else:
        log('  GSR は MJ/m²/日 とみなす(平均 ≤ 50)')
    return TM, RS


def part_prep(log, out_dir):
    log('\n==== 入力と当てはめ(ラベルとの関係は見ない) ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    TH, m38 = s38.load_cases()
    th, ok = s38.theta_ext(TH, m38)
    same = np.array_equal(m38.field_id.values, meta.field_id.values) and np.array_equal(m38.year.values, meta.year.values)
    m30 = pd.read_csv(os.path.join(A030_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same30 = np.array_equal(m30.field_id.values, meta.field_id.values) and np.array_equal(m30.year.values, meta.year.values)
    PR = np.load(os.path.join(A030_DATA, 'APCPRA.npy'))
    log(f'  確認 theta_ext 一致 {ok}、段階38 と段階39 の件の順 {same}、A030 の降水の件の順 {same30}、θ {th.shape}・降水 {PR.shape}')
    assert ok and same and same30 and th.shape == PR.shape == (120, 63)
    assert not np.isnan(th[:, T_PRE:]).any() and not np.isnan(PR[:, T_PRE - 1:]).any()
    TM, RS = load_weather(meta, log)
    ET = makkink(TM, RS)
    log(f'  ET0(Makkink): 平均 {ET[:, T_PRE:].mean():.2f} mm/日、範囲 {ET[:, T_PRE:].min():.2f}〜{ET[:, T_PRE:].max():.2f}')
    rows = []
    for i in range(120):
        rows.append({'field_id': meta.field_id[i], 'year': meta.year[i], **fit_case(th[i], PR[i], ET[i])})
    F = pd.DataFrame(rows)
    log(f'  当てはめ: R² 中央値 {F.R2.median():.3f}(範囲 {F.R2.min():.3f}〜{F.R2.max():.3f})、'
        f'降水 ≥ 5 mm の日 中央値 {F.n_rain5.median():.0f}(最小 {F.n_rain5.min()})')
    log('  パラメータの分布(ラベルなし):\n' + F[['b0'] + BK_COLS].describe().round(4).to_string())
    log(f'  k ≤ 0(緩和しない)の件 {int((F.k <= 0).sum())}、a0 ≤ 0 の件 {int((F.a0 <= 0).sum())}、c ≤ 0 の件 {int((F.c <= 0).sum())}')
    assert np.isfinite(F[BK_COLS].values).all()
    os.makedirs(NEW_DATA, exist_ok=True)
    F.to_csv(os.path.join(NEW_DATA, 'field_features.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(NEW_DATA, 'ET0.npy'), ET)
    # 同じ市町村×年の中の分散の割合(ラベルなし)
    g = meta.muniyear.to_numpy(dtype=str)
    for c in BK_COLS:
        m = F[c].values
        within = sum(((m[g == k] - m[g == k].mean()) ** 2).sum() for k in set(g)) / len(m)
        log(f'    {c}: 集団の中の分散の割合 {within / m.var():.3f}')
    log('  特徴量どうしの Spearman(ラベルなし):\n' + F[BK_COLS + ['n_rain5', 'sd_theta']].corr(method='spearman').round(2).to_string())


def part_eval(log, out_dir, P, n_boot):
    log(f'\n==== 評価(置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s12.N_JOBS = s13.N_JOBS
    meta, fs8 = a9.load_data(log)
    F = pd.read_csv(os.path.join(NEW_DATA, 'field_features.csv'), encoding='utf-8-sig')
    assert (F.field_id.values == meta.field_id.values).all() and (F.year.values == meta.year.values).all()
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    y = meta.y.values
    g = meta.muniyear.values
    log('  [記述] 特徴量と y(Spearman 120件 / 層内の正規化順位の Pearson / 多収・低収の平均)、NP・rise_ev(A008)との Spearman')
    uy = pd.Series(y.astype(float)).groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
    desc = []
    for c in BK_COLS:
        u = F[c].groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
        d = {'feature': c, 'spearman_y': stats.spearmanr(F[c], y)[0], 'within_rank_r': np.corrcoef(u, uy)[0, 1],
             'mean_high': F[c][y == 1].mean(), 'mean_low': F[c][y == 0].mean(),
             'spearman_NP_A008': stats.spearmanr(F[c], fs8.NP)[0], 'spearman_rise_ev_A008': stats.spearmanr(F[c], fs8.rise_ev)[0]}
        desc.append(d)
        log(f'    {c}: y {d["spearman_y"]:+.3f} / 層内 {d["within_rank_r"]:+.3f}(多収 {d["mean_high"]:.4f}、低収 '
            f'{d["mean_low"]:.4f})  NP {d["spearman_NP_A008"]:+.2f}  rise_ev {d["spearman_rise_ev_A008"]:+.2f}')
    pd.DataFrame(desc).to_csv(os.path.join(out_dir, 'feature_desc.csv'), index=False, encoding='utf-8-sig')

    res = {'NP': a9.load_np(meta, sp, log)}
    rows = []
    for nm in MAIN:
        row, out = a9.run_lr(nm, F[FEATS[nm]].to_numpy(float), meta, sp, P, log, out_dir)
        rows.append(row)
        res[nm] = out
        np.save(os.path.join(out_dir, f'scores_{nm}.npy'), out['S'][0])
    sm = pd.DataFrame(rows)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    r = {x['metric']: x for x in res['NP']['summary']}
    np_row = {'config': 'NP(段階39、MiniRocket)', 'auc': r['all_auc']['mean'], 'auc_null_q95': r['all_auc']['null_q95'],
              'p_auc': r['all_auc']['p'], 'n_perm': 200, 'W': r['W']['mean'], 'B': r['B']['mean']}
    sm = pd.concat([pd.DataFrame([np_row]), sm], ignore_index=True)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    Cs, N0 = {}, None
    for nm in ['NP'] + MAIN:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn if N0 is None else N0
        assert np.array_equal(Nn, N0)
        Cs[nm] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    fm = {'NP': np_row['auc'], **{rw['config']: rw['auc'] for rw in rows}}
    d = boot['BK'] - boot['NP']
    dd = pd.DataFrame([{'comparison': 'BK − NP', 'point_fold_mean': fm['BK'] - fm['NP'],
                        'point_pooled_pairs': pooled['BK'] - pooled['NP'], 'boot_q025': d.quantile(.025),
                        'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(), 'n_boot': n_boot}])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値)')
    log(sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))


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
    log(f'A091({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-110')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, 20, 100)
    else:
        part_eval(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
