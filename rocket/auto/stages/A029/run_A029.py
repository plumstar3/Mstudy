"""
A029(AEXP-029): 夜の VWC の変化と気温の下がり方(Q-044、記述・置換なし、計算の前に plan_queue.md に記入)。

AEXP-027 の120件の夜の変化 NC(t)・昼の変化 DC(t)(v2 の1時間データ、開花後 t = 1〜59 日)と、
気象データの夜の冷え込み CL(t) = TMP_max(t−1) − TMP_min(t)、昼の昇温 WM(t) = TMP_max(t) − TMP_min(t) を、
乾いた夜(APCPRA(t−1) = APCPRA(t) = 0、雨の直後 k = 3 日でない、日平均の Δθ(t) ≤ 0)だけで比べる。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A029/run_A029.py
出力: rocket/auto/outputs/A029/
"""
import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
D27 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A027')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
WDB = os.path.join(ROOT_DIR, 'data', 'processed', 'weather_database_fieldid.db')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A029')
T = 59
MIN_NIGHTS = 8
N_BOOT = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rain-th', type=float, default=0.0)  # 事前の定義は 0。1.0 は探索(事後)
    args = ap.parse_args()
    out = OUT if args.rain_th == 0 else os.path.join(OUT, f'rain_le{args.rain_th:g}')
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    log(f'A029  設定は plan_queue.md の Q-044(記述、置換なし)  雨のしきい値 APCPRA <= {args.rain_th:g} mm' + ('' if args.rain_th == 0 else '(探索(事後))'))
    meta = pd.read_csv(os.path.join(D27, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    meta['flower_date'] = pd.to_datetime(meta.flower_date)
    NC = np.load(os.path.join(D27, 'NC_raw.npy'))
    DC = np.load(os.path.join(D27, 'DC_raw.npy'))
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(m41.field_id.values, meta.field_id.values) and np.array_equal(m41.year.values, meta.year.values)
    Dd = np.load(os.path.join(D41, 'D_full_X.npy'))[:, 0, :]
    assert NC.shape == DC.shape == Dd.shape == (120, T)
    post = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    assert post.t.between(1, T).all()
    is_post = np.zeros((120, T), bool)
    is_post[post.i.values, post.t.values - 1] = True

    # 気象
    con = sqlite3.connect(WDB)
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, TMP_max, TMP_min, APCPRA from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    CL = np.full((120, T), np.nan)
    WM = np.full((120, T), np.nan)
    RAIN = np.full((120, T), np.nan)
    for i, r in meta.iterrows():
        days = pd.date_range(r.flower_date, periods=T + 1)
        try:
            g = w.loc[int(r.field_id)].reindex(days)
        except KeyError:
            continue
        tmax, tmin, pr = g.TMP_max.values, g.TMP_min.values, g.APCPRA.values
        CL[i] = tmax[:-1] - tmin[1:]
        WM[i] = tmax[1:] - tmin[1:]
        RAIN[i] = np.maximum(pr[:-1], pr[1:])
    n_wmiss = int(np.isnan(CL).sum())
    log(f'気象の欠け(件×日) {n_wmiss} / {CL.size}、気象が全く無い件 {int(np.isnan(CL).all(1).sum())}')
    if n_wmiss > 0.01 * CL.size:
        raise SystemExit('気象の欠けが1%を超えた。止めて記録する')

    dry = (RAIN <= args.rain_th) & ~is_post & (Dd <= 0) & ~np.isnan(CL)
    log(f'乾いた夜: 全体 {int(dry.sum())} / {dry.size}({dry.mean():.3f})、件ごとの中央値 {np.median(dry.sum(1)):.0f}、'
        f'最小 {dry.sum(1).min()}、{MIN_NIGHTS}日以上の件 {int((dry.sum(1) >= MIN_NIGHTS).sum())}')
    log(f'乾いた夜の CL の平均 {CL[dry].mean():.2f}℃(SD {CL[dry].std():.2f})、NC の平均 {NC[dry].mean():+.5f}、'
        f'NC < 0 の割合 {np.mean(NC[dry] < 0):.3f}、NC = 0 の割合 {np.mean(NC[dry] == 0):.3f}')

    rows = []
    tt = np.arange(1, T + 1, dtype=float)
    for i in range(120):
        m = dry[i]
        n = int(m.sum())
        rec = {'i': i, 'field_id': int(meta.field_id[i]), 'year': int(meta.year[i]), 'muniCd': meta.muniCd[i],
               'y': int(meta.y[i]), 'n_dry': n}
        if n >= MIN_NIGHTS:
            rec['rho_nc_cl'] = spearmanr(NC[i, m], CL[i, m]).statistic
            rec['rho_dc_wm'] = spearmanr(DC[i, m], WM[i, m]).statistic
            # t を圃場内で線形に除いた後
            def resid(v):
                A = np.c_[np.ones(n), tt[m]]
                return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
            rec['rho_nc_cl_detr'] = spearmanr(resid(NC[i, m]), resid(CL[i, m])).statistic
            rec['nc_mean'] = NC[i, m].mean()
            rec['dc_median'] = np.median(DC[i, m])
            rec['dc_pos_frac'] = np.mean(DC[i, m] > 0)
        rows.append(rec)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out, 'per_field.csv'), index=False, encoding='utf-8-sig')
    ok = per.n_dry >= MIN_NIGHTS
    use = per[ok].reset_index(drop=True)
    idx = use.i.values
    log(f'\n解析に使う件 {len(use)}(多収 {int(use.y.sum())})、市町村 {use.muniCd.nunique()}')

    # 圃場内で中心化した値(固定効果)
    def fe_stats(ii):
        xs, ys = [], []
        for i in ii:
            m = dry[i]
            xs.append(CL[i, m] - CL[i, m].mean())
            ys.append(NC[i, m] - NC[i, m].mean())
        x, yv = np.concatenate(xs), np.concatenate(ys)
        b = (x @ yv) / (x @ x)
        r2 = 1 - np.sum((yv - b * x) ** 2) / np.sum(yv ** 2)
        return b, r2

    def stats(sub):
        b, r2 = fe_stats(sub.i.values)
        return {'rho_mean': sub.rho_nc_cl.mean(), 'rho_median': sub.rho_nc_cl.median(),
                'rho_detr_mean': sub.rho_nc_cl_detr.mean(), 'rho_dc_wm_mean': sub.rho_dc_wm.mean(),
                'b_fe': b, 'r2_fe': r2, 'dc_pos_frac_mean': sub.dc_pos_frac.mean(),
                'rho_mean_hi': sub.rho_nc_cl[sub.y == 1].mean(), 'rho_mean_lo': sub.rho_nc_cl[sub.y == 0].mean()}

    obs = stats(use)
    munis = use.muniCd.unique()
    groups = {mc: use[use.muniCd == mc] for mc in munis}
    rng = np.random.default_rng([29, 0])
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(munis, len(munis), replace=True)
        sub = pd.concat([groups[mc] for mc in pick], ignore_index=True)
        boots.append(stats(sub))
    boots = pd.DataFrame(boots)
    boots.to_csv(os.path.join(out, 'bootstrap.csv'), index=False, encoding='utf-8-sig')
    summ = pd.DataFrame([{'stat': k, 'obs': v, 'lo95': boots[k].quantile(0.025), 'hi95': boots[k].quantile(0.975)}
                         for k, v in obs.items()])
    summ.to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ(市町村単位のクラスターブートストラップ {N_BOOT} 回の95%区間)]')
    log(summ.round(5).to_string(index=False))
    log(f'\n圃場ごとの ρ(NC, CL) が負の件の割合 {np.mean(use.rho_nc_cl < 0):.3f}、'
        f'四分位 {use.rho_nc_cl.quantile([0.25, 0.5, 0.75]).round(3).tolist()}')
    log(f'乾いた日の昼の DC の中央値(件ごとの中央値の中央値) {use.dc_median.median():+.5f}')
    sd_cl = np.concatenate([CL[i, dry[i]] - CL[i, dry[i]].mean() for i in idx]).std()
    log(f'圃場内の CL の SD {sd_cl:.2f}℃、b × SD = {obs["b_fe"] * sd_cl:+.5f}(乾いた夜の NC の平均 {NC[dry].mean():+.5f})')
    # 年ごと(記述)
    for yr, sub in use.groupby('year'):
        b, r2 = fe_stats(sub.i.values)
        log(f'  {yr}: 件 {len(sub)}、ρ の平均 {sub.rho_nc_cl.mean():+.3f}、b {b:+.5f}、R² {r2:.3f}')
    logf.close()


if __name__ == '__main__':
    main()
