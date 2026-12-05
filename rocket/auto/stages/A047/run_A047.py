"""
A047(AEXP-047): NP の値を気象の蒸発要求 ET0 に置き換えた負の対照(Q-067、計算の前に plan_queue.md に記入)。

段階39 の NP は「VWC が上がった日の後1〜3日の min(Δθ, 0)」。日の位置(post_days.csv)はそのままに、値を
  ETm(t) = 雨の直後の日なら −ET0(開花日 + t)、ほかは0   (主)
  MSK(t) = 雨の直後の日なら −1、ほかは0                 (参考、日の位置だけ)
に置き換え、段階39 と同じ MiniRocket・主の評価(120件、乱数0〜9、置換1000回)で比べる。
ET0 は Hargreaves–Samani(FAO-56 の式52、Ra は式21〜25、mm/日)。気象はルートの weather_database_fieldid.db。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A047/run_A047.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A047/run_A047.py --part trial   (乱数0・置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A047/run_A047.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A047/(試運転は trial/)、入力は rocket/auto/data/A047/
"""
import argparse
import os
import sqlite3
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39, O39 = a8.D39, a8.O39
WDB = os.path.join(ROOT_DIR, 'data', 'processed', 'weather_database_fieldid.db')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A047')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A047')
MAIN = ['ETm', 'MSK']
T = 59
NAMES = {'ETm': '雨の直後の日(NP と同じ)の −ET0(Hargreaves)', 'MSK': '雨の直後の日(NP と同じ)を −1',
         'NP': 'N_post(基準、段階39 の保存済み)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


def ra_mj(lat_deg, doy):
    """地球外放射 Ra(MJ m^-2 day^-1)、FAO-56 の式21〜25。"""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * doy)
    dec = 0.409 * np.sin(2 * np.pi / 365 * doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def et0_hs(tmax, tmin, tmean, lat, doy):
    """Hargreaves–Samani(FAO-56 の式52)、mm/日。Ra は 0.408 を掛けて mm に。"""
    return 0.0023 * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0)) * 0.408 * ra_mj(lat, doy)


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    Dp = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    post = np.zeros((120, T), bool)
    post[Dp.i.values, Dp.t.values - 1] = True
    ok_mask = np.all(NP[~post] == 0)
    log(f'  確認 NP の非0 は雨の直後の日だけ {ok_mask}(雨の直後の日 {post.sum()}、うち NP = 0 の日 {int((NP[post] == 0).sum())})')
    assert ok_mask
    flower = pd.to_datetime(meta.flower_date)

    con = sqlite3.connect(WDB)
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, TMP_max, TMP_min, TMP_mea from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    ET = np.full((120, T), np.nan)
    TX = np.full((120, T, 3), np.nan)
    for i, r in meta.iterrows():
        days = pd.date_range(flower[i] + pd.Timedelta(days=1), periods=T)   # t = 1〜59
        try:
            g = w.loc[int(r.field_id)].reindex(days)
        except KeyError:
            continue
        TX[i] = g[['TMP_max', 'TMP_min', 'TMP_mea']].values
        ET[i] = et0_hs(g.TMP_max.values, g.TMP_min.values, g.TMP_mea.values, float(r.lat), days.dayofyear.values)
    n_miss = int(np.isnan(ET).sum())
    log(f'  ET0 の欠け(件×日) {n_miss} / {ET.size}、全く無い件 {int(np.isnan(ET).all(1).sum())}')
    if n_miss > 0.01 * ET.size:
        raise SystemExit('気象の欠けが1%を超えた。止めて記録する')
    ET = np.nan_to_num(ET, nan=0.0)
    log(f'  ET0(mm/日) 平均 {ET.mean():.2f}、範囲 {ET.min():.2f}〜{ET.max():.2f}(8〜10月の日本の目安 2〜5)')

    y = meta.y.values
    X = {'ETm': np.where(post, -ET, 0.0), 'MSK': np.where(post, -1.0, 0.0)}
    # 記述(判定に使わない)
    et_post = np.array([ET[i][post[i]].mean() if post[i].any() else np.nan for i in range(120)])
    np_post = np.array([NP[i][post[i]].mean() if post[i].any() else np.nan for i in range(120)])
    ok = ~np.isnan(et_post)
    d_et, d_np = ET[post], NP[post]
    desc = {
        'post_days_per_case': post.sum(1).mean(),
        'ET0_mean_all': ET.mean(), 'ET0_post_mean_hi': np.nanmean(et_post[y == 1]),
        'ET0_post_mean_lo': np.nanmean(et_post[y == 0]),
        'corr_day_NP_vs_negET0': float(np.corrcoef(d_np, -d_et)[0, 1]),
        'corr_case_meanNP_vs_meanET0': float(np.corrcoef(np_post[ok], et_post[ok])[0, 1]),
        'corr_case_sumNP_vs_sumETm': float(np.corrcoef(NP.sum(1), X['ETm'].sum(1))[0, 1]),
    }
    # 集団の中の ET0 のばらつき(同じ市町村×年で天気がほぼ同じかの確認)
    sd_within = meta.assign(e=ET.mean(1)).groupby('muniyear').e.std().mean()
    desc['ET0_case_mean_sd_between_cases'] = float(ET.mean(1).std())
    desc['ET0_case_mean_sd_within_group'] = float(sd_within)
    log('  [入力の記述(多収 / 低収の平均は記述、判定に使わない)]')
    for k, v in desc.items():
        log(f'    {k}: {v:.4f}')
    os.makedirs(NEW_DATA, exist_ok=True)
    for nm in MAIN:
        np.save(os.path.join(NEW_DATA, f'{nm}_X.npy'), X[nm][:, None, :])
    np.save(os.path.join(NEW_DATA, 'ET0.npy'), ET)
    np.save(os.path.join(NEW_DATA, 'TMP.npy'), TX)
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([desc]).to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['ETm'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = a8.load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NP', 'ETm'), ('NP', 'MSK'), ('ETm', 'MSK')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値)')
    log(sm.drop(columns=['name', 'null_file']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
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
    log(f'A047({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-067')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
