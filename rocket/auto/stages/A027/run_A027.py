"""
A027(AEXP-027): 1時間データから作る日ごとの夜の減少量(Q-042、計算の前に plan_queue.md に記入)。

段階39 の主の120件(ラベル・分割・置換はそのまま)について、入力だけを v2 の1時間データ
(大豆元データ/soilmoisture_hourly_v2.csv)から作る。開花後 t = 1〜59 日(段階41 の N_full と同じ59点)の
  NC(t) = θ(t の日の出より前の最後の正時) − θ(t−1 の日の入りより後の最初の正時)   夜の変化
  DC(t) = θ(t の日の入りより前の最後の正時) − θ(t の日の出より後の最初の正時)     昼の変化
から NC_N = min(NC, 0)(主)、DC_N = min(DC, 0)(参考)を作り、段階41 と同じ MiniRocket で評価する。
日の出・日の入りは src/phenology.daylength(気象庁の定義)と均時差から計算する(日本標準時と仮定)。
基準の N_full は段階41 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A027/run_A027.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A027/run_A027.py --part trial   (乱数0・置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A027/run_A027.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A027/(試運転は trial/)、入力は rocket/auto/data/A027/
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402
from src.phenology import daylength  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39 = a8.D39
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
HOURLY = os.path.join(ROCKET_DIR, '大豆元データ', 'soilmoisture_hourly_v2.csv')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A027')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A027')
MAIN = ['NC_N', 'DC_N']
T = 59
MAX_SHIFT = 2
NAMES = {'NC_N': '夜の減少 min(NC, 0)(日の入り → 日の出、1時間データ)',
         'DC_N': '昼の減少 min(DC, 0)(日の出 → 日の入り、1時間データ)',
         'N_full': '日平均の負の差分 min(Δθ, 0)(段階41)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


# ---------------------------------------------------------------- 日の出・日の入り
def sun_times(lat, lon, dates):
    """日の出・日の入りの時刻(日本標準時、0時からの時間)。"""
    doy = pd.DatetimeIndex(dates).dayofyear.values.astype(float)
    dl = daylength(lat, doy)
    b = np.radians(360 * (doy - 81) / 365)
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    noon = 12 - (lon - 135) / 15 - eot / 60
    return noon - dl / 2, noon + dl / 2


def pick(s, day, h0, h1, step):
    """day の h0 時から内側(step の向き)へ最大 MAX_SHIFT 時間、区間の端 h1 を越えずに最初にある値。"""
    for k in range(MAX_SHIFT + 1):
        h = h0 + step * k
        if (step > 0 and h >= h1) or (step < 0 and h <= h1):
            break
        v = s.get(day + pd.Timedelta(hours=int(h)), np.nan)
        if not np.isnan(v):
            return v, k
    return np.nan, None


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    meta['flower_date'] = pd.to_datetime(meta.flower_date)
    hr = pd.read_csv(HOURLY, encoding='utf-8-sig', usecols=['field_id', 'year', 'datetime', 'VWC', 'interpolated'])
    keys = set(zip(meta.field_id, meta.year))
    hr = hr[[k in keys for k in zip(hr.field_id, hr.year)]].copy()
    hr['datetime'] = pd.to_datetime(hr.datetime)
    ser = {k: g.set_index('datetime').VWC for k, g in hr.groupby(['field_id', 'year'])}
    missing_case = [k for k in zip(meta.field_id, meta.year) if k not in ser]
    log(f'  1時間データ: 120件のうち系列のある件 {120 - len(missing_case)}(無い件 {missing_case})')
    if missing_case:
        raise SystemExit('1時間データの無い件がある。止めて報告する')
    NC = np.zeros((120, T))
    DC = np.zeros((120, T))
    miss_nc = np.zeros((120, T), bool)
    miss_dc = np.zeros((120, T), bool)
    rows, shifts = [], []
    for i, r in meta.iterrows():
        s = ser[(r.field_id, r.year)]
        days = pd.date_range(r.flower_date, periods=T + 1)  # 開花日(t = 0)〜 t = 59
        rise, sset = sun_times(r.lat, r.lon, days)
        for t in range(1, T + 1):
            # 夜: t−1 の日の入りの後の最初の正時 → t の日の出の前の最後の正時(t−1 の日の0時からの時間で数える)
            h_start, h_end = np.ceil(sset[t - 1]), 24 + np.floor(rise[t])
            v0, k0 = pick(s, days[t - 1], h_start, h_end, +1)
            v1, k1 = pick(s, days[t - 1], h_end, h_start, -1)
            if np.isnan(v0) or np.isnan(v1):
                miss_nc[i, t - 1] = True
            else:
                NC[i, t - 1] = v1 - v0
                shifts += [k0, k1]
            d_start, d_end = np.ceil(rise[t]), np.floor(sset[t])
            w0, j0 = pick(s, days[t], d_start, d_end, +1)
            w1, j1 = pick(s, days[t], d_end, d_start, -1)
            if np.isnan(w0) or np.isnan(w1):
                miss_dc[i, t - 1] = True
            else:
                DC[i, t - 1] = w1 - w0
            rows.append({'i': i, 't': t, 'sunset_prev': sset[t - 1], 'sunrise': rise[t], 'sunset': sset[t],
                         'night_hours': h_end - h_start, 'day_hours': d_end - d_start})
    sun = pd.DataFrame(rows)
    sun.to_csv(os.path.join(out_dir, 'sun_times.csv'), index=False, encoding='utf-8-sig')
    log(f'  日の出 {sun.sunrise.min():.2f}〜{sun.sunrise.max():.2f} 時、日の入り {sun.sunset.min():.2f}〜{sun.sunset.max():.2f} 時')
    log(f'  夜の区間(正時どうし){sun.night_hours.min():.0f}〜{sun.night_hours.max():.0f} 時間(平均 {sun.night_hours.mean():.2f})、'
        f'昼 {sun.day_hours.min():.0f}〜{sun.day_hours.max():.0f} 時間(平均 {sun.day_hours.mean():.2f})')
    sh = pd.Series(shifts).value_counts().sort_index().to_dict()
    log(f'  夜の境目でずらした時間の数(0 = ずらしていない): {sh}')
    for nm, m in [('NC', miss_nc), ('DC', miss_dc)]:
        per = m.sum(1)
        log(f'  欠測で0にした日({nm}): 全体 {int(m.sum())} / {m.size}({m.mean():.4%})、件ごとの最大 {per.max()}、'
            f'1日以上ある件 {int((per > 0).sum())}({[(int(meta.field_id[j]), int(meta.year[j]), int(per[j])) for j in np.flatnonzero(per)]})')
        if per.max() >= 6 or m.mean() > 0.01:
            raise SystemExit(f'{nm} の欠測が事前の上限を超えた。止めて記録する')
    NC_N, DC_N = np.minimum(NC, 0), np.minimum(DC, 0)
    # 記述: 日平均の Δθ(段階41 の D_full)との関係
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(m41.field_id.values, meta.field_id.values) and np.array_equal(m41.year.values, meta.year.values)
    Dd = np.load(os.path.join(D41, 'D_full_X.npy'))[:, 0, :]
    Nd = np.load(os.path.join(D41, 'N_full_X.npy'))[:, 0, :]
    assert Dd.shape == (120, T) and np.allclose(Nd, np.minimum(Dd, 0))
    ok = ~(miss_nc | miss_dc)
    log(f'  NC + DC と日平均の Δθ の相関(日ごと、欠測の日を除く) {np.corrcoef((NC + DC)[ok], Dd[ok])[0, 1]:+.3f}、'
        f'NC と Δθ {np.corrcoef(NC[ok], Dd[ok])[0, 1]:+.3f}、DC と Δθ {np.corrcoef(DC[ok], Dd[ok])[0, 1]:+.3f}')
    y = meta.y.values
    desc = []
    for nm, X in [('NC_N', NC_N), ('DC_N', DC_N), ('N_full', Nd)]:
        sm = X.sum(1)
        desc.append({'input': nm, 'frac_nonzero': float(np.mean(X != 0)), 'sum_mean_hi': sm[y == 1].mean(),
                     'sum_mean_lo': sm[y == 0].mean(), 'min': X.min()})
    desc = pd.DataFrame(desc)
    log('  [入力の記述(和の多収 / 低収の平均は記述)]')
    log(desc.round(5).to_string(index=False))
    log(f'  夜の減少の和 / 日平均の N の和(件ごとの中央値) {np.median(NC_N.sum(1) / Nd.sum(1)):.3f}、'
        f'昼 {np.median(DC_N.sum(1) / Nd.sum(1)):.3f}')
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'NC_N_X.npy'), NC_N[:, None, :])
    np.save(os.path.join(NEW_DATA, 'DC_N_X.npy'), DC_N[:, None, :])
    np.save(os.path.join(NEW_DATA, 'NC_raw.npy'), NC)
    np.save(os.path.join(NEW_DATA, 'DC_raw.npy'), DC)
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def load_nfull(seeds, meta, sp, log):
    with open(os.path.join(O41, 'partial_N_full.pkl'), 'rb') as fh:
        saved = pickle.load(fh)
    log(f'  段階41 の N_full の保存済みの tag: { {k: v for k, v in saved["tag"].items() if k != "xsum"} }')
    assert list(saved['tag']['seeds'])[:len(seeds)] == list(seeds) and saved['tag']['n'] == len(meta)
    out = saved['out']
    X = np.load(os.path.join(D41, 'N_full_X.npy'))
    re = s6.eval_cached(s6.fold_features('minirocket', 0, X, sp[:10]), meta.y.values, sp[:10])
    ok = np.allclose(re.auc.values, out['folds'][0].auc.values[:10], rtol=0, atol=1e-12)
    log(f'  段階41 の N_full: 保存済みの結果を使う。乱数0の先頭10 fold の計算し直しが一致 {ok}')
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
    s13.prechecks('median', X['NC_N'], meta, sp, log)
    res, nulls = {}, {}
    res['N_full'] = load_nfull(seeds, meta, sp, log)
    nulls['N_full'] = os.path.join(O41, 'null_N_full.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['N_full'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NC_N', 'N_full'), ('NC_N', 'DC_N'), ('DC_N', 'N_full')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](N_full は段階41 の保存値)')
    log(sm.drop(columns=['name', 'null_file']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
    rows = []
    for nm in ['N_full'] + MAIN:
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
    log(f'A027({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-042')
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
