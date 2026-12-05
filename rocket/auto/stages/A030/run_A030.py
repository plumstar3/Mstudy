"""
A030(AEXP-030): 雨の日を気象の降水量(APCPRA)で決めた N_post(Q-045、計算の前に plan_queue.md に記入)。

段階29〜39 の N_post(NP)は VWC が上がった日(Δθ > 0)を雨の日として、その後1〜3日の減少を残す。
ここでは雨の日を VWC を使わずに気象データの APCPRA ≥ c mm で決める:
  wet(t)  = APCPRA(開花日 + t) ≥ c
  post(t) = wet(t) でなく、t より前の最後の雨の日 s が t − 3 ≤ s(段階29 の k = 3、次の雨の日で打ち切り)
  NP_apc(t) = post(t) のとき min(Δθ(t), 0)、ほかは0(t = 1〜59、Δθ は fixed 版の θ から)
主 c = 1 mm(NP_apc1)、参考 c = 5 mm(NP_apc5)。段階39 の主の120件・分割・置換・MiniRocket のまま評価し、
基準の NP は段階39 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A030/run_A030.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A030/run_A030.py --part trial   (乱数0・置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A030/run_A030.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A030/(試運転は trial/)、入力は rocket/auto/data/A030/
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
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A030')
MAIN = ['NP_apc1', 'NP_apc5']
CUTS = {'NP_apc1': 1.0, 'NP_apc5': 5.0}
K = 3
T = 59
T_PRE = 3   # 降水は t = −3〜59
NAMES = {'NP_apc1': '降水 ≥ 1 mm の雨の日の後1〜3日の min(Δθ, 0)',
         'NP_apc5': '降水 ≥ 5 mm の雨の日の後1〜3日の min(Δθ, 0)',
         'NP': 'N_post(基準、段階39 の保存済み、VWC の上昇で雨の日)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


def post_mask(wet):
    """wet: (n, T_PRE + 1 + T) の t = −3〜59。戻り値 post: (n, T) の t = 1〜59。"""
    n = wet.shape[0]
    post = np.zeros((n, T), bool)
    for i in range(n):
        last = -10 ** 6
        for pos in range(wet.shape[1]):
            t = pos - T_PRE
            if wet[i, pos]:
                last = t
                continue
            if t >= 1 and t - last <= K:
                post[i, t - 1] = True
    return post


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    TH, m38 = s38.load_cases()
    th, ok = s38.theta_ext(TH, m38)
    same = np.array_equal(m38.field_id.values, meta.field_id.values) and np.array_equal(m38.year.values, meta.year.values)
    log(f'  確認 段階38 の theta_ext が一致 {ok}、件の順が段階39 の meta と同じ {same}')
    assert ok and same
    flower = pd.to_datetime(m38.flower_date)
    dth = np.diff(th[:, 3:], axis=1)                       # Δθ(1)〜Δθ(59)
    assert dth.shape == (120, T) and not np.isnan(dth).any()

    # 段階39 の NP を同じ規則(VWC の雨の日)で組み立て直して、関数の確認
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    pre = th[:, 1:4] - th[:, 0:3]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), dth], axis=1)   # t = −2〜59
    wet_vwc = np.concatenate([np.zeros((120, 1), bool), dext > 0], axis=1)   # t = −3 は雨なし扱い
    post_vwc = post_mask(wet_vwc)
    NP_re = np.where(post_vwc, np.minimum(dth, 0), 0.0)
    ok_np = np.allclose(NP_re, NP, rtol=0, atol=1e-12)
    Dp = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    post39 = np.zeros((120, T), bool)
    post39[Dp.i.values, Dp.t.values - 1] = True
    ok_mask = np.array_equal(post_vwc, post39)
    log(f'  確認 post_mask を VWC の雨の日に当てると段階39 の NP と一致 {ok_np}、雨の直後の日が post_days.csv と一致 {ok_mask}')
    assert ok_np and ok_mask

    # 降水
    con = sqlite3.connect(WDB)
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, APCPRA from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    PR = np.full((120, T_PRE + 1 + T), np.nan)
    for i, r in meta.iterrows():
        days = pd.date_range(flower[i] - pd.Timedelta(days=T_PRE), periods=T_PRE + 1 + T)
        try:
            PR[i] = w.loc[int(r.field_id)].reindex(days).APCPRA.values
        except KeyError:
            pass
    n_miss = int(np.isnan(PR).sum())
    log(f'  降水の欠け(件×日) {n_miss} / {PR.size}、全く無い件 {int(np.isnan(PR).all(1).sum())}')
    if n_miss > 0.01 * PR.size:
        raise SystemExit('降水の欠けが1%を超えた。止めて記録する')
    PR = np.nan_to_num(PR, nan=0.0)   # 欠けは雨なし扱い(欠けが無ければ影響なし)

    y = meta.y.values
    X, desc = {}, []
    for nm, c in CUTS.items():
        wet = PR >= c
        post = post_mask(wet)
        X[nm] = np.where(post, np.minimum(dth, 0), 0.0)
        inter = (post & post39).sum()
        union = (post | post39).sum()
        rise_sum = np.maximum(dth, 0).sum(1)
        sm = X[nm].sum(1)
        desc.append({'input': nm, 'cut_mm': c, 'wet_days_per_case': wet[:, T_PRE + 1:].sum(1).mean(),
                     'post_days_per_case': post.sum(1).mean(), 'post_days_hi': post.sum(1)[y == 1].mean(),
                     'post_days_lo': post.sum(1)[y == 0].mean(), 'cases_no_post': int((post.sum(1) == 0).sum()),
                     'jaccard_with_NP_mask': inter / union, 'frac_post_in_NP_mask': inter / max(post.sum(), 1),
                     'frac_nonzero': float(np.mean(X[nm] != 0)), 'frac_post_dtheta_pos': float(np.mean(dth[post] > 0)),
                     'corr_sum_with_RISE_sum': float(np.corrcoef(sm, rise_sum)[0, 1]),
                     'corr_sum_with_NP_sum': float(np.corrcoef(sm, NP.sum(1))[0, 1]),
                     'sum_mean_hi': sm[y == 1].mean(), 'sum_mean_lo': sm[y == 0].mean()})
    desc.append({'input': 'NP', 'cut_mm': np.nan, 'post_days_per_case': post39.sum(1).mean(),
                 'post_days_hi': post39.sum(1)[y == 1].mean(), 'post_days_lo': post39.sum(1)[y == 0].mean(),
                 'cases_no_post': int((post39.sum(1) == 0).sum()), 'frac_nonzero': float(np.mean(NP != 0)),
                 'corr_sum_with_RISE_sum': float(np.corrcoef(NP.sum(1), np.maximum(dth, 0).sum(1))[0, 1]),
                 'sum_mean_hi': NP.sum(1)[y == 1].mean(), 'sum_mean_lo': NP.sum(1)[y == 0].mean()})
    desc = pd.DataFrame(desc)
    log('  [入力の記述(多収 / 低収の平均は記述、判定に使わない)]')
    log(desc.round(4).T.to_string())
    # VWC の雨の日と降水の雨の日の一致(記述)
    wv = dext[:, 2:] > 0            # t = 0〜59
    for c in CUTS.values():
        wp = PR[:, T_PRE:] >= c
        log(f'  t = 0〜59 の日: 降水 ≥ {c:g} mm の日のうち VWC が上がった日 {wv[wp].mean():.3f}、'
            f'VWC が上がった日のうち降水 ≥ {c:g} mm(当日) {wp[wv].mean():.3f}')
    os.makedirs(NEW_DATA, exist_ok=True)
    for nm in MAIN:
        np.save(os.path.join(NEW_DATA, f'{nm}_X.npy'), X[nm][:, None, :])
    np.save(os.path.join(NEW_DATA, 'APCPRA.npy'), PR)
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['NP_apc1'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = a8.load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NP_apc1', 'NP'), ('NP_apc5', 'NP'), ('NP_apc1', 'NP_apc5')]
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
    log(f'A030({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-045')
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
