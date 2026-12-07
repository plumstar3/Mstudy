"""
A059(AEXP-059): drydown の乾燥速度(上昇量で割った差分)の圃場ごとの要約 + LR(Q-030、計算の前に plan_queue.md に記入)。

文献の drydown の定義(Shellito et al. 2016 GRL・2018 HESS)で雨のイベントを決める:
  開始 s: 降水 APCPRA ≥ 5 mm の日(t = 0〜55)
  ピーク p: θ(s)・θ(s+1) の大きい方の日。上昇量 rise = θ(p) − θ(s−1)
  終わり e: p の翌日以降で最初に降水 ≥ 2 mm の日の前日(t = 59 で打ち切り)。e − p ≥ 3
  rise ≥ 圃場の窓(t = −1〜59)の θ のレンジの 5%
  r_k = (θ(p+k−1) − θ(p+k)) / rise(k = 1・2・3、上昇はノイズとして残す)
DD(主): 圃場ごとの r1・r2・r3 のイベントの中央値 → StandardScaler → LR(C = 1)
TAU(参考): θ(p+t) = A·exp(−t/τ) + θ_res(θ_res = 窓の最小値に固定、A ≥ 0、τ ∈ [0.1, 50]、R² ≥ 0.7 で採用)、
           圃場の log τ の中央値 → 同じ LR
イベントの無い圃場は120件全体の中央値で埋める(ラベルを使わない)。DD で24件を超えたら止める。
評価: 120件、make_splits(y, muniCd, 5, 20, 0)、置換は市町村×年の中で1000回(A009・A016 と同じ置換)。
差: DD − NP(段階39)・TAU − NP・DD − TAU を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A059/run_A059.py --part prep    (イベントと特徴量の作成、ラベルとの関係は見ない)
  venv_rocket/Scripts/python auto/stages/A059/run_A059.py --part trial   (置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A059/run_A059.py --part main    (本番)
出力: rocket/auto/outputs/A059/(試運転は trial/)、入力は rocket/auto/data/A059/
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27, s12 = a9.s38, a9.s6, a9.s13, a9.s27, a9.s12
D39 = a9.D39
A030_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
A008_OUT = a9.A008_OUT
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A059')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A059')
T_PRE = 3            # θ と降水の配列の位置 = t + 3(t = −3〜59)
T_END = 59
RAIN_START = 5.0
RAIN_END = 2.0
MIN_DRY = 3
REL_RISE = 0.05
R2_MIN = 0.7
DD_COLS = ['r1', 'r2', 'r3']
FEATS = {'DD': DD_COLS, 'TAU': ['log_tau']}
a9.FEATS.update(FEATS)
MAIN = list(FEATS)
MAX_FILL = 24


def expo(t, A, tau, th_res):
    return A * np.exp(-t / tau) + th_res


def find_events(th, pr):
    """th, pr: 1件分の位置 0〜62(t = −3〜59)。戻り値はイベントの辞書のリスト。"""
    win = th[T_PRE - 1:]                         # t = −1〜59
    rng = np.nanmax(win) - np.nanmin(win)
    th_res = np.nanmin(win)
    evs, n_cand, why = [], 0, {'rise_nan': 0, 'short': 0, 'small_rise': 0}
    for s in range(0, T_END - MIN_DRY):          # t = 0〜55
        if pr[s + T_PRE] < RAIN_START:
            continue
        n_cand += 1
        a, b = th[s + T_PRE], th[s + 1 + T_PRE]
        p = s if a >= b else s + 1
        base = th[s - 1 + T_PRE]
        if np.isnan(base) or np.isnan(th[p + T_PRE]):
            why['rise_nan'] += 1
            continue
        rise = th[p + T_PRE] - base
        e = T_END
        for t in range(p + 1, T_END + 1):
            if pr[t + T_PRE] >= RAIN_END:
                e = t - 1
                break
        if e - p < MIN_DRY:
            why['short'] += 1
            continue
        if not rise >= REL_RISE * rng or rise <= 0:
            why['small_rise'] += 1
            continue
        seg = th[p + T_PRE:e + T_PRE + 1]
        r = [(seg[k - 1] - seg[k]) / rise for k in (1, 2, 3)]
        # 参考: θ_res 固定の指数(A, τ)
        tt = np.arange(len(seg), dtype=float)
        tau, r2 = np.nan, np.nan
        try:
            A0 = max(seg[0] - th_res, 1e-6)
            popt, _ = curve_fit(lambda t, A, tau_: expo(t, A, tau_, th_res), tt, seg, p0=[A0, 5.0],
                                bounds=([0.0, 0.1], [np.inf, 50.0]), maxfev=5000)
            fit = expo(tt, popt[0], popt[1], th_res)
            ss_res = np.sum((seg - fit) ** 2)
            ss_tot = np.sum((seg - seg.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            tau = popt[1]
        except (RuntimeError, ValueError):
            pass
        evs.append({'s': s, 'p': p, 'e': e, 'len': e - p, 'rise': rise, 'r1': r[0], 'r2': r[1], 'r3': r[2],
                    'tau': tau, 'r2_fit': r2, 'tau_ok': bool(np.isfinite(r2) and r2 >= R2_MIN)})
    return evs, n_cand, why, rng


def part_prep(log, out_dir):
    log('\n==== イベントと特徴量の作成(ラベルとの関係は見ない) ====')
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
    log(f'  確認 theta_ext 一致 {ok}、段階38 と段階39 の件の順 {same}、A030 の降水の件の順 {same30}、'
        f'θ {th.shape}・降水 {PR.shape}')
    assert ok and same and same30 and th.shape == PR.shape == (120, 63)
    assert not np.isnan(th[:, T_PRE:]).any()
    rows, ev_all, cand = [], [], []
    for i in range(120):
        evs, n_cand, why, rng = find_events(th[i], PR[i])
        cand.append({'i': i, 'n_cand': n_cand, **why, 'n_ev': len(evs), 'range': rng})
        for ev in evs:
            ev_all.append({'i': i, 'field_id': meta.field_id[i], 'year': meta.year[i], **ev})
        E = pd.DataFrame(evs)
        row = {'field_id': meta.field_id[i], 'year': meta.year[i], 'n_ev': len(evs)}
        if len(evs):
            row.update({c: E[c].median() for c in DD_COLS})
            row['rise_med'] = E.rise.median()
            ok_t = E[E.tau_ok]
            row['n_tau'] = len(ok_t)
            row['log_tau'] = np.log(ok_t.tau).median() if len(ok_t) else np.nan
        else:
            row.update({c: np.nan for c in DD_COLS + ['rise_med', 'log_tau']})
            row['n_tau'] = 0
        rows.append(row)
    F = pd.DataFrame(rows)
    EV = pd.DataFrame(ev_all)
    C = pd.DataFrame(cand)
    n_fill_dd = int(F.r1.isna().sum())
    n_fill_tau = int(F.log_tau.isna().sum())
    log(f'  降水 ≥ 5 mm の候補 {C.n_cand.sum()}(1件あたり中央値 {C.n_cand.median():.0f})、採用イベント {len(EV)}'
        f'(1件あたり 中央値 {F.n_ev.median():.0f}、最小 {F.n_ev.min()}、最大 {F.n_ev.max()})')
    log(f'  落ちた理由: θ が無い {C.rise_nan.sum()}、乾燥が3日未満 {C.short.sum()}、上昇量が小さい {C.small_rise.sum()}')
    log(f'  イベントの長さ(e − p) 中央値 {EV.len.median():.0f}・範囲 {EV.len.min()}〜{EV.len.max()}、'
        f'上昇量 中央値 {EV.rise.median():.4f}')
    log(f'  r1・r2・r3 の中央値(全イベント) {EV.r1.median():.3f}・{EV.r2.median():.3f}・{EV.r3.median():.3f}、'
        f'負(上昇)の割合 {np.mean(EV[DD_COLS].values < 0):.3f}')
    log(f'  指数の当てはめ: R² ≥ 0.7 のイベント {int(EV.tau_ok.sum())} / {len(EV)}、τ の中央値 {EV.tau[EV.tau_ok].median():.2f} 日、'
        f'τ が上限50の採用イベント {int((EV.tau_ok & (EV.tau >= 49.99)).sum())}')
    log(f'  イベントの無い件(DD を埋める) {n_fill_dd}、採用 τ の無い件(TAU を埋める) {n_fill_tau}')
    if n_fill_dd > MAX_FILL:
        raise SystemExit(f'DD を埋める件が {n_fill_dd} > {MAX_FILL}。件数が想定と違うので止めて記録する')
    for c in DD_COLS + ['log_tau']:
        F[c + '_raw'] = F[c]
        F[c] = F[c].fillna(F[c].median())
    os.makedirs(NEW_DATA, exist_ok=True)
    F.to_csv(os.path.join(NEW_DATA, 'field_features.csv'), index=False, encoding='utf-8-sig')
    EV.to_csv(os.path.join(NEW_DATA, 'events.csv'), index=False, encoding='utf-8-sig')
    C.to_csv(os.path.join(out_dir, 'candidates.csv'), index=False, encoding='utf-8-sig')
    cr = F[DD_COLS + ['log_tau', 'rise_med', 'n_ev']].corr(method='spearman')
    log('  特徴量どうしの Spearman(ラベルなし):\n' + cr.round(2).to_string())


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
    log(f'  埋めた件: DD {int(F.r1_raw.isna().sum())}、TAU {int(F.log_tau_raw.isna().sum())}')
    # 記述
    log('  [記述] 特徴量と y(Spearman 120件 / 層内の正規化順位の Pearson / 多収・低収の平均)と、rise・NP の圃場平均との Spearman')
    uy = pd.Series(y.astype(float)).groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
    desc = []
    for c in DD_COLS + ['log_tau', 'n_ev', 'rise_med']:
        u = F[c].groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
        ok = F[c].notna().values           # rise_med はイベントの無い件が欠測(埋めていない)
        d = {'feature': c, 'n': int(ok.sum()), 'spearman_y': stats.spearmanr(F[c][ok], y[ok])[0],
             'within_rank_r': np.corrcoef(u[ok], uy[ok])[0, 1],
             'mean_high': F[c][y == 1].mean(), 'mean_low': F[c][y == 0].mean(),
             'spearman_rise_ev_A008': stats.spearmanr(F[c][ok], fs8.rise_ev[ok])[0],
             'spearman_NP_A008': stats.spearmanr(F[c][ok], fs8.NP[ok])[0]}
        desc.append(d)
        log(f'    {c}: y {d["spearman_y"]:+.3f} / 層内 {d["within_rank_r"]:+.3f}(多収 {d["mean_high"]:.4f}、低収 '
            f'{d["mean_low"]:.4f})  rise_ev {d["spearman_rise_ev_A008"]:+.2f}  NP {d["spearman_NP_A008"]:+.2f}')
    pd.DataFrame(desc).to_csv(os.path.join(out_dir, 'feature_desc.csv'), index=False, encoding='utf-8-sig')

    res = {'NP': a9.load_np(meta, sp, log)}
    rows = []
    for nm in MAIN:
        row, out = a9.run_lr(nm, F[FEATS[nm]].to_numpy(float), meta, sp, P, log, out_dir)
        rows.append(row)
        res[nm] = out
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
    drows = []
    for a, b in [('DD', 'NP'), ('TAU', 'NP'), ('DD', 'TAU')]:
        d = boot[a] - boot[b]
        drows.append({'comparison': f'{a} − {b}', 'point_fold_mean': fm[a] - fm[b], 'point_pooled_pairs': pooled[a] - pooled[b],
                      'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(),
                      'n_boot': n_boot})
    dd = pd.DataFrame(drows)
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
    log(f'A059({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-030')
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
