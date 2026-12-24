"""
A136(AEXP-136): 非線形の水収支(bucket)モデルのパラメータで分類(Q-158、設定と読み方は計算の前に plan_queue.md の Q-158 に記入)。

件ごとに、開花起点 t = 1〜59 の59式で1日先の θ を当てはめる(生の θ、m³/m³。P: APCPRA mm/日、E: Makkink の ET0 mm/日):
  θ̂_t = θ_{t−1} + (a0·P_t + a1·P_{t−1})·max(0, 1 − θ_{t−1}/θs)      雨の浸入(飽和に近いほど入らない)
             − kd·max(0, θ_{t−1} − θfc)                                排水(θfc を超えた分に比例)
             − ke·E_t·min(1, θ_{t−1}/θfc)                              蒸発散(θfc 以下では乾くほど減る)
パラメータ 6個(a0, a1, θs, θfc, kd, ke)を scipy の least_squares(境界つき、初期値の多点)で。ラベルは使わない。
A091 の線形の版(Δz = β0 + β1 log1p P_t + β2 log1p P_{t−1} + β3 z_{t−1} + β4 E_t)と同じ件・同じ気象。

実行(rocket/ から、venv_rocket):
  venv_rocket/Scripts/python auto/stages/A136/run_A136.py --part prep    (入力・当てはめ。ラベルとの関係は見ない)
  venv_rocket/Scripts/python auto/stages/A136/run_A136.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A136/run_A136.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A136/(試運転は trial/)、入力は rocket/auto/data/A136/
"""
import os
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import pickle  # noqa: E402
import sqlite3  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A091', 'A114', 'A132', 'A135'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A091 as a91  # noqa: E402
import run_A114 as a114  # noqa: E402
import run_A132 as a132  # noqa: E402
import run_A135 as a135  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a39.s39, a39.s38, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A136')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A136')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
A030_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
WDB = a91.WDB
T_PRE, T_END = 3, 59
PNAMES = ['a0', 'a1', 'ths', 'thfc', 'kd', 'ke']
# 分類に使う特徴量(prep の当てはめを見て、ラベルを使う前に Q-158 で固定する)
FEATS = ['kd', 'ke_n', 'a0_n', 'a1_n', 'fc_rel', 'R2']
NREP = 10      # LR は乱数を使わないので、NP(乱数10通り)とペアの採点回数をそろえるため複製する(A091 と同じ)


# ---------------------------------------------------------------- モデル
def predict(p, th, pr, et, t):
    a0, a1, ths, thfc, kd, ke = p
    prev = th[t - 1]
    inf = (a0 * pr[t] + a1 * pr[t - 1]) * np.maximum(0.0, 1.0 - prev / ths)
    drn = kd * np.maximum(0.0, prev - thfc)
    evt = ke * et[t] * np.minimum(1.0, prev / thfc)
    return prev + inf - drn - evt


def fit_nl(th, pr, et):
    """th, pr, et: 位置 0〜62(t = −3〜59)。t = 1〜59 で1日先の θ を当てはめる。"""
    t = np.arange(1, T_END + 1) + T_PRE
    win = th[T_PRE:T_PRE + T_END + 1]
    lo, hi, sd = float(win.min()), float(win.max()), float(np.std(win))
    obs = th[t]
    dth = obs - th[t - 1]
    lb = [0.0, 0.0, hi + 1e-3, lo, 0.0, 0.0]
    ub = [0.05, 0.05, 1.0, hi, 1.0, 0.05]
    best = None
    for q in (0.25, 0.5, 0.75):
        for kd0 in (0.05, 0.3):
            x0 = [0.002, 0.001, min(hi + 0.05, 0.99), lo + q * (hi - lo), kd0, 0.001]
            r = least_squares(lambda p: predict(p, th, pr, et, t) - obs, x0, bounds=(lb, ub),
                              x_scale=[1e-3, 1e-3, 0.05, 0.05, 0.1, 1e-3], max_nfev=4000)
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    res = predict(p, th, pr, et, t) - obs
    r2 = 1 - np.sum(res ** 2) / np.sum((dth - dth.mean()) ** 2)
    at_b = [bool(np.isclose(p[j], lb[j]) or np.isclose(p[j], ub[j])) for j in range(6)]
    q05, q95 = np.quantile(win, [.05, .95])
    return {**dict(zip(PNAMES, p)), 'R2': r2, 'sd_theta': sd, 'lo': lo, 'hi': hi,
            'a0_n': p[0] / sd, 'a1_n': p[1] / sd, 'ke_n': p[5] / sd,
            'fc_rel': (p[3] - q05) / (q95 - q05) if q95 > q05 else np.nan,
            'ths_rel': (p[2] - hi) / sd, 'n_at_bound': int(sum(at_b)),
            **{f'bound_{n}': b for n, b in zip(PNAMES, at_b)}, 'nfev': int(best.nfev)}


def load_weather(meta):
    """APCPRA・TMP_mea・GSR を t = −3〜59 で。欠けは線形補間(1% 以下のときだけ)。"""
    con = sqlite3.connect(WDB)
    ids = ','.join(str(int(f)) for f in meta.field_id.unique())
    w = pd.read_sql(f"select field_id, date, APCPRA, TMP_mea, GSR from weather_data "
                    f"where field_id in ({ids}) and date >= '2016-01-01' and date < '2019-01-01'", con)
    con.close()
    w['date'] = pd.to_datetime(w.date)
    w = w.drop_duplicates(['field_id', 'date']).set_index(['field_id', 'date']).sort_index()
    n = T_PRE + T_END + 1
    out = {c: np.full((len(meta), n), np.nan) for c in ('APCPRA', 'TMP_mea', 'GSR')}
    for i, r in meta.reset_index(drop=True).iterrows():
        days = pd.date_range(pd.Timestamp(r.flower_date) - pd.Timedelta(days=T_PRE), periods=n)
        if int(r.field_id) not in w.index.get_level_values(0):
            continue
        g = w.loc[int(r.field_id)].reindex(days)
        for c in out:
            out[c][i] = g[c].values
    miss = {c: int(np.isnan(A).sum()) for c, A in out.items()}
    for c, A in out.items():
        if miss[c] > 0.01 * A.size:
            raise SystemExit(f'{c} の欠けが1%を超えた。止めて記録する')
        for i in np.flatnonzero(np.isnan(A).any(1)):
            v = A[i]
            ok = ~np.isnan(v)
            A[i] = np.interp(np.arange(n), np.flatnonzero(ok), v[ok])
    return out, miss


def part_prep(log):
    log('\n==== 入力と当てはめ(ラベルとの関係は見ない) ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    TH, m38 = s38.load_cases()
    th120, ok = s38.theta_ext(TH, m38)
    same = np.array_equal(m38.field_id.values, meta.field_id.values) and np.array_equal(m38.year.values, meta.year.values)
    assert ok and same and th120.shape == (120, 63)
    th105, hmeta = a114.holdout_theta(log)
    m225 = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok225 = (len(m225) == 225 and np.array_equal(m225.field_id.values[:120], meta.field_id.values)
             and np.array_equal(m225.field_id.values[120:], hmeta.field_id.values)
             and np.array_equal(m225.year.values[120:], hmeta.year.values))
    log(f'  確認 225件の並び(A092 の meta225 = 段階39 の120件 + 段階47 の105件)と一致 {ok225}')
    assert ok225
    th = np.concatenate([th120, th105])
    fl = pd.concat([meta[['field_id', 'year', 'flower_date']], hmeta[['field_id', 'year', 'flower_date']]], ignore_index=True)
    W, miss = load_weather(fl)
    log(f'  気象の欠け(件×日): {miss}')
    PR30 = np.load(os.path.join(A030_DATA, 'APCPRA.npy'))
    ok_pr = np.allclose(W['APCPRA'][:120], PR30)
    log(f'  確認 120件の降水が A030 の配列と一致 {ok_pr}')
    assert ok_pr
    RS = W['GSR'] * 0.0864 if np.mean(W['GSR']) > 50 else W['GSR']
    ET = a91.makkink(W['TMP_mea'], RS)
    ET91 = np.load(os.path.join(ROCKET_DIR, 'auto', 'data', 'A091', 'ET0.npy'))
    ok_et = np.allclose(ET[:120], ET91)
    log(f'  確認 120件の ET0 が A091 と一致 {ok_et}')
    assert ok_et
    n_nan = int(np.isnan(th[:, T_PRE:]).sum())
    log(f'  θ(t = 0〜59)の欠け {n_nan}、θ(t = −1)の欠け {int(np.isnan(th[:, T_PRE - 1]).sum())}')
    assert n_nan == 0
    t0 = time.time()
    rows = Parallel(n_jobs=s13.N_JOBS)(delayed(fit_nl)(th[i], W['APCPRA'][i], ET[i]) for i in range(len(th)))
    F = pd.DataFrame(rows)
    F.insert(0, 'year', m225.year.values)
    F.insert(0, 'field_id', m225.field_id.values)
    F.insert(2, 'src', m225.src.values)
    log(f'  当てはめ {time.time() - t0:.0f} 秒')
    # 線形の版(A091 の fit_case)を225件で計算し直し、120件は A091 の保存値と照合
    L = pd.DataFrame([a91.fit_case(th[i], W['APCPRA'][i], ET[i]) for i in range(len(th))])
    F91 = pd.read_csv(os.path.join(ROCKET_DIR, 'auto', 'data', 'A091', 'field_features.csv'), encoding='utf-8-sig')
    ok_l = np.allclose(L[a91.BK_COLS].values[:120], F91[a91.BK_COLS].values)
    log(f'  確認 線形の版の120件が A091 の保存値と一致 {ok_l}')
    assert ok_l
    for c in a91.BK_COLS:
        F[f'lin_{c}'] = L[c].values
    os.makedirs(NEW_DATA, exist_ok=True)
    F.to_csv(os.path.join(NEW_DATA, 'field_features.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(NEW_DATA, 'theta225.npy'), th)
    np.save(os.path.join(NEW_DATA, 'APCPRA225.npy'), W['APCPRA'])
    np.save(os.path.join(NEW_DATA, 'ET0_225.npy'), ET)
    for tag, sel in (('120件', F.src == 'main120'), ('105件', F.src == 'hold105'), ('225件', F.src.notna())):
        G = F[sel]
        log(f'\n  [{tag}] R²(Δθ に対する)非線形 中央値 {G.R2.median():.3f}(範囲 {G.R2.min():.3f}〜{G.R2.max():.3f})、'
            f'線形(A091 の形) 中央値 {G.lin_R2.median():.3f}。非線形 > 線形の件 {int((G.R2 > G.lin_R2).sum())} / {len(G)}')
        log('  境界に張り付いた割合: ' + '、'.join(f'{n} {G[f"bound_{n}"].mean():.2f}' for n in PNAMES))
        log('  分布:\n' + G[PNAMES + ['R2', 'a0_n', 'a1_n', 'ke_n', 'fc_rel', 'ths_rel']].describe().round(4).to_string())
    log('\n  特徴量どうしの Spearman(225件、ラベルなし):\n'
        + F[['kd', 'ke_n', 'a0_n', 'a1_n', 'fc_rel', 'ths_rel', 'R2', 'lin_k', 'lin_c', 'sd_theta']].corr(method='spearman').round(2).to_string())
    g = m225.muniyear.to_numpy(dtype=str)
    for c in ['kd', 'ke_n', 'a0_n', 'a1_n', 'fc_rel', 'ths_rel', 'R2']:
        m = F[c].values
        within = sum(((m[g == k] - m[g == k].mean()) ** 2).sum() for k in set(g)) / len(m)
        log(f'    {c}: 集団の中の分散の割合(225件) {within / m.var():.3f}')


# ---------------------------------------------------------------- 評価
def fold_job(F, tr, te, y, PI, n_check):
    sc = StandardScaler().fit(F[tr])
    Ztr, Zte = sc.transform(F[tr]), sc.transform(F[te])
    Yall = np.vstack([y[tr], y[PI][:, tr]]) if len(PI) else y[tr][None]
    Wt, n_it = a135.newton_lr(Ztr, Yall)
    dec = Wt[:, :-1] @ Zte.T + Wt[:, -1:]
    max_dev = 0.0
    for j in range(min(n_check, len(Yall))):
        d_sk = LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(Ztr, Yall[j]).decision_function(Zte)
        max_dev = max(max_dev, float(np.abs(d_sk - dec[j]).max() / (np.abs(d_sk).max() + 1e-12)))
    return dec, Wt[0, :-1], max_dev, n_it


def run_config(nm, F, meta, sp, PI, log, out_dir):
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'P': len(PI), 'n': len(meta), 'feats': FEATS}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    t0 = time.time()
    y = meta.y.values.astype(int)
    P = len(PI)
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(F, tr, te, y, PI, 3) for r, f, tr, te in sp)
    max_dev = max(x_[2] for x_ in res)
    if max_dev > 1e-5:
        raise SystemExit(f'{nm}: sklearn と一致しない({max_dev:.2e})。止めて報告する')
    S1 = np.full((s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    Yall = np.vstack([y, y[PI]]) if P else y[None]
    for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
        S1[r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.nan, 'alpha_at_max_perm': np.nan, 'max_rel_dev_vs_sklearn': max_dev,
           'newton_iter_max': int(max(x_[3] for x_ in res))}
    coef = pd.Series(np.mean([x_[1] for x_ in res], 0), index=FEATS if F.shape[1] == len(FEATS) else a91.BK_COLS)
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
    S = np.repeat(S1[None], NREP, axis=0)
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S1)
    log(f'    {nm}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  sklearn との最大相対差 {max_dev:.1e}・'
        f'Newton 最大 {row["newton_iter_max"]} 回  [{time.time() - t0:.0f}s]\n      係数(標準化後、fold 平均): '
        + '、'.join(f'{k} {v:+.3f}' for k, v in coef.items()))
    out = {'S': S, 'seed': [row] * NREP, 'null': null, 'coef': coef}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def ws_b(S1, meta, sp):
    """W(同じ市町村×年の中のペア)と B(違う市町村)の AUC を fold ごとに出して平均(記述)。"""
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    W, B = [], []
    for r, f, tr, te in sp:
        s = S1[r, te]
        yy, gg = y[te], g[te]
        hi, lo = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
        same = gg[hi][:, None] == gg[lo][None, :]
        cmp = (s[hi][:, None] > s[lo][None, :]) + 0.5 * (s[hi][:, None] == s[lo][None, :])
        if same.any():
            W.append(cmp[same].mean())
        if (~same).any():
            B.append(cmp[~same].mean())
    return float(np.mean(W)), float(np.mean(B))


def run(log, out_dir, P, n_boot):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(m) != 225 or int(m.y.sum()) != 114:
        raise SystemExit('拡張の225件が想定と違う。止めて報告する')
    F = pd.read_csv(os.path.join(NEW_DATA, 'field_features.csv'), encoding='utf-8-sig')
    assert np.array_equal(F.field_id.values, m.field_id.values) and np.array_equal(F.year.values, m.year.values)
    assert np.isfinite(F[FEATS].values).all()
    y = meta.y.values.astype(int)
    y3 = m.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a132.overlap_check(meta.muniCd.values, sp, log, '主')
    a132.overlap_check(m.muniCd.values, sp3, log, '拡張')
    PI = a132.perms(meta.muniyear.to_numpy(dtype=str), 120, P, 158, log, '主')
    PI3 = a132.perms(m.muniyear.to_numpy(dtype=str), 225, P, 1158, log, '拡張')
    Xnl = F[FEATS].to_numpy(float)
    Xlin = F[[f'lin_{c}' for c in a91.BK_COLS]].to_numpy(float)

    log('\n[主 120件] BKNL')
    o = run_config('BKNL', Xnl[:120], meta, sp, PI, log, out_dir)
    log('\n[拡張 225件] BKNL_x')
    o3 = run_config('BKNL_x', Xnl, m, sp3, PI3, log, out_dir)
    log('\n[記述、置換なし] 線形の版(A091 の形)を拡張の225件で')
    ol3 = run_config('BK_x', Xlin, m, sp3, PI3[:0], log, out_dir)
    # 主の線形の版は A091 の保存スコアを使い、同じ計算で再現することを確かめる
    S91 = np.load(os.path.join(AO, 'A091', 'scores_BK.npy'))
    ol = run_config('BK', Xlin[:120], meta, sp, PI[:0], log, out_dir)
    # A091 は sklearn の既定の tol(1e-4)で解いたので、決定関数の差は小さく残る。fold ごとの AUC の一致で確かめる
    dmax = float(np.abs(ol['S'][0] - S91).max())
    yy = meta.y.values
    fa = np.array([[a39.auc_or_nan(yy[te], Z[r, te]) for r, f, tr, te in sp] for Z in (ol['S'][0], S91)])
    rho91 = pd.Series(ol['S'][0].ravel()).corr(pd.Series(S91.ravel()), method='spearman')
    ok91 = abs(fa[0].mean() - fa[1].mean()) < 1e-3 and rho91 > 0.999 and dmax < 0.01
    log(f'  確認 主の線形の版が A091 の scores_BK.npy と一致 {ok91}(決定関数の最大差 {dmax:.1e}・Spearman {rho91:.6f}、'
        f'fold の AUC の最大差 {np.abs(fa[0] - fa[1]).max():.1e}・平均の差 {fa[0].mean() - fa[1].mean():+.1e}、'
        f'AUC {ol["seed"][0]["all_auc"]:.4f}、A091 0.442。A091 は sklearn の既定の tol で解いた)')
    assert ok91

    rows = [dict(eval='主 120件', config='BKNL', **a132.judge(o, P)), dict(eval='拡張 225件', config='BKNL_x', **a132.judge(o3, P))]
    rows[0]['W'], rows[0]['B'] = ws_b(o['S'][0], meta, sp)
    rows[1]['W'], rows[1]['B'] = ws_b(o3['S'][0], m, sp3)
    src = m.src.values
    for sub in ('main120', 'hold105'):
        rows[1][f'{sub}_side'] = float(np.nanmean([a39.auc_or_nan(y3[te[src[te] == sub]], o3['S'][0][r, te[src[te] == sub]])
                                                   for r, f, tr, te in sp3]))
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(p は補正前、置換は市町村×年の中)]\n' + sm.round(4).T.to_string())
    log(f'  記述: 線形の版 主 BK {ol["seed"][0]["all_auc"]:.4f}、拡張 BK_x {ol3["seed"][0]["all_auc"]:.4f}')

    ref = a39.load_ref(list(range(NREP)))
    Snp3 = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[:NREP]
    npx_rows = [{'all_auc': float(np.nanmean([a39.auc_or_nan(y3[te], Snp3[si, r, te]) for r, f, tr, te in sp3]))}
                for si in range(NREP)]
    log(f'  NP(段階39)の保存済み AUC {np.mean([r["all_auc"] for r in ref["seed"]]):.4f}、拡張の NP_x(A128) '
        f'{np.mean([r["all_auc"] for r in npx_rows]):.4f}')
    dd, _ = s39.diffs({'BKNL': o, 'BK': ol, 'NP': ref}, [('BKNL', 'NP'), ('BKNL', 'BK')], meta, sp, n_boot, '主 120件')
    ddx, _ = s39.diffs({'BKNL': o3, 'BK': ol3, 'NP': {'S': Snp3, 'seed': npx_rows}}, [('BKNL', 'NP'), ('BKNL', 'BK')],
                       m, sp3, n_boot, '拡張 225件')
    dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    rho = pd.Series(o['S'][0].mean(0)).corr(pd.Series(np.nanmean(ref['S'], (0, 1))), method='spearman')
    log(f'  OOF スコアの NP との Spearman(主、記述) {rho:.3f}')

    # 記述: 特徴量ごとの層内の正規化順位の相関と多収・低収の平均(主の120件)
    g = meta.muniyear.values
    uy = pd.Series(y.astype(float)).groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
    desc = []
    for c in FEATS:
        v = F[c].iloc[:120].reset_index(drop=True)
        u = v.groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
        desc.append({'feature': c, 'within_rank_r': np.corrcoef(u, uy)[0, 1], 'mean_high': v[y == 1].mean(),
                     'mean_low': v[y == 0].mean(), 'coef_mean': o['coef'][c]})
    desc = pd.DataFrame(desc)
    desc.to_csv(os.path.join(out_dir, 'feature_desc.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述、主 120件]\n' + desc.round(4).to_string(index=False))

    r0 = rows[0]
    d0 = dd[(dd.set == '主 120件') & (dd.comparison == 'BKNL − NP')].iloc[0]
    k = 1 if (r0['p'] < 0.05 and d0.boot_q025 > 0) else (2 if r0['p'] < 0.05 else 3)
    log(f'[判定] BKNL: 読み方{k}(p {r0["p"]:.4f}、BKNL − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}])')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A136({args.part})  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-158')
    if args.part == 'prep':
        part_prep(log)
    elif args.part == 'trial':
        run(log, out_dir, 20, 100)
    else:
        run(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
