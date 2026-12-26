"""段階60: 農学の知識で決めたリザーバー(知識リザーバー K)は、同じ大きさのランダムな版より当たるか(EXP-069、D-040、探索)。

すべて venv_rocket。開花日は v2(D-038)、入力は data/processed/stage58/、分割と置換ラベルは stage43/。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage60\\run_stage60.py --part trial      本当のラベルを使わない確認(NP の再現だけ使う)
  ... --part main       K・K0・ENS・ランダム版700本の AUC と Δ、NP との差
  ... --part describe   中身の記述と図
"""
import argparse
import datetime
import os
import pickle
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
for _p in (ROCKET_DIR, *(os.path.join(ROCKET_DIR, 'analysis', f'stage{k}') for k in (38, 59))):
    sys.path.insert(0, _p)
import run_stage59 as s59  # noqa: E402  load(v2)・after_rise・center
import run_stage38 as s38  # noqa: E402  s6・s12・s13・s27

s57, s52 = s59.s57, s59.s52
s27, s13, s12, s6 = s38.s27, s38.s13, s38.s12, s38.s6
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage60')
D60 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage60')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)
os.makedirs(D60, exist_ok=True)
T, P, NB, SEEDS, NJ = 59, 1000, 2000, list(range(10)), 20
ALPHAS = np.logspace(-3, 3, 10)
TAU, CUTS, H0, D0 = (3., 7., 14.), (14, 34), .5, .5
DRV = ['e', 'h', 'd', 'r']
DNAME = {'e': '過湿の程度 e', 'h': '強い過湿 h', 'd': '乾燥ストレス d', 'r': '雨の後の減少 r'}
CTRL = {'C_all': (0, 200, 'すべてランダム(主)'), 'C1': (1, 100, 'しきい値だけ'), 'C2': (2, 100, '時定数だけ'), 'C3': (3, 100, '時期だけ'),
        'C4': (4, 200, '標準的な ESN')}
INK, MUTED, C_HI, C_LO = '#28251f', '#7a7770', '#2a78d6', '#eb6834'
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding='utf-8-sig')


# ====================================================================== 特徴量
def base(d):
    X, D = d['TH'][:, 1:], d['D']
    a = [s59.after_rise(X[i], D[i], 3) for i in range(len(X))]
    fc, n = np.array([v[0] for v in a]), np.array([v[1] for v in a])
    sat, mn = np.quantile(X, .98, axis=1), np.quantile(X, .02, axis=1)
    z = np.clip((X - mn[:, None]) / (sat - mn)[:, None], 0, 1)
    return dict(fc=fc, n=n, sat=sat, mn=mn, z=z, c=(fc - mn) / (sat - mn))


def drivers(z, c, NP, h0=H0, d0=D0):
    c = np.broadcast_to(np.asarray(c, float), (len(z),))[:, None]
    e = np.clip((z - c) / np.maximum(1 - c, .05), 0, 1)
    f = z / np.maximum(c, .05)
    return {'e': e, 'h': np.clip((e - h0) / (1 - h0), 0, 1), 'd': np.clip((d0 - f) / d0, 0, 1), 'r': -NP}


def leaky(g, tau):
    x = np.empty_like(g)
    x[:, 0] = g[:, 0]
    for t in range(1, g.shape[1]):                    # 列 t は開花後 t + 1 日目
        x[:, t] = x[:, t - 1] + (g[:, t] - x[:, t - 1]) / min(t + 1, tau)
    return x


def windows(cuts):
    return [slice(0, cuts[0]), slice(cuts[0], cuts[1]), slice(cuts[1], T)]


def reservoir(G, taus=TAU, cuts=CUTS):
    cols, names = [], []
    for k in DRV:
        S = [('mean', G[k])] + [(f'max_tau{t:.3g}', leaky(G[k], t)) for t in taus]
        for w, sl in enumerate(windows(cuts), 1):
            for nm, s in S:
                cols.append(s[:, sl].mean(1) if nm == 'mean' else s[:, sl].max(1))
                names.append(f'{k}_W{w}_{nm}')
    return np.column_stack(cols), names


PAIRS = [(a, b) for a in range(10, T - 19) for b in range(a + 10, T - 9)]      # どの時期も10日以上


def control(ver, j, b, NP):
    """ランダム版 1 本の特徴量と設定。"""
    rng = np.random.default_rng([60, CTRL[ver][0], j])
    s = {'version': ver, 'j': j}
    if ver == 'C4':
        a, rho = rng.uniform(.1, 1), rng.uniform(.5, 1)
        W, Win, bias = rng.uniform(-1, 1, (16, 16)), rng.uniform(-1, 1, (16, 2)), rng.uniform(-.5, .5, 16)
        W *= rho / np.abs(np.linalg.eigvals(W)).max()
        U = np.stack([2 * b['z'] - 1, NP / NP.std()], 2)
        x, H = np.zeros((len(NP), 16)), []
        for t in range(T):
            x = (1 - a) * x + a * np.tanh(U[:, t] @ Win.T + x @ W.T + bias)
            H.append(x)
        H = np.stack(H, 1)
        return np.hstack([H[:, sl].mean(1) for sl in windows(CUTS)]), {**s, 'leak': a, 'radius': rho}
    c, h0, d0, tau, cuts = b['c'], H0, D0, TAU, CUTS
    if ver in ('C_all', 'C1'):
        c, h0, d0 = rng.uniform(.1, .9), rng.uniform(0, .8), rng.uniform(.2, .9)
        s.update(c=c, h0=h0, d0=d0)
    if ver in ('C_all', 'C2'):
        tau = tuple(np.exp(rng.uniform(np.log(2), np.log(30), 3)))
        s.update(tau1=tau[0], tau2=tau[1], tau3=tau[2])
    if ver in ('C_all', 'C3'):
        cuts = PAIRS[rng.integers(len(PAIRS))]
        s.update(cut1=cuts[0], cut2=cuts[1])
    return reservoir(drivers(b['z'], c, NP, h0, d0), tau, cuts)[0], s


# ====================================================================== 読み出し(fold ごとに SVD 1回、ラベルはまとめて解く)
def ridge_fold(F, Y, tr, te, coef=False):
    """RidgeClassifierCV(alphas × n_train、1つ抜き誤差で alpha を選ぶ)と同じ決定スコア (ラベル数, n_te)。"""
    sc = StandardScaler().fit(F[tr])
    A, B = sc.transform(F[tr]), sc.transform(F[te])
    mu = A.mean(0)
    U, s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    t = 2. * Y[:, tr].T - 1
    tm = t.mean(0)
    tc = t - tm
    UT, n = U.T @ tc, len(tr)
    al = ALPHAS * n
    err = []
    for a in al:
        g = s ** 2 / (s ** 2 + a)
        h = 1 / n + (U ** 2) @ g
        err.append((((tc - U @ (g[:, None] * UT)) / (1 - h)[:, None]) ** 2).mean(0))
    k = np.argmin(err, 0)
    w = Vt.T @ ((s[:, None] / (s[:, None] ** 2 + al[k][None, :])) * UT)
    dec = ((B - mu) @ w + tm).T
    return (dec, w, al[k] / n) if coef else dec


def scores(F, Y, sp):
    S = np.full((len(Y), 20, F.shape[0]), np.nan)
    for r, f, tr, te in sp:
        S[:, r, te] = ridge_fold(F, Y, tr, te)
    return S


def auc_all(S, Y, sp):
    """fold ごとの AUC の平均(ラベルの行ごと)。"""
    out = np.full((len(sp), len(Y)), np.nan)
    for q, (r, f, tr, te) in enumerate(sp):
        y = Y[:, te]
        R = rankdata(S[:, r, te], axis=1)
        n1 = y.sum(1)
        n0 = len(te) - n1
        with np.errstate(invalid='ignore', divide='ignore'):
            out[q] = np.where((n1 > 0) & (n0 > 0), ((R * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0), np.nan)
    return np.nanmean(out, 0)


def zfold(S, sp):
    Z = np.empty_like(S)
    for r, f, tr, te in sp:
        v = S[:, r, te]
        sd = v.std(1, keepdims=True)
        Z[:, r, te] = (v - v.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)
    return Z


def ctrl_job(ver, j, b, NP, Y, sp):
    F, s = control(ver, j, b, NP)
    assert np.isfinite(F).all() and F.shape[1] == 48
    s['n_const_cols'] = int((F.std(0) == 0).sum())
    return s, auc_all(scores(F, Y, sp), Y, sp)


def np_scores(seed, X, y, sp, Yp):
    """NP の MiniRocket の決定スコア (1 + 置換, 20, 120)。行0 は観測ラベル。"""
    feats = s27.fold_features('NP', seed, X, sp)
    decs, _ = s12.m_decisions(feats, y, sp, Yp)
    S = np.full((1 + len(Yp), 20, len(y)), np.nan)
    for (r, f, tr, te), q in zip(sp, decs):
        S[:, r, te] = q
    return S


def setup():
    s6.N_JOBS = s12.N_JOBS = s13.N_JOBS
    d = s59.load()
    b = base(d)
    G = drivers(b['z'], b['c'], d['NP'])
    F, names = reservoir(G)
    assert F.shape == (120, 48) and np.isfinite(F).all()
    with open(os.path.join(ROCKET_DIR, 'outputs', 'stage58', 'partial_NP_new.pkl'), 'rb') as fh:
        d['S58'] = pickle.load(fh)['out']['S']
    return d, b, G, F, names


# ====================================================================== 試運転
def part_trial():
    log(f'\n######## 試運転 {datetime.datetime.now():%Y-%m-%d %H:%M}(K・C_all に本当のラベルを使わない)')
    d, b, G, F, names = setup()
    log('  import: run_stage59(load・after_rise・center)、run_stage38 経由の s6・s12・s13・s27(MiniRocket、置換、ブートストラップ)、run_stage52(pval・wilson)、run_stage57(within_rho)')
    bad = []

    def chk(nm, got, exp, tol):
        ok = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(exp, float)) <= tol + 1e-12))
        log(f'  {"一致  " if ok else "不一致"} {nm}: {np.round(got, 4)}(期待 {exp})')
        if not ok:
            bad.append(nm)
    dd = float(np.abs(np.diff(d['TH'], axis=1) - d['D']).max())
    chk('日変化の最大差', dd, 0, 1e-12)
    chk('θ_FC の機会 最小/中央値/最大', [b['n'].min(), np.median(b['n']), b['n'].max()], [1, 6, 8], 0)
    chk('θ_FC の欠け', np.isnan(b['fc']).sum(), 0, 0)
    chk('c の5・50・95%点', np.quantile(b['c'], [.05, .5, .95]), [.172, .425, .710], .00051)
    log(f'  c の範囲 {b["c"].min():.3f}〜{b["c"].max():.3f}')
    chk('値が0の日の割合 e/h/d/r', [(G[k] == 0).mean() for k in DRV], [.431, .784, .803, .581], .00051)
    ix = names.index
    chk('中央値 e_W3 平均・d_W2 τ14 最大', np.median(F[:, [ix('e_W3_mean'), ix('d_W2_max_tau14')]], 0), [.310, .372], .00051)
    chk('中央値 r_W3 平均', np.median(F[:, ix('r_W3_mean')]), .0070, .000051)
    chk('全圃場で同じ値の列', (F.std(0) == 0).sum(), 0, 0)
    Y = d['Yp'][:200]
    t0 = time.time()
    S = scores(F, Y, d['sp'])
    a = auc_all(S, Y, d['sp'])
    el = time.time() - t0
    chk('並べ替え200通りの K の AUC 平均・95%点', [a.mean(), np.quantile(a, .95)], [.496, .577], .00051)
    # sklearn と同じ決定スコアか(並べ替えラベルだけ)
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.metrics import roc_auc_score
    for nm, X in (('K', F), ('C_all 0', control('C_all', 0, b, d['NP'])[0]), ('K0', F[:, [i for i, n in enumerate(names) if n.endswith('mean')]])):
        S1, mx, ma = scores(X, Y[:3], d['sp']), 0., 0.
        A1 = auc_all(S1, Y[:3], d['sp'])
        for q in range(3):
            au = []
            for r, f, tr, te in d['sp']:
                sc = StandardScaler().fit(X[tr])
                m = RidgeClassifierCV(alphas=ALPHAS * len(tr)).fit(sc.transform(X[tr]), Y[q, tr])
                v = m.decision_function(sc.transform(X[te]))
                mx = max(mx, np.abs(v - S1[q, r, te]).max())
                au.append(roc_auc_score(Y[q, te], v) if 0 < Y[q, te].sum() < len(te) else np.nan)
            ma = max(ma, abs(np.nanmean(au) - A1[q]))
        chk(f'sklearn との最大差({nm}、決定スコア・AUC)', [mx, ma], [0, 0], 1e-9)
    ps = s13.perm_sets(s27.KEY, d['m'], 5)[0].astype(int)
    chk('perm_sets と perms.npy の違い', np.abs(ps - d['Yp'][:5]).sum(), 0, 0)
    t0 = time.time()
    S = np_scores(0, d['NP'][:, None, :], d['y'], d['sp'], d['Yp'][:20])
    chk('NP(乱数0)の決定スコアと段階58の保存値の最大差', np.abs(S[0] - d['S58'][0]).max(), 0, 1e-10)
    log(f'  所要時間: K × 200ラベル {el:.1f}秒、NP 乱数1つ(置換20)の計 {time.time() - t0:.0f}秒')
    log('  試運転の結果: ' + ('すべて一致' if not bad else f'合わない項目 {bad} → 先に進まない'))


# ====================================================================== 本番
def row_p(ob, nu):
    p = s52.pval(nu, ob)
    lo, hi = s52.wilson(p, len(nu))
    return {'null_q95': np.quantile(nu, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi}


def part_main():
    log(f'\n######## 本番 {datetime.datetime.now():%Y-%m-%d %H:%M}(置換 {P}、ブートストラップ {NB}、MiniRocket の乱数 {SEEDS})')
    t0 = time.time()
    d, b, G, F, names = setup()
    y, sp, m = d['y'], d['sp'], d['m']
    Y = np.vstack([y[None], d['Yp']]).astype(float)
    mean_cols = [i for i, n in enumerate(names) if n.endswith('mean')]
    S = {'K': scores(F, Y, sp), 'K0': scores(F[:, mean_cols], Y, sp)}
    A = {k: auc_all(v, Y, sp) for k, v in S.items()}
    fF = pd.DataFrame({'field_id': m.field_id, 'year': m.year, 'muniyear': d['g'], 'y': y, 'theta_FC': b['fc'], 'n_FC': b['n'], 'theta_sat': b['sat'],
                       'theta_min': b['mn'], 'c': b['c']})
    save(pd.concat([fF, pd.DataFrame(F, columns=names)], axis=1), 'field_features.csv')
    # ランダム版
    jobs = [(v, j) for v, (_, n, _) in CTRL.items() for j in range(n)]
    res = Parallel(n_jobs=NJ)(delayed(ctrl_job)(v, j, b, d['NP'], Y, sp) for v, j in jobs)
    draws = pd.DataFrame([dict(s, auc=a[0], auc_null_mean=a[1:].mean()) for s, a in res])
    save(draws, 'control_draws.csv')
    CA = {v: np.array([a for (vv, _), (_, a) in zip(jobs, res) if vv == v]) for v in CTRL}
    log(f'  ランダム版700本まで {time.time() - t0:.0f}秒')
    # NP
    Zs, An = np.zeros((1 + P, 20, 120)), []
    for sd in SEEDS:
        Q = np_scores(sd, d['NP'][:, None, :], y, sp, d['Yp'])
        assert np.abs(Q[0] - d['S58'][sd]).max() < 1e-9, sd
        An.append(auc_all(Q, Y, sp))
        Zs += zfold(Q, sp) / len(SEEDS)
        log(f'  NP 乱数{sd}: AUC {An[-1][0]:.3f}、段階58と一致({time.time() - t0:.0f}秒)')
    A['NP'] = np.mean(An, 0)
    nu58 = np.load(os.path.join(ROCKET_DIR, 'outputs', 'stage58', 'null_NP_new.npy'))[:, 1]
    log(f'  NP の帰無分布と段階58の保存値の最大差 {np.abs(nu58 - A["NP"][1:]).max():.1e}')
    S['NP_avg'] = zfold(Zs, sp)
    S['ENS'] = (S['NP_avg'] + zfold(S['K'], sp)) / 2
    for k in ('NP_avg', 'ENS'):
        A[k] = auc_all(S[k], Y, sp)
    np.savez_compressed(os.path.join(D60, 'scores_obs.npz'), **{k: v[0] for k, v in S.items()})
    np.savez_compressed(os.path.join(OUT, 'auc_perm.npz'), **A, **CA)
    R = pd.DataFrame([{'config': k, 'counted': k in ('K', 'K0', 'ENS'), 'auc': A[k][0], **row_p(A[k][0], A[k][1:])} for k in ('K', 'K0', 'ENS', 'NP', 'NP_avg')])
    save(R, 'auc_main.csv')
    log('\n==== AUC ====\n' + R.round(4).to_string(index=False))
    # Δ
    rows = []
    for v, C in CA.items():
        D = A['K'] - C.mean(0)
        c0 = C[:, 0]
        rows.append({'version': v, 'name': CTRL[v][2], 'n': len(C), 'auc_mean': c0.mean(), 'auc_q05': np.quantile(c0, .05), 'auc_q50': np.median(c0),
                     'auc_q95': np.quantile(c0, .95), 'delta': D[0], **row_p(D[0], D[1:]), 'null_mean': D[1:].mean(), 'null_sd': D[1:].std(),
                     'K_rank': int((c0 >= A['K'][0]).sum()) + 1, 'share_ge_K': (c0 >= A['K'][0]).mean(),
                     'mean_version_p': s52.pval(C.mean(0)[1:], C.mean(0)[0])})
    R2 = pd.DataFrame(rows)
    save(R2, 'delta_controls.csv')
    log('\n==== Δ = K − ランダム版の平均 ====\n' + R2.round(4).T.to_string())
    # NP との差
    Cs, N0 = {}, None
    for k, s in {**{k: S[k][:1] for k in ('K', 'K0', 'ENS', 'NP_avg')}, 'NP': d['S58']}.items():
        C, N = s27.pair_sums(s, m, sp)
        Cs[k] = C / len(s)
        N0 = N / len(s) if N0 is None else N0
        assert np.allclose(N0, N / len(s))
    bt, pt = s27.boot_diff(Cs, N0, m, NB)
    rows = []
    for a, r in (('ENS', 'NP'), ('K', 'NP'), ('ENS', 'NP_avg'), ('NP_avg', 'NP'), ('K0', 'K')):
        e = bt[a] - bt[r]
        rows.append({'diff': f'{a} − {r}', 'auc_diff_fold': A[a][0] - A[r][0], 'auc_diff_pairs': pt[a] - pt[r], 'lo': e.quantile(.025), 'hi': e.quantile(.975)})
    R3 = pd.DataFrame(rows)
    save(R3, 'diff_vs_NP.csv')
    log('\n==== 差(市町村単位のブートストラップ) ====\n' + R3.round(4).to_string(index=False))
    n5 = int((R[R.counted].p < .05).sum() + (R2.p < .05).sum())
    log(f'\n比較の数 8(AUC 3・Δ 5)、p < 0.05 は {n5} 個。終了 {datetime.datetime.now():%Y-%m-%d %H:%M}({time.time() - t0:.0f}秒)')


# ====================================================================== 記述
def part_describe():
    log(f'\n######## 記述 {datetime.datetime.now():%Y-%m-%d %H:%M}(検定しない)')
    d, b, G, F, names = setup()
    y, sp = d['y'], d['sp']
    Y1 = y[None].astype(float)
    A, Z = np.load(os.path.join(OUT, 'auc_perm.npz')), np.load(os.path.join(D60, 'scores_obs.npz'))
    rows = [{'dropped': 'なし(K)', 'n_features': 48, 'auc': A['K'][0]}]
    for k in DRV:
        c = [i for i, n in enumerate(names) if n[0] != k]
        rows.append({'dropped': k, 'n_features': len(c), 'auc': auc_all(scores(F[:, c], Y1, sp), Y1, sp)[0]})
    R = pd.DataFrame(rows)
    R['change'] = R.auc - R.auc[0]
    save(R, 'drop_driver.csv')
    log(R.round(4).to_string(index=False))
    rows = []
    for i, n in enumerate(names):
        if not n.endswith('mean'):
            continue
        v, q = F[:, i], s59.center(F[:, i], d['g'])
        w = q[y == 1].mean() - q[y == 0].mean()
        exp = 1 if n[0] == 'r' else -1
        rows.append({'feature': n, 'mean_hi': v[y == 1].mean(), 'mean_lo': v[y == 0].mean(), 'diff_within': w, 'diff_within_sd': w / q.std(),
                     'expected': '多収で大きい' if exp > 0 else '多収で小さい', 'as_expected': np.sign(w) == exp})
    R = pd.DataFrame(rows)
    save(R, 'direction.csv')
    log(R.round(4).to_string(index=False) + f'\n  予想どおりの向き {int(R.as_expected.sum())} / 12')
    W, al = [], []
    for r, f, tr, te in sp:
        _, w, a = ridge_fold(F, Y1, tr, te, coef=True)
        W.append(w[:, 0])
        al.append(a[0])
    W = np.array(W)
    R = pd.DataFrame({'feature': names, 'coef_mean': W.mean(0), 'coef_sd': W.std(0), 'sign_agree': np.maximum((W > 0).mean(0), (W < 0).mean(0))})
    save(R, 'coef.csv')
    log(f'  符号が95%以上の fold でそろう特徴 {int((R.sign_agree >= .95).sum())} / 48。alpha/n の内訳 {pd.Series(np.round(al, 4)).value_counts().sort_index().to_dict()}')
    log(R.reindex(R.coef_mean.abs().sort_values(ascending=False).index).head(10).round(4).to_string(index=False))
    sk, sn = zfold(Z['K'][None], sp)[0].mean(0), Z['NP_avg'].mean(0)
    log('  K と NP の決定スコアの Spearman(全体 / 層の中 / 件数)%.3f / %.3f / %d' % s57.within_rho(sk, sn, d['g']))
    figs(d, b, G, A)


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)


def figs(d, b, G, A):
    y, m, t = d['y'], d['m'], np.arange(1, T + 1)
    # 例
    q = pd.DataFrame({'g': d['g'], 'y': y, 'id': m.field_id})
    s = q.groupby('g').y.agg(['size', 'nunique']).query('nunique == 2').reset_index().sort_values(['size', 'g'], ascending=[False, True])
    g0 = s.g.iloc[0]
    pick = [int(q[(q.g == g0) & (q.y == k)].id.idxmin()) for k in (1, 0)]
    fig, axs = plt.subplots(5, 2, figsize=(12, 11), sharex=True, sharey='row', constrained_layout=True)
    for c, i in enumerate(pick):
        col = C_HI if y[i] else C_LO
        ax = axs[0, c]
        ax.plot(t, d['TH'][i, 1:], color=col, lw=2)
        for v, nm in ((b['sat'][i], 'θ_sat'), (b['fc'][i], 'θ_FC'), (b['mn'][i], 'θ_min')):
            ax.axhline(v, color=MUTED, lw=1, ls='--')
            ax.text(1.01, v, nm, transform=ax.get_yaxis_transform(), va='center', fontsize=9, color=INK)
        ax.set_title(f'{"多収" if y[i] else "低収"}(圃場 {m.field_id[i]}、{m.year[i]}年)', color=INK, fontsize=12)
        axs[0, 0].set_ylabel('土壌水分 θ')
        for r, k in enumerate(DRV, 1):
            ax = axs[r, c]
            ax.bar(t, G[k][i], color=col, alpha=.35, width=.8, label='日ごとの値')
            ax.plot(t, leaky(G[k], 7.)[i], color=INK, lw=2, label='漏れ積分(τ = 7日)')
            axs[r, 0].set_ylabel(DNAME[k])
        for ax in axs[:, c]:
            for x in CUTS:
                ax.axvline(x + .5, color='#d9d6cf', lw=1, zorder=0)
            clean(ax)
        axs[4, c].set_xlabel('開花後日数(縦線は W1・W2・W3 の境目)')
    axs[1, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f'知識リザーバーの駆動する量の例(同じ市町村×年 {g0} から、クラスごとに番号が最小の圃場)', fontsize=12, color=INK)
    fig.savefig(os.path.join(OUT, 'fig_example.png'), dpi=150)
    log(f'  例の圃場: {[(int(m.field_id[i]), int(m.year[i]), int(y[i])) for i in pick]}(集団 {g0})')
    # ランダム版の分布
    R2 = pd.read_csv(os.path.join(OUT, 'delta_controls.csv'), encoding='utf-8-sig').set_index('version')
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    vs = list(CTRL)
    for i, v in enumerate(vs[::-1]):
        a = A[v][:, 0]
        ax.scatter(a, i + rng.uniform(-.22, .22, len(a)), s=16, color=C_HI, alpha=.35, lw=0)
        ax.plot([a.mean()] * 2, [i - .33, i + .33], color=INK, lw=2.5)
        ax.text(1.01, i, f'Δ {R2.delta[v]:+.3f}\np {R2.p[v]:.3f}', transform=ax.get_yaxis_transform(), va='center', fontsize=9.5, color=INK)
    k = A['K'][0]
    ax.axvline(k, color=C_LO, lw=2)
    ax.text(k, len(vs) - .4, f'K {k:.3f}', color=INK, ha='center', va='bottom', fontsize=10)
    ax.axvline(.5, color=MUTED, lw=1, ls=':')
    ax.set_ylim(-.6, len(vs) - .45)
    ax.set_yticks(range(len(vs)), [f'{v}  {CTRL[v][2]}' for v in vs[::-1]])
    ax.set_xlabel('全体 AUC(点はランダム版1本、黒い線はその平均、点線は0.5)')
    ax.set_title('知識リザーバー K とランダム版の AUC', color=INK, fontsize=12, pad=22)
    clean(ax)
    fig.savefig(os.path.join(OUT, 'fig_controls.png'), dpi=150)
    # Δ の帰無
    D = A['K'] - A['C_all'].mean(0)
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    ax.hist(D[1:], bins=40, color='#b9b6ae', edgecolor='white', lw=.6)
    top = ax.get_ylim()[1]
    for x, c, nm, yy in ((np.quantile(D[1:], .95), MUTED, '帰無の95%点', .98), (D[0], C_LO, '観測', .86)):
        ax.axvline(x, color=c, lw=2, ls='--' if c == MUTED else '-')
        ax.text(x + .002, top * yy, f'{nm} {x:+.3f}', color=INK, fontsize=10, va='top')
    ax.set_xlabel('Δ = K の AUC − C_all 200本の AUC の平均')
    ax.set_ylabel('置換の数')
    ax.set_title(f'Δ の帰無分布(置換1000回、p = {R2.p["C_all"]:.3f})', color=INK, fontsize=12)
    clean(ax)
    fig.savefig(os.path.join(OUT, 'fig_delta_null.png'), dpi=150)
    # AUC
    R = pd.read_csv(os.path.join(OUT, 'auc_main.csv'), encoding='utf-8-sig').set_index('config')
    lab = {'K': 'K(48特徴)', 'K0': 'K0(平均だけ、12特徴)', 'ENS': 'ENS(NP + K)', 'NP': 'NP の MiniRocket(段階58)'}
    fig, ax = plt.subplots(figsize=(8.5, 3.6), constrained_layout=True)
    for i, k in enumerate(list(lab)[::-1]):
        ax.plot([.5, R.auc[k]], [i, i], color=C_HI, lw=3, alpha=.5, solid_capstyle='butt')
        ax.scatter(R.auc[k], i, s=70, color=C_HI, zorder=3, label='AUC' if i == 0 else None)
        ax.plot([R.null_q95[k]] * 2, [i - .28, i + .28], color=INK, lw=2, label='帰無の95%点' if i == 0 else None)
        ax.text(1.01, i, f'{R.auc[k]:.3f}(p {R.p[k]:.3f})', transform=ax.get_yaxis_transform(), va='center', fontsize=10, color=INK)
    ax.axvline(.5, color=MUTED, lw=1, ls=':')
    ax.set_yticks(range(4), [lab[k] for k in list(lab)[::-1]])
    ax.set_ylim(-.6, 3.6)
    ax.set_xlabel('全体 AUC')
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.18), ncol=2)
    clean(ax)
    fig.savefig(os.path.join(OUT, 'fig_auc.png'), dpi=150)
    plt.close('all')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['trial', 'main', 'describe'])
    {'trial': part_trial, 'main': part_main, 'describe': part_describe}[a_.parse_args().part]()
