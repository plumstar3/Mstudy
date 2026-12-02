"""
A013(AEXP-013): NP_full の Ridge のスコアを時刻・dilation に分解する(Q-019、記述・置換なし)。

sktime 1.2.0 の MiniRocket の特徴量は PPV = (1/T_f) Σ_t 1[C_f(t) > b_f](padding ありなら T_f = 59、なしなら有効な位置の数)。
StandardScaler(with_mean=False) → 線形の Ridge なので、決定関数 = 切片 + Σ_t s_i(t)、
s_i(t) = Σ_f (β_f / σ_f)(1/T_f) 1[C_{f,i}(t) > b_f] と時刻に厳密に分けられる(t = カーネルの中心の位置、列 c = t − 1)。
畳み込み C は sktime の _minirocket_numba._transform と同じ手順を numpy(float32)で再計算し、特徴量の一致と
Σ_t s_i(t) + 切片 = decision_function を確かめる。

  - G_base(主): RidgeClassifierCV(logspace(−3, 3, 10) × n_train)(段階41・42 と同じ)
  - CENT(参考): 重心の差の方向(alpha → ∞、w = Xcᵀ(y − ȳ)、標準化した特徴量)
  - テスト側(主): make_splits(y, muniCd, 5, 20, 0)・カーネルの乱数0〜9 の各 fold で学習し、テストの件の s_i(t) を
    学習側の決定関数の SD で割って(fold の間の尺度をそろえる)、件ごとに全繰り返しで平均
  - 学習側(参考): 全120件で学習した s_i(t)
  - dilation ごと: Δ の dilation 別の和と、その dilation の特徴量だけで G_base を学習した CV の AUC

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A013\\run_A013.py --part trial
  venv_rocket\\Scripts\\python auto\\stages\\A013\\run_A013.py --part main
出力: rocket/auto/outputs/A013/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage20'))
import run_stage20 as s20  # noqa: E402,F401  (sys.path に stage19・stage6 を入れるため)
import run_stage19 as s19  # noqa: E402
from run_stage19 import BASE_ALPHAS, N_JOBS  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

D40 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage40')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A013')
N_KERNELS = 10000
REF_MAIN = 0.652228721003754   # 段階42 NP_full(outputs/stage42/perm1000_summary.csv)
WIN = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}  # 段階40 と同じ(t = 開花後の日、列 c = t − 1)
INDICES = np.array(list(combinations(range(9), 3)), dtype=np.int32)  # sktime の indices と同じ順
N_BOOT = 2000
CLF = ['G_base', 'CENT']


# ---------------------------------------------------------------- MiniRocket の再計算(時刻ごとの指示関数)
def conv_maps(X32, dilations):
    """dilation ごとに、84カーネルの畳み込み C (84, n, T) を返す(sktime の _transform と同じ float32 の手順)。"""
    n, T = X32.shape
    A = -X32
    G = X32 + X32 + X32
    out = []
    for d in dilations:
        d = int(d)
        padding = ((9 - 1) * d) // 2
        C_alpha = A.copy()
        C_gamma = np.zeros((9, n, T), dtype=np.float32)
        C_gamma[4] = G
        start, end = d, T - padding
        for g in range(4):
            C_alpha[:, -end:] = C_alpha[:, -end:] + A[:, :end]
            C_gamma[g, :, -end:] = G[:, :end]
            end += d
        for g in range(5, 9):
            C_alpha[:, :-start] = C_alpha[:, :-start] + A[:, start:]
            C_gamma[g, :, :-start] = G[:, start:]
            start += d
        Cs = np.empty((84, n, T), dtype=np.float32)
        for k, (i0, i1, i2) in enumerate(INDICES):
            Cs[k] = C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]
        out.append(Cs)
    return out


def decompose(X, params, coef):
    """特徴量(自前の再計算)と、時刻・dilation に分けた寄与 s (n, n_dil, T) を返す。coef = β / σ(元の特徴量の尺度)。"""
    dilations, nfpd, biases = params
    X32 = X[:, 0, :].astype(np.float32)
    n, T = X32.shape
    maps = conv_maps(X32, dilations)
    feats = np.zeros((n, len(biases)))
    s = np.zeros((n, len(dilations), T))
    fi = 0
    for di, d in enumerate(dilations):
        padding = ((9 - 1) * int(d)) // 2
        nf = int(nfpd[di])
        for k in range(84):
            b = biases[fi:fi + nf]
            ind = maps[di][k][:, :, None] > b[None, None, :]  # (n, T, nf)
            if (di % 2 + k) % 2 == 1:   # padding なし: 有効な位置だけ
                ind[:, :padding] = False
                ind[:, T - padding:] = False
                Tf = T - 2 * padding
            else:
                Tf = T
            feats[:, fi:fi + nf] = ind.sum(axis=1) / Tf
            s[:, di, :] += ind.astype(float) @ coef[fi:fi + nf] / Tf
            fi += nf
    return feats, s


def fit_models(Ftr, ytr):
    sc = StandardScaler(with_mean=False).fit(Ftr)
    Z = sc.transform(Ftr)
    n = len(Ftr)
    rc = RidgeClassifierCV(alphas=np.asarray(BASE_ALPHAS) * n).fit(Z, ytr)
    Zc = Z - Z.mean(axis=0)
    w = Zc.T @ (ytr - ytr.mean())
    models = {'G_base': (rc.coef_.ravel() / sc.scale_, float(rc.intercept_[0])),
              'CENT': (w / sc.scale_, float(-(Z.mean(axis=0) @ w)))}
    return sc, rc, models


# ---------------------------------------------------------------- 1 fold の計算
def job(seed, X, tr, te, y, check=False):
    from sktime.transformations.panel.rocket import MiniRocket
    mr = MiniRocket(num_kernels=N_KERNELS, random_state=seed).fit(X[tr])
    Ftr = np.asarray(mr.transform(X[tr]), dtype=float)
    Fte = np.asarray(mr.transform(X[te]), dtype=float)
    sc, rc, models = fit_models(Ftr, y[tr])
    out = {'alpha_top': bool(np.isclose(rc.alpha_, BASE_ALPHAS[-1] * len(tr)))}
    dec_sk = rc.decision_function(sc.transform(Fte))
    out['auc_sk'] = roc_auc_score(y[te], dec_sk)
    dil = mr.parameters[0]
    for nm, (coef, b0) in models.items():
        f_te, s_te = decompose(X[te], mr.parameters, coef)
        f_tr, s_tr = decompose(X[tr], mr.parameters, coef)
        if nm == 'G_base':
            out['feat_mismatch'] = float(np.mean(np.abs(f_te - Fte) > 1e-6) + np.mean(np.abs(f_tr - Ftr) > 1e-6)) / 2
            dec_my = s_te.sum(axis=(1, 2)) + b0
            out['dec_maxdiff'] = float(np.max(np.abs(dec_my - dec_sk)) / np.std(dec_sk))
        scale = np.std(s_tr.sum(axis=(1, 2)) + b0)  # 学習側の決定関数の SD
        out[nm] = s_te / scale
        out[nm + '_auc'] = roc_auc_score(y[te], s_te.sum(axis=(1, 2)))
    # dilation ごとの特徴量だけで G_base
    nfpd = mr.parameters[1]
    bounds = np.concatenate([[0], np.cumsum(nfpd * 84)])
    Ztr, Zte = sc.transform(Ftr), sc.transform(Fte)
    out['dil_auc'] = []
    for di in range(len(dil)):
        cols = slice(bounds[di], bounds[di + 1])
        r = RidgeClassifierCV(alphas=np.asarray(BASE_ALPHAS) * len(tr)).fit(Ztr[:, cols], y[tr])
        out['dil_auc'].append(roc_auc_score(y[te], r.decision_function(Zte[:, cols])))
    out['dilations'] = np.asarray(dil)
    out['nfpd'] = np.asarray(nfpd)
    if check:  # s19._feats(段階19 以降の特徴量)と同じか
        a, b = s19._feats(seed, X, tr, te)
        out['feat_same_s19'] = bool(np.allclose(a, sc.transform(Ftr)) and np.allclose(b, sc.transform(Fte)))
    return out


# ---------------------------------------------------------------- まとめ
def delta_t(S, y):
    """S: (n, n_dil, T) → Δ(t) (T,)、Δ_dil (n_dil,)。"""
    d = S[y == 1].mean(axis=0) - S[y == 0].mean(axis=0)
    return d.sum(axis=0), d.sum(axis=1), d


def win_stats(dt):
    tot = dt.sum()
    r = {'total': tot}
    for w, (a, b) in WIN.items():
        v = dt[a - 1:b].sum()
        r[f'{w}_sum'] = v
        r[f'{w}_share'] = v / tot
        r[f'{w}_perday'] = v / (b - a + 1)
    r['W3_minus_W2_perday'] = r['W3_perday'] - r['W2_perday']
    r['W1_minus_W2_perday'] = r['W1_perday'] - r['W2_perday']
    r['W3_minus_W1_perday'] = r['W3_perday'] - r['W1_perday']
    return r


def boot(S, y, muni, rng):
    """市町村単位のクラスターブートストラップ。win_stats の各値の分布。"""
    ms = np.unique(muni)
    idx = {m: np.flatnonzero(muni == m) for m in ms}
    St = S.sum(axis=1)  # (n, T)
    rows = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[m] for m in rng.choice(ms, len(ms), replace=True)])
        yy = y[pick]
        if yy.min() == yy.max():
            continue
        dt = St[pick][yy == 1].mean(axis=0) - St[pick][yy == 0].mean(axis=0)
        rows.append(win_stats(dt))
    return pd.DataFrame(rows)


def run(log, out_dir, seeds, n_rep):
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40) and len(meta) == 120 and not (meta.field_id == 515).any()
    X = np.load(os.path.join(D40, 'NP_full_X.npy'))
    assert X.shape == (120, 1, 59)
    y = meta.y.values.astype(int)
    muni = meta.muniCd.to_numpy(dtype=str)
    log(f'  120件(多収 {y.sum()} / 低収 {(1 - y).sum()})、入力 {X.shape}')
    sp = make_splits(y, muni, 5, 20, 0)
    n_fold = 5 * n_rep
    folds = [(tr, te) for _, _, tr, te in sp][:n_fold]
    part = os.path.join(out_dir, 'partial.pkl')
    t0 = time.time()
    if os.path.exists(part):
        with open(part, 'rb') as fh:
            saved = pickle.load(fh)
        assert saved['tag'] == (seeds, n_rep)
        res = saved['res']
        log('  途中結果を読み込んだ')
    else:
        jobs = [(s, k) for s in seeds for k in range(n_fold)]
        outs = Parallel(n_jobs=N_JOBS)(delayed(job)(s, X, folds[k][0], folds[k][1], y, check=(s == seeds[0] and k == 0))
                                       for s, k in jobs)
        res = dict(zip(jobs, outs))
        with open(part, 'wb') as fh:
            pickle.dump({'tag': (seeds, n_rep), 'res': res}, fh)
        log(f'  CV {len(jobs)} 組 {time.time() - t0:.0f}s')
    # 確認
    r0 = res[(seeds[0], 0)]
    log(f'  確認: 特徴量は s19._feats と同じ: {r0["feat_same_s19"]}')
    assert r0['feat_same_s19']
    mm = max(r['feat_mismatch'] for r in res.values())
    dd = max(r['dec_maxdiff'] for r in res.values())
    log(f'  確認: 自前の再計算と sktime の特徴量が違う要素の割合(最大の fold){mm:.2e}、'
        f'Σ_t s(t) + 切片 と decision_function の差の最大(決定関数の SD 比){dd:.2e}')
    assert mm < 1e-4 and dd < 1e-3, '再計算が sktime と合わない'
    auc_sk = np.mean([np.mean([res[(s, k)]['auc_sk'] for k in range(n_fold)]) for s in seeds])
    auc_g = np.mean([np.mean([res[(s, k)]['G_base_auc'] for k in range(n_fold)]) for s in seeds])
    log(f'  確認: G_base の全体 AUC(sktime の決定関数){auc_sk:.6f}、分解の和 {auc_g:.6f}、参照(段階42){REF_MAIN:.6f}')
    if len(seeds) == 10 and n_rep == 20:
        assert np.isclose(auc_sk, REF_MAIN, atol=1e-9), '保存済みの値と合わない'
    dil, nfpd = r0['dilations'], r0['nfpd']
    log(f'  dilation {dil.tolist()}、特徴量の数 {(nfpd * 84).tolist()}(padding = 4d)')
    alpha_top = np.mean([r['alpha_top'] for r in res.values()])
    log(f'  G_base で alpha が上限の fold の割合 {alpha_top:.3f}')

    # テスト側: 件ごとに全繰り返しで平均
    rows, perday, dilrows = [], [], []
    rng = np.random.default_rng(13)
    boots = {}
    for nm in CLF:
        acc = np.zeros((120,) + r0[nm].shape[1:])
        cnt = np.zeros(120)
        for (s, k), r in res.items():
            te = folds[k][1]
            acc[te] += r[nm]
            cnt[te] += 1
        assert (cnt == len(seeds) * n_rep).all()
        S = acc / cnt[:, None, None]
        dt, ddil, dmap = delta_t(S, y)
        auc_avg = roc_auc_score(y, S.sum(axis=(1, 2)))
        ws = win_stats(dt)
        b = boot(S, y, muni, rng)
        boots[nm] = b
        for key, v in ws.items():
            rows.append({'side': 'test', 'clf': nm, 'stat': key, 'value': v,
                         'lo': b[key].quantile(.025), 'hi': b[key].quantile(.975), 'n_boot': len(b)})
        perday.append(pd.DataFrame({'side': 'test', 'clf': nm, 't': np.arange(1, 60), 'delta': dt,
                                    **{f'd{int(d)}': dmap[i] for i, d in enumerate(dil)}}))
        for i, d in enumerate(dil):
            dilrows.append({'side': 'test', 'clf': nm, 'dilation': int(d), 'n_feat': int(nfpd[i] * 84),
                            'delta': ddil[i], 'share': ddil[i] / dt.sum()})
        log(f'\n[テスト側 {nm}] 件ごとに平均したスコアの AUC {auc_avg:.4f}(fold ごとの AUC の平均 '
            f'{np.mean([res[(s, k)][nm + "_auc"] for s in seeds for k in range(n_fold)]):.4f})')
        log('  ' + '  '.join(f'{k}={v:+.4f}' for k, v in ws.items()))

    # 学習側: 全120件で学習(乱数ごと)
    from sktime.transformations.panel.rocket import MiniRocket

    def full_job(seed):
        mr = MiniRocket(num_kernels=N_KERNELS, random_state=seed).fit(X)
        F = np.asarray(mr.transform(X), dtype=float)
        sc, rc, models = fit_models(F, y)
        o = {'alpha': rc.alpha_ / len(y)}
        for nm, (coef, b0) in models.items():
            _, s_all = decompose(X, mr.parameters, coef)
            o[nm] = s_all / np.std(s_all.sum(axis=(1, 2)) + b0)
        return o
    fo = Parallel(n_jobs=min(N_JOBS, len(seeds)))(delayed(full_job)(s) for s in seeds)
    log(f'\n[学習側] 全120件で学習したときの alpha / n: {[round(float(o["alpha"]), 3) for o in fo]}')
    for nm in CLF:
        S = np.mean([o[nm] for o in fo], axis=0)
        dt, ddil, dmap = delta_t(S, y)
        ws = win_stats(dt)
        b = boot(S, y, muni, rng)
        for key, v in ws.items():
            rows.append({'side': 'train', 'clf': nm, 'stat': key, 'value': v,
                         'lo': b[key].quantile(.025), 'hi': b[key].quantile(.975), 'n_boot': len(b)})
        perday.append(pd.DataFrame({'side': 'train', 'clf': nm, 't': np.arange(1, 60), 'delta': dt,
                                    **{f'd{int(d)}': dmap[i] for i, d in enumerate(dil)}}))
        for i, d in enumerate(dil):
            dilrows.append({'side': 'train', 'clf': nm, 'dilation': int(d), 'n_feat': int(nfpd[i] * 84),
                            'delta': ddil[i], 'share': ddil[i] / dt.sum()})
        log(f'[学習側 {nm}] ' + '  '.join(f'{k}={v:+.4f}' for k, v in ws.items()))

    # dilation ごとの CV の AUC
    da = np.array([[res[(s, k)]['dil_auc'] for k in range(n_fold)] for s in seeds])  # (seed, fold, n_dil)
    per_seed = da.mean(axis=1)
    dil_auc = pd.DataFrame({'dilation': dil.astype(int), 'n_feat': (nfpd * 84).astype(int),
                            'cv_auc': per_seed.mean(axis=0), 'seed_min': per_seed.min(axis=0),
                            'seed_max': per_seed.max(axis=0)})
    dil_df = pd.DataFrame(dilrows).merge(dil_auc[['dilation', 'cv_auc', 'seed_min', 'seed_max']], on='dilation')
    summ = pd.DataFrame(rows)
    pdays = pd.concat(perday)
    summ.to_csv(os.path.join(out_dir, 'window_summary.csv'), index=False, encoding='utf-8-sig')
    pdays.to_csv(os.path.join(out_dir, 'delta_by_day.csv'), index=False, encoding='utf-8-sig')
    dil_df.to_csv(os.path.join(out_dir, 'dilation_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[窓ごと](lo / hi = 市町村単位のクラスターブートストラップの95%区間)\n' + summ.round(4).to_string(index=False))
    log('\n[dilation ごと]\n' + dil_df.round(4).to_string(index=False))
    # 5日ごとの Δ(記述用)
    pdays['bin'] = ((pdays.t - 1) // 5) * 5 + 1
    tb = pdays.groupby(['side', 'clf', 'bin']).delta.sum().unstack('bin')
    log('\n[5日ごとの Δ の和(列 = 開始日)]\n' + tb.round(4).to_string())
    tb.to_csv(os.path.join(out_dir, 'delta_5day.csv'), encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part != 'main' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A013({args.part})  並列数 {N_JOBS}')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 1)
    else:
        run(log, out_dir, list(range(10)), 20)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
