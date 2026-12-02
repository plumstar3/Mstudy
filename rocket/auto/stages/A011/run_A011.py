"""
A011(AEXP-011): NP_full で alpha の張り付きを外した確認(Q-018)。

入力・特徴量は段階41 と同じ(保存済みの NP_full、120件、MiniRocket 乱数0〜9 → StandardScaler(with_mean=False))。
分類器の alpha の選び方だけを変える:
  - G_base: RidgeClassifierCV(logspace(−3, 3, 10) × n_train)(段階41・42、AEXP-010 の再現の確認用。置換の p は数えない)
  - G_wide: RidgeClassifierCV(logspace(−3, 6, 19) × n_train)(GCV = 学習データの中の LOO)
  - I_auc : 同じ19個の候補から、学習データの中の GroupKFold(4)(groups = muniCd、ラベルを使わない分割)で
            内側のテスト fold の AUC の平均が最大の alpha を選び(同点は小さい alpha)、学習データ全体で学習し直す
  - 記述: alpha を19個に固定したときのテスト AUC、alpha → ∞ の極限(w = Xcᵀ(y − ȳ)、重心の差の方向)
評価: ① 主の評価 make_splits(y, muniCd, 5, 20, 0)、② LOYO(AEXP-010 と同じ。主は2016年テスト)。
置換は市町村×年の中で120件すべてのラベルを並べ替え(①②で同じ)、default_rng([14, i])、置換ごとに alpha を選び直す。
RidgeClassifierCV(GCV)は sklearn 1.5.1 の _RidgeGCV の eigen モードと同じ式で、置換をまとめて解く
(段階6 の run_stage6_local._batched_ridge と同じ。観測ラベルは sklearn と照合し、GCV がほぼ同点・決定関数がほぼ同じ
置換は sklearn で学習し直す)。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A011\\run_A011.py --part trial   (確認と所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A011\\run_A011.py --part main    (本番)
出力: rocket/auto/outputs/A011/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import linalg
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage20'))
import run_stage20 as s20  # noqa: E402,F401  (sys.path に stage19・stage6 を入れるため)
import run_stage19 as s19  # noqa: E402
from run_stage19 import BASE_ALPHAS, N_JOBS  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

D40 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage40')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A011')
WIDE = np.logspace(-3, 6, 19)
TOP_OLD = int(np.flatnonzero(np.isclose(WIDE, 1e3))[0])  # 元の上限(1000)の位置 = 12
PERM_BASE = 14
TIE_RTOL = 1e-9
SETS = ['G_base', 'G_wide', 'I_auc']
TYPES = ['ALL', 'W', 'B']
REF_MAIN = 0.652228721003754   # 段階42 NP_full(outputs/stage42/perm1000_summary.csv)
REF_LOYO16 = None              # AEXP-010(auto/outputs/A010/summary.csv から読む)


# ---------------------------------------------------------------- Ridge(置換をまとめて、全 alpha の決定関数)
def ridge_path(Ftr, Fte, Ytr, base):
    """RidgeClassifierCV と同じ式で、alpha = base × n の各値について GCV スコア (nA, P) と決定関数 (nA, P, n_te)。"""
    n = len(Ftr)
    alphas = np.asarray(base) * n
    X_offset = Ftr.mean(axis=0)
    Xc = Ftr - X_offset
    eigvals, Q = linalg.eigh(Xc @ Xc.T + 1.0)
    intercept_dim = np.argmax(np.abs(np.full(n, 1 / np.sqrt(n)) @ Q))
    Y = (2.0 * Ytr - 1.0).T  # (n, P)
    y_offset = Y.mean(axis=0)
    QT_y = Q.T @ (Y - y_offset)
    Kte = (Fte - X_offset) @ Xc.T  # (n_te, n)
    gcv, dec = [], []
    for a in alphas:
        w = 1.0 / (eigvals + float(a))
        w[intercept_dim] = 0
        c = Q @ (w[:, None] * QT_y)
        gd = (w * Q ** 2).sum(axis=-1)
        gcv.append(-((c / gd[:, None]) ** 2).mean(axis=0))
        dec.append((Kte @ c + y_offset).T)
    return alphas, np.array(gcv), np.array(dec), Kte @ (Y - y_offset)


def pair_stats(dec, L, masks):
    """dec, L: (P, m)。種類ごとに (一致の和 (P,), ペア数 (P,))。同点は0.5。"""
    g = (dec[:, :, None] > dec[:, None, :]) + 0.5 * (dec[:, :, None] == dec[:, None, :])
    pn = (L[:, :, None] == 1) & (L[:, None, :] == 0)
    out = {}
    for t, m in masks.items():
        w = pn & m[None]
        out[t] = ((g * w).sum(axis=(1, 2)), w.sum(axis=(1, 2)))
    return out


def auc_rows(dec, L):
    s, n = pair_stats(dec, L, {'ALL': np.ones((dec.shape[1], dec.shape[1]), bool)})['ALL']
    return s / n


def select_gcv(Ftr, Fte, Ytr, base, gcv, dec):
    P = Ytr.shape[0]
    best = np.argmax(gcv, axis=0)
    d = dec[best, np.arange(P)]  # (P, n_te)
    s_best = gcv[best, np.arange(P)]
    gap = np.abs(gcv - s_best)
    gap[best, np.arange(P)] = np.inf
    unsure = gap.min(axis=0) <= TIE_RTOL * np.abs(s_best)
    scale = np.abs(d).max(axis=1, keepdims=True)
    unsure |= (np.abs(d) <= TIE_RTOL * scale).any(axis=1)
    unsure |= (np.diff(np.sort(d, axis=1), axis=1) <= TIE_RTOL * scale).any(axis=1)
    alphas = np.asarray(base) * len(Ftr)
    ref = RidgeClassifierCV(alphas=alphas).fit(Ftr, Ytr[0])
    rd = ref.decision_function(Fte)
    ok = bool(np.isclose(ref.alpha_, alphas[best[0]]) and np.allclose(d[0], rd, rtol=1e-7, atol=1e-10))
    d[0] = rd
    best[0] = int(np.flatnonzero(np.isclose(alphas, ref.alpha_))[0])
    redo = np.flatnonzero(unsure[1:]) + 1
    for i in redo:
        r = RidgeClassifierCV(alphas=alphas).fit(Ftr, Ytr[i])
        d[i] = r.decision_function(Fte)
        best[i] = int(np.flatnonzero(np.isclose(alphas, r.alpha_))[0])
    return best, d, ok, len(redo)


def inner_auc(Ftr, Ytr, groups_tr):
    """内側の GroupKFold(4) の AUC の平均 (nA, P)。"""
    acc = np.zeros((len(WIDE), Ytr.shape[0]))
    sp = list(GroupKFold(n_splits=4).split(Ftr, groups=groups_tr))
    for itr, ite in sp:
        _, _, dI, _ = ridge_path(Ftr[itr], Ftr[ite], Ytr[:, itr], WIDE)
        for k in range(len(WIDE)):
            acc[k] += auc_rows(dI[k], Ytr[:, ite])
    return acc / len(sp), sp


def job(seed, X, tr, te, Yall, groups_tr, my_te):
    Ftr, Fte = s19._feats(seed, X, tr, te)
    Ytr, Yte = Yall[:, tr], Yall[:, te]
    same = my_te[:, None] == my_te[None, :]
    masks = {'ALL': np.ones_like(same), 'W': same, 'B': ~same}
    out = {'ok': True, 'n_redo': 0}
    paths = {}
    for nm, base in [('G_base', BASE_ALPHAS), ('G_wide', WIDE)]:
        _, gcv, dec, dinf = ridge_path(Ftr, Fte, Ytr, base)
        paths[nm] = dec
        best, d, ok, nr = select_gcv(Ftr, Fte, Ytr, base, gcv, dec)
        out['ok'] &= ok
        out['n_redo'] += nr
        out[nm] = {'best': best, 'pairs': pair_stats(d, Yte, masks), 'dec0': d[0]}
    ia, _ = inner_auc(Ftr, Ytr, groups_tr)
    best = np.argmax(ia, axis=0)
    d = paths['G_wide'][best, np.arange(Ytr.shape[0])]
    out['I_auc'] = {'best': best, 'pairs': pair_stats(d, Yte, masks), 'dec0': d[0]}
    out['fixed_auc'] = auc_rows(paths['G_wide'][:, 0], np.repeat(Yte[:1], len(WIDE), axis=0))  # (19,)
    out['inf_auc'] = roc_auc_score(Yte[0], dinf[:, 0])
    out['inner_auc_obs'] = ia[:, 0]
    return out


# ---------------------------------------------------------------- 確認(内側の AUC を sklearn で1つずつ)
def check_inner(X, tr, groups_tr, y, seed, log):
    Ftr, _ = s19._feats(seed, X, tr, tr[:2])
    ia, sp = inner_auc(Ftr, y[tr][None], groups_tr)
    ref = np.zeros(len(WIDE))
    for itr, ite in sp:
        for k, b in enumerate(WIDE):
            m = RidgeClassifier(alpha=b * len(itr)).fit(Ftr[itr], y[tr][itr])
            ref[k] += roc_auc_score(y[tr][ite], m.decision_function(Ftr[ite]))
    ref /= len(sp)
    ok = np.allclose(ia[:, 0], ref, rtol=0, atol=1e-10)
    log(f'  確認: 内側の CV の AUC(19個の alpha)= sklearn RidgeClassifier を1つずつ: {ok}(最大差 '
        f'{np.abs(ia[:, 0] - ref).max():.1e})。内側の fold の件数 ' + '・'.join(str(len(i)) for _, i in sp))
    assert ok


# ---------------------------------------------------------------- まとめ
def summarize(res, folds_meta, seeds, P, design):
    """design: 'main'(fold の AUC の平均)/ 'loyo'(テストの年ごと)。行0 = 観測、1.. = 置換。"""
    rows, desc = [], {}
    for nm in SETS:
        if design == 'main':
            per_seed = []
            for s in seeds:
                a = np.mean([res[(s, k)][nm]['pairs']['ALL'][0] / res[(s, k)][nm]['pairs']['ALL'][1]
                             for k in range(len(folds_meta))], axis=0)
                per_seed.append(a)
            mets = {'ALL': np.array(per_seed)}
            for t in ['W', 'B']:  # 全 fold のペアをまとめる(ペア数で重み付け)
                mets[t] = np.array([sum(res[(s, k)][nm]['pairs'][t][0] for k in range(len(folds_meta))) /
                                    sum(res[(s, k)][nm]['pairs'][t][1] for k in range(len(folds_meta))) for s in seeds])
        else:
            mets = {}
            for k, Y in enumerate(folds_meta):
                for t in TYPES:
                    mets[f'{t}_{Y}'] = np.array([res[(s, k)][nm]['pairs'][t][0] / res[(s, k)][nm]['pairs'][t][1]
                                                 for s in seeds])
        best = np.concatenate([[res[(s, k)][nm]['best'][0] for k in range(len(folds_meta))] for s in seeds])
        best_null = np.concatenate([np.concatenate([res[(s, k)][nm]['best'][1:] for k in range(len(folds_meta))])
                                    for s in seeds])
        top = len(BASE_ALPHAS) - 1 if nm == 'G_base' else len(WIDE) - 1
        desc[nm] = {'at_top': float(np.mean(best == top)), 'at_top_null': float(np.mean(best_null == top)),
                    'ge_old_top': float(np.mean(best >= TOP_OLD)) if nm != 'G_base' else np.nan,
                    'best_hist': np.bincount(best, minlength=top + 1)}
        for m, v in mets.items():
            obs, nl = v[:, 0], np.nanmean(v[:, 1:], axis=0)
            rows.append({'design': design, 'config': nm, 'metric': m, 'auc': obs.mean(), 'seed_min': obs.min(),
                         'seed_max': obs.max(), 'null_mean': nl.mean(), 'null_sd': nl.std(),
                         'null_q95': np.quantile(nl, .95), 'p': (1 + int(np.sum(nl >= obs.mean()))) / (1 + P),
                         'p_lower': (1 + int(np.sum(nl <= obs.mean()))) / (1 + P), 'n_perm': P,
                         'alpha_at_top': desc[nm]['at_top'], 'alpha_at_top_null': desc[nm]['at_top_null'],
                         'alpha_ge_old_top': desc[nm]['ge_old_top']})
    return pd.DataFrame(rows), desc


def run(log, out_dir, seeds, P):
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40) and len(meta) == 120 and not (meta.field_id == 515).any()
    X = np.load(os.path.join(D40, 'NP_full_X.npy'))
    assert X.shape[0] == 120
    y = meta.y.values.astype(int)
    muni = meta.muniCd.to_numpy(dtype=str)
    my = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.values
    log(f'  120件(多収 {y.sum()} / 低収 {(1 - y).sum()})、入力 {X.shape}')
    Yall = np.vstack([y] + [permute_within(y, my, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).astype(int)
    designs = {}
    sp = make_splits(y, muni, 5, 20, 0)
    designs['main'] = ([(tr, te) for _, _, tr, te in sp], list(range(len(sp))))
    lf = []
    for Y in [2016, 2017]:
        tr, te = np.flatnonzero(yr != Y), np.flatnonzero(yr == Y)
        log(f'  LOYO テスト {Y}年: 学習 {len(tr)} 件・{len(set(muni[tr]))} 市町村、テスト {len(te)} 件')
        lf.append((tr, te))
    designs['loyo'] = (lf, [2016, 2017])
    check_inner(X, sp[0][2], muni[sp[0][2]], y, seeds[0], log)
    check_inner(X, lf[0][0], muni[lf[0][0]], y, seeds[0], log)
    a10 = pd.read_csv(os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A010', 'summary.csv'), encoding='utf-8-sig')
    ref16 = float(a10[a10.metric == 'ALL_2016']['mean'].iloc[0])
    allrows, alldesc = [], {}
    for dname, (folds, fmeta) in designs.items():
        part = os.path.join(out_dir, f'partial_{dname}.pkl')
        t0 = time.time()
        if os.path.exists(part):
            with open(part, 'rb') as fh:
                saved = pickle.load(fh)
            assert saved['tag'] == (seeds, P)
            res = saved['res']
            log(f'\n[{dname}] 途中結果を読み込んだ')
        else:
            jobs = [(s, k) for s in seeds for k in range(len(folds))]
            outs = Parallel(n_jobs=N_JOBS)(delayed(job)(s, X, folds[k][0], folds[k][1], Yall, muni[folds[k][0]],
                                                        my[folds[k][1]]) for s, k in jobs)
            assert all(o['ok'] for o in outs), '観測ラベルで、まとめて解いた結果が sklearn と一致しない'
            res = dict(zip(jobs, outs))
            with open(part, 'wb') as fh:
                pickle.dump({'tag': (seeds, P), 'res': res}, fh)
            log(f'\n[{dname}] {len(jobs)} 組 {time.time() - t0:.0f}s、sklearn で学習し直した置換 '
                f'{sum(o["n_redo"] for o in outs)}')
        sm, desc = summarize(res, fmeta, seeds, P, dname)
        allrows.append(sm)
        alldesc[dname] = desc
        # 再現の確認
        g = sm[(sm.config == 'G_base') & (sm.metric == ('ALL' if dname == 'main' else 'ALL_2016'))].auc.iloc[0]
        ref = REF_MAIN if dname == 'main' else ref16
        log(f'  確認: G_base の観測 AUC {g:.6f}、参照(段階42 / AEXP-010){ref:.6f}'
            f'{"(乱数0〜9 のときだけ比べる)" if len(seeds) < 10 else ""}')
        if len(seeds) == 10:
            assert np.isclose(g, ref, rtol=0, atol=1e-9), '保存済みの値と合わない'
        # 固定 alpha の曲線・極限(観測、記述)
        nf = len(fmeta)
        fx = np.array([[res[(s, k)]['fixed_auc'] for k in range(nf)] for s in seeds])  # (seed, fold, 19)
        inf = np.array([[res[(s, k)]['inf_auc'] for k in range(nf)] for s in seeds])
        ia = np.array([[res[(s, k)]['inner_auc_obs'] for k in range(nf)] for s in seeds])
        cols = ['all'] if dname == 'main' else [str(Y) for Y in fmeta]
        frows = []
        for j, b in enumerate(WIDE):
            r = {'design': dname, 'alpha_over_n': b}
            if dname == 'main':
                r['test_auc'] = fx[:, :, j].mean()
                r['inner_auc'] = ia[:, :, j].mean()
            else:
                for k, c in enumerate(cols):
                    r[f'test_auc_{c}'] = fx[:, k, j].mean()
                    r[f'inner_auc_{c}'] = ia[:, k, j].mean()
            frows.append(r)
        r = {'design': dname, 'alpha_over_n': np.inf}
        if dname == 'main':
            r['test_auc'] = inf.mean()
        else:
            for k, c in enumerate(cols):
                r[f'test_auc_{c}'] = inf[:, k].mean()
        frows.append(r)
        fdf = pd.DataFrame(frows)
        fdf.to_csv(os.path.join(out_dir, f'fixed_alpha_{dname}.csv'), index=False, encoding='utf-8-sig')
        log(f'\n[{dname}] alpha を固定したときのテスト AUC(観測、乱数平均)\n' + fdf.round(4).to_string(index=False))
        for nm in SETS:
            log(f'  {nm}: 選ばれた alpha の位置の分布(観測、全 fold・乱数) {alldesc[dname][nm]["best_hist"].tolist()}')
        # スコアの保存
        recs = []
        for s in seeds:
            for k in range(nf):
                te = folds[k][1]
                for nm in SETS:
                    recs.append(pd.DataFrame({'design': dname, 'config': nm, 'seed': s, 'fold': k,
                                              'field_id': meta.field_id.values[te], 'year': yr[te], 'y': y[te],
                                              'score': res[(s, k)][nm]['dec0'],
                                              'alpha_idx': res[(s, k)][nm]['best'][0]}))
        pd.concat(recs).to_csv(os.path.join(out_dir, f'scores_{dname}.csv'), index=False, encoding='utf-8-sig')
    sm = pd.concat(allrows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))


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
    log(f'A011({args.part})  並列数 {N_JOBS}')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20)
    else:
        run(log, out_dir, list(range(10)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
