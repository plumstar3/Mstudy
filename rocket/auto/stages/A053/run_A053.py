"""
A053(AEXP-053): NP のカーネルの乱数のアンサンブル(Q-073、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)。各 fold・カーネルの乱数 s ごとに段階39 と同じ MiniRocket(9,996)→
StandardScaler(with_mean=False) を学習データで fit(s6.fold_features)し、RidgeClassifierCV(alphas =
logspace(−3, 3, 10) × n_train、GCV)と同じ計算を核の形で観測と置換をまとめて解く(観測は sklearn と一致を確認)。
  NP_ens   fold ごとに乱数0〜9 の決定関数の和(主)
  NP_ensr  fold ごとに各乱数の決定関数をテスト fold の中の順位に直して平均(参考)
置換は市町村×年の中の並べ替え default_rng([0, i])(段階13 の perm_sets と同じ)。置換ごとに10個の Ridge を学習し直して足す。
記述: 乱数10〜19 のアンサンブル(置換なし)、足す乱数の数 k ごとの AUC、地域内 W。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A053/run_A053.py --part trial   (乱数0〜1・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A053/run_A053.py --part main    (乱数0〜9・置換1000・ブートストラップ2000、記述は乱数10〜19)
出力: rocket/auto/outputs/A053/(試運転は trial/)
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
from scipy.stats import rankdata
from sklearn.linear_model import RidgeClassifierCV

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A053')
REF_NP = os.path.join(O39, 'partial_NP.pkl')
BASE_ALPHAS = np.asarray(s6.BASE_ALPHAS)


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def ridge_batch(Ftr, Fte, Y, alphas):
    """RidgeClassifierCV(GCV、切片あり、重みなし)を行ごとのラベルでまとめて解く。核の固有分解は1回。
    Y: (m, n) の {0, 1}。戻り値: 決定関数 (m, n_te)、選んだ alpha (m,)、あいまいな行 (m,)。"""
    n = Ftr.shape[0]
    K0 = Ftr @ Ftr.T
    Kt0 = Fte @ Ftr.T
    T = 2.0 * Y - 1.0
    ybar = T.mean(1)
    yc = T - ybar[:, None]
    k0w = K0.mean(0)
    c0 = k0w.mean()
    Ks = K0 - k0w[:, None] - k0w[None, :] + c0 + 1.0
    ev, Q = np.linalg.eigh(Ks)
    QTy = yc @ Q                                     # (m, n)
    idim = np.abs(Q.T @ (np.ones(n) / np.sqrt(n))).argmax()
    Q2 = Q ** 2
    scores, coefs = [], []
    for a in alphas:
        wv = 1.0 / (ev + a)
        wv[idim] = 0.0
        c = (QTy * wv) @ Q.T                         # (m, n)
        G = Q2 @ wv                                  # (n,)
        scores.append(-((c / G) ** 2).mean(1))
        coefs.append(c)
    scores = np.stack(scores, 1)
    best = scores.argmax(1)                          # 同点は先の alpha(sklearn と同じ)
    srt = np.sort(scores, 1)
    unsure = np.abs(srt[:, -1] - srt[:, -2]) <= 1e-9 * np.abs(srt[:, -1])
    c = np.stack(coefs, 1)[np.arange(len(best)), best]
    ktw = Kt0.mean(1)
    Ktc = Kt0 - ktw[:, None] - k0w[None, :] + c0
    dec = c @ Ktc.T + ybar[:, None]
    return dec, alphas[best], unsure


def sk_fit(Ftr, Fte, y, alphas):
    clf = RidgeClassifierCV(alphas=alphas).fit(Ftr, y)
    return clf.decision_function(Fte), clf.alpha_


def fold_job(Ftr, Fte, tr, Yall, n_check):
    alphas = BASE_ALPHAS * len(tr)
    Ytr = Yall[:, tr]
    dec, al, unsure = ridge_batch(Ftr, Fte, Ytr, alphas)
    max_dev, al_ok = 0.0, True
    for j in range(min(n_check, len(Ytr))):
        d_sk, a_sk = sk_fit(Ftr, Fte, Ytr[j], alphas)
        max_dev = max(max_dev, float(np.abs(d_sk - dec[j]).max() / (np.abs(d_sk).max() + 1e-12)))
        al_ok &= bool(np.isclose(a_sk, al[j]))
    redo = np.flatnonzero(unsure)
    for j in redo:
        dec[j], al[j] = sk_fit(Ftr, Fte, Ytr[j], alphas)
    return dec, al / len(tr), max_dev, al_ok, len(redo)


def fold_auc(dec, Yte):
    """行ごとの AUC(順位の式、同順位は平均順位)。片方のクラスしかない行は nan。"""
    R = rankdata(dec, axis=1)
    pos = Yte == 1
    n1 = pos.sum(1)
    n0 = pos.shape[1] - n1
    with np.errstate(invalid='ignore', divide='ignore'):
        a = ((R * pos).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def bacc_rows(dec, Y):
    pred = dec > 0
    pos = Y == 1
    with np.errstate(invalid='ignore', divide='ignore'):
        tpr = (pred & pos).sum(1) / pos.sum(1)
        tnr = (~pred & ~pos).sum(1) / (~pos).sum(1)
    return np.nanmean(np.c_[tpr, tnr], axis=1)


def run_seed(seed, X, sp, Yall, n_check, out_dir, log):
    """1つの乱数の全 fold の決定関数 dec_all (N_REPEATS, m, n) と alpha 上限の割合。途中結果はファイルに保存。"""
    f = os.path.join(out_dir, f'dec_seed{seed}_m{len(Yall)}.npy')
    fa = os.path.join(out_dir, f'alpha_seed{seed}_m{len(Yall)}.npy')
    if os.path.exists(f) and os.path.exists(fa):
        log(f'    乱数{seed}: 途中結果を読み込んだ')
        return np.load(f), np.load(fa)
    t0 = time.time()
    feats = s6.fold_features('minirocket', seed, X, sp)
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(Ftr, Fte, tr, Yall, n_check)
                                      for (r, k, tr, te), (Ftr, Fte) in zip(sp, feats))
    del feats
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    n_redo = sum(x[4] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
    dec_all = np.full((s6.N_REPEATS, len(Yall), Yall.shape[1]), np.nan)
    amax = np.zeros((len(sp), len(Yall)), dtype=bool)
    for k, ((r, _, tr, te), (dec, al, *_)) in enumerate(zip(sp, res)):
        dec_all[r][:, te] = dec
        amax[k] = np.isclose(al, BASE_ALPHAS[-1])
    np.save(f, dec_all)
    np.save(fa, amax)
    log(f'    乱数{seed}: sklearn との最大相対差 {max_dev:.1e}・学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    return dec_all, amax


def fold_aucs(dec_all, sp, Yall, rank=False):
    """dec_all (N_REPEATS, m, n) → fold ごとの AUC (n_fold, m) と bacc (n_fold, m)。"""
    A = np.full((len(sp), len(Yall)), np.nan)
    B = np.full((len(sp), len(Yall)), np.nan)
    for k, (r, _, tr, te) in enumerate(sp):
        d = dec_all[r][:, te]
        A[k] = fold_auc(d, Yall[:, te])
        B[k] = bacc_rows(d, Yall[:, te])
    return A, B


def rank_in_fold(dec_all, sp):
    out = np.full_like(dec_all, np.nan)
    for r, _, tr, te in sp:
        out[r][:, te] = rankdata(dec_all[r][:, te], axis=1)
    return out


def load_ref(seeds):
    saved = pickle.load(open(REF_NP, 'rb'))
    assert saved['tag']['n'] == 120 and saved['tag']['seeds'][:len(seeds)] == seeds
    out = saved['out']
    return {'S': out['S'][:len(seeds)], 'seed': [r for r in out['seed'] if r['seed'] in seeds]}


def run(log, out_dir, seeds, P, n_boot, seeds_b):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')

    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    Ym = s13.perm_sets('median', meta, P)[0]
    ok_perm = np.array_equal(y[PI], Ym)
    log(f'  確認1 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm
    Yall = np.vstack([y, y[PI]]).astype(float)
    refs = load_ref(seeds)

    # 乱数ごとの決定関数(観測 + 置換)
    t0 = time.time()
    log(f'\n[乱数 {seeds[0]}〜{seeds[-1]}、観測 + 置換 {P} 回]')
    decs, amaxs, seed_rows = [], [], []
    for si, seed in enumerate(seeds):
        dec_all, amax = run_seed(seed, X, sp, Yall, 3 if si == 0 else 1, out_dir, log)
        A, B = fold_aucs(dec_all, sp, Yall)
        a_obs = np.nanmean(A[:, 0])
        sv = refs['seed'][si]['all_auc']
        ok = np.isclose(a_obs, sv, rtol=0, atol=1e-9)
        ok_S = np.allclose(dec_all[:, 0, :], refs['S'][si], rtol=1e-6, atol=1e-9)
        log(f'    乱数{seed}: 全体 AUC {a_obs:.6f}(段階39 の保存値 {sv:.6f}、一致 {ok}、OOF スコアの一致 {ok_S})'
            f'  alpha 上限 {amax[:, 0].mean():.2f}(置換 {amax[:, 1:].mean() if P else np.nan:.2f})')
        if not (ok and ok_S):
            raise SystemExit('段階39 の保存値と一致しない。止めて報告する')
        seed_rows.append({'seed': seed, 'all_auc': a_obs, 'all_bacc': np.nanmean(B[:, 0]), 'null_auc_mean': np.nanmean(A[:, 1:]),
                          'alpha_at_max': amax[:, 0].mean(), 'alpha_at_max_perm': amax[:, 1:].mean() if P else np.nan})
        decs.append(dec_all)
        amaxs.append(amax)
    log(f'  [{time.time() - t0:.0f}s]')

    # アンサンブル
    E = np.sum(decs, axis=0)
    Er = np.sum([rank_in_fold(d, sp) for d in decs], axis=0) / len(decs)
    per_seed_null = np.mean([np.nanmean(fold_aucs(d, sp, Yall)[0], 0) for d in decs], 0)  # 乱数の平均 AUC の帰無(記述)
    rows = []
    res = {}
    for nm, role, D in (('NP_ens', '主', E), ('NP_ensr', '参考', Er)):
        A, B = fold_aucs(D, sp, Yall)
        aa, bb = np.nanmean(A, 0), np.nanmean(B, 0)
        a, null = aa[0], aa[1:]
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        pb = (int(np.sum(bb[1:] >= bb[0])) + 1) / (P + 1)
        lo, hi = wilson(p, P)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), np.c_[bb[1:], null])
        rows.append({'role': role, 'config': nm, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'bacc': bb[0] if nm == 'NP_ens' else np.nan, 'p_bacc': pb if nm == 'NP_ens' else np.nan,
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'null_sd': np.nanstd(null),
                     'p': p, 'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
        log(f'  {nm}({role}): AUC {a:.4f}、帰無の平均 {np.nanmean(null):.4f}・95%点 {rows[-1]["auc_null_q95"]:.4f}、'
            f'p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
        S = np.repeat(D[:, 0, :][None], len(seeds), axis=0)
        res[nm] = {'S': S, 'seed': [{'seed': s, 'all_auc': a} for s in seeds]}
    ps = pd.DataFrame(seed_rows)
    a_np = ps.all_auc.mean()
    p_np = (int(np.sum(per_seed_null >= a_np)) + 1) / (P + 1)
    rows.append({'role': '参照(乱数ごとの AUC の平均 = 段階39 の NP、置換は同じ並べ方で計算し直し)', 'config': 'NP', 'n': 120,
                 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P, 'auc': a_np, 'bacc': ps.all_bacc.mean(),
                 'null_mean': np.nanmean(per_seed_null), 'auc_null_q95': np.nanquantile(per_seed_null, .95),
                 'null_sd': np.nanstd(per_seed_null), 'p': p_np, 'alpha_at_max': ps.alpha_at_max.mean()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 差(市町村単位のクラスターブートストラップ)
    res['NP'] = refs
    pairs = [('NP_ens', 'NP'), ('NP_ensr', 'NP'), ('NP_ens', 'NP_ensr')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, N0 = {}, None
    for nm in ['NP_ens', 'NP_ensr', 'NP']:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    dW = bootW['NP_ens'] - bootW['NP']
    dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': 'NP_ens − NP',
                                       'point_pooled_pairs': pooledW['NP_ens'] - pooledW['NP'], 'boot_q025': dW.quantile(.025),
                                       'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(), 'n_boot': n_boot}])],
                   ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))

    # 記述: 足す乱数の数 k
    krows = []
    for kk in [1, 2, 3, 5, 10]:
        if kk > len(seeds):
            continue
        Ek = np.sum([d[:, :1, :] for d in decs[:kk]], axis=0)
        krows.append({'k': kk, 'auc_ens': np.nanmean(fold_aucs(Ek, sp, Yall[:1])[0]),
                      'mean_single_auc': ps.all_auc.iloc[:kk].mean()})
    kd = pd.DataFrame(krows)
    kd.to_csv(os.path.join(out_dir, 'by_k.csv'), index=False, encoding='utf-8-sig')
    log('\n[足す乱数の数 k ごと(乱数0〜 の先頭 k 個、記述)]\n' + kd.round(4).to_string(index=False))

    # 記述: 乱数の間の OOF スコアの相関
    cors = [np.corrcoef(decs[a][r, 0], decs[b][r, 0])[0, 1] for a in range(len(decs)) for b in range(a + 1, len(decs))
            for r in range(s6.N_REPEATS)]
    if cors:
        log(f'  乱数どうしの OOF スコアの Pearson 相関(記述): 平均 {np.mean(cors):.3f}(最小 {np.min(cors):.3f})')
    del decs

    # 記述: 乱数10〜19(置換なし)
    if seeds_b:
        log(f'\n[乱数 {seeds_b[0]}〜{seeds_b[-1]}、観測だけ(記述)]')
        decs_b, rb = [], []
        for seed in seeds_b:
            dec_all, amax = run_seed(seed, X, sp, Yall[:1], 1, out_dir, log)
            rb.append({'seed': seed, 'all_auc': np.nanmean(fold_aucs(dec_all, sp, Yall[:1])[0]), 'alpha_at_max': amax.mean()})
            decs_b.append(dec_all)
        rb = pd.DataFrame(rb)
        a_ens_b = np.nanmean(fold_aucs(np.sum(decs_b, 0), sp, Yall[:1])[0])
        rb.to_csv(os.path.join(out_dir, 'per_seed_b.csv'), index=False, encoding='utf-8-sig')
        log(f'  乱数ごとの AUC の平均 {rb.all_auc.mean():.4f}(乱数 {rb.all_auc.min():.4f}〜{rb.all_auc.max():.4f})、'
            f'アンサンブル NP_ens_b {a_ens_b:.4f}、差 {a_ens_b - rb.all_auc.mean():+.4f}')
        pd.DataFrame([{'config': 'NP_ens_b', 'kernel_seeds': f'{seeds_b[0]}-{seeds_b[-1]}', 'auc_ens': a_ens_b,
                       'mean_single_auc': rb.all_auc.mean()}]).to_csv(os.path.join(out_dir, 'ens_b.csv'), index=False,
                                                                      encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A053({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-073')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20, 100, [10])
    else:
        run(log, out_dir, list(range(10)), 1000, 2000, list(range(10, 20)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
