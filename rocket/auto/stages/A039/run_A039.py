"""
A039(AEXP-039): 収量が集団の中央から遠い件ほど重くした重み付き Ridge で NP を学習する(Q-058、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)。各 fold で段階39 と同じ MiniRocket(9,996)→ StandardScaler(with_mean=False) を
学習データで fit(s6._one_fold)。分類器は RidgeClassifierCV(alphas = logspace(−3, 3, 10) × n_train)に
sample_weight を渡したものと同じ計算(核の形で、観測と置換をまとめて解く。観測は sklearn と一致を確認)。
重み: 各件の市町村×年の集団(field_year_labeled.csv の全圃場)の中の収量の正規化順位 q = (順位 − 0.5)/n から
  NP_wr   w = |q − 0.5|(主)
  NP_wrs  w = √|q − 0.5|(参考)
fold ごとに学習側の重みを平均1に正規化。テスト側の採点は重みなし。置換は市町村×年の中で (y, w) を一緒に並べ替える
(置換 i の並べ方は段階13 の perm_sets と同じ default_rng([0, i]))。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A039/run_A039.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A039/run_A039.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A039/(試運転は trial/)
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
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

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
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A039')
REF_NP = os.path.join(O39, 'partial_NP.pkl')
CONFIGS = {'NP_wr': ('主', lambda d: d), 'NP_wrs': ('参考', np.sqrt)}
BASE_ALPHAS = np.asarray(s6.BASE_ALPHAS)


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def rank_dist(meta):
    """各件の |q − 0.5|(q = 市町村×年の全圃場の中の収量の正規化順位)。ラベルと矛盾しないことも返す。"""
    lab = pd.read_csv(LABELED, encoding='utf-8-sig', dtype={'muniCd': str})
    lab['muniyear'] = lab.muniCd + '_' + lab.year.astype(str)
    lab['n_grp'] = lab.groupby('muniyear').field_id.transform('size')
    lab['q'] = (lab.groupby('muniyear')['yield'].rank(method='average') - 0.5) / lab.n_grp
    m = meta[['field_id', 'year', 'muniyear', 'y']].merge(lab[['field_id', 'year', 'q', 'n_grp']], on=['field_id', 'year'],
                                                          how='left', validate='one_to_one')
    assert m.q.notna().all()
    consistent = bool(((m.q > 0.5).astype(int) == m.y).all())
    return np.abs(m.q.values - 0.5), m.n_grp.values, consistent


def wridge_batch(Ftr, Fte, Y, W, alphas):
    """sample_weight つきの RidgeClassifierCV(GCV、eigen の gram)を行ごとにまとめて解く。
    Y: (m, n) の {0, 1}、W: (m, n) の正の重み。戻り値: 決定関数 (m, n_te)、選んだ alpha (m,)、あいまいな行 (m,)。"""
    K0 = Ftr @ Ftr.T
    Kt0 = Fte @ Ftr.T
    T = 2.0 * Y - 1.0
    wt = W / W.sum(1, keepdims=True)
    s = np.sqrt(W)
    ybar = (wt * T).sum(1)
    yc = (T - ybar[:, None]) * s
    k0w = wt @ K0                    # (m, n) = K0 w̃(K0 は対称)
    c0 = (k0w * wt).sum(1)
    Kc = K0[None] - k0w[:, :, None] - k0w[:, None, :] + c0[:, None, None]
    Ks = s[:, :, None] * Kc * s[:, None, :] + s[:, :, None] * s[:, None, :]
    ev, Q = np.linalg.eigh(Ks)
    QTy = np.einsum('mij,mi->mj', Q, yc)
    ns = s / np.linalg.norm(s, axis=1, keepdims=True)
    idim = np.abs(np.einsum('mij,mi->mj', Q, ns)).argmax(1)
    Q2 = Q ** 2
    scores, coefs = [], []
    for a in alphas:
        wv = 1.0 / (ev + a)
        wv[np.arange(len(wv)), idim] = 0.0
        c = np.einsum('mij,mj->mi', Q, wv * QTy)
        G = np.einsum('mij,mj->mi', Q2, wv)
        scores.append(-((c / G) ** 2).mean(1))
        coefs.append(c)
    scores = np.stack(scores, 1)     # (m, n_alpha)
    best = scores.argmax(1)          # 同点は先の alpha(sklearn と同じ)
    srt = np.sort(scores, 1)
    unsure = np.abs(srt[:, -1] - srt[:, -2]) <= 1e-9 * np.abs(srt[:, -1])
    c = np.stack(coefs, 1)[np.arange(len(best)), best]          # (m, n)
    ktw = wt @ Kt0.T                 # (m, n_te) = Kt0 w̃
    Ktc = Kt0[None] - ktw[:, :, None] - k0w[:, None, :] + c0[:, None, None]
    dec = np.einsum('mtn,mn->mt', Ktc, s * c) + ybar[:, None]
    return dec, alphas[best], unsure


def sk_fit(Ftr, Fte, y, w, alphas):
    clf = RidgeClassifierCV(alphas=alphas).fit(Ftr, y, sample_weight=w)
    return clf.decision_function(Fte), clf.alpha_


def fold_job(Ftr, Fte, tr, y, dist, PI, n_check):
    """1つの fold。行0 = 観測、行 1.. = 置換。重みは学習側で平均1に正規化。"""
    alphas = BASE_ALPHAS * len(tr)
    Yall = np.vstack([y[tr], y[PI][:, tr]])
    Wall = np.vstack([dist[tr], dist[PI][:, tr]])
    Wall = Wall / Wall.mean(1, keepdims=True)
    parts = [wridge_batch(Ftr, Fte, Yall[i:i + 200], Wall[i:i + 200], alphas) for i in range(0, len(Yall), 200)]
    dec, al, unsure = (np.concatenate([p_[k] for p_ in parts]) for k in range(3))
    max_dev, al_ok = 0.0, True
    for j in range(min(n_check, len(Yall))):
        d_sk, a_sk = sk_fit(Ftr, Fte, Yall[j], Wall[j], alphas)
        max_dev = max(max_dev, float(np.abs(d_sk - dec[j]).max() / (np.abs(d_sk).max() + 1e-12)))
        al_ok &= bool(np.isclose(a_sk, al[j]))
    redo = np.flatnonzero(unsure)
    for j in redo:
        dec[j], al[j] = sk_fit(Ftr, Fte, Yall[j], Wall[j], alphas)
    return dec, al / len(tr), max_dev, al_ok, len(redo)


def auc_or_nan(yt, d):
    return roc_auc_score(yt, d) if len(np.unique(yt)) == 2 else np.nan


def bacc_rows(dec, Y):
    pred = dec > 0
    pos = Y == 1
    with np.errstate(invalid='ignore', divide='ignore'):
        tpr = (pred & pos).sum(1) / pos.sum(1)
        tnr = (~pred & ~pos).sum(1) / (~pos).sum(1)
    return np.nanmean(np.c_[tpr, tnr], axis=1)


def run_config(nm, X, meta, sp, seeds, PI, dist, log, out_dir):
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'seeds': seeds, 'P': len(PI), 'n': len(meta)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, seed_rows = [], []
    for si, seed in enumerate(seeds):
        t0 = time.time()
        feats = s6.fold_features('minirocket', seed, X, sp)
        n_check = 3 if si == 0 else 1
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(Ftr, Fte, tr, y, dist, PI, n_check)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        del feats
        max_dev = max(x[2] for x in res)
        al_ok = all(x[3] for x in res)
        n_redo = sum(x[4] for x in res)
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'{nm} 乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        Yall = np.vstack([y, y[PI]])
        for k, ((r, f, tr, te), (dec, aon, *_)) in enumerate(zip(sp, res)):
            S[si, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = [auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
            Bc[k] = bacc_rows(dec, Yte)
        alpha_max = np.mean([np.isclose(x[1][0], BASE_ALPHAS[-1]) for x in res])
        alpha_max_perm = np.mean([np.isclose(x[1][1:], BASE_ALPHAS[-1]).mean() for x in res]) if P else np.nan
        row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': alpha_max, 'alpha_at_max_perm': alpha_max_perm, 'max_rel_dev_vs_sklearn': max_dev,
               'n_redo_sklearn': n_redo}
        seed_rows.append(row)
        nulls.append(np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)])
        log(f'    {nm} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  alpha 上限 {alpha_max:.2f}'
            f'(置換 {alpha_max_perm:.2f})  sklearn との最大相対差 {max_dev:.1e}・学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    null = np.mean(np.stack(nulls), 0)
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    out = {'S': S, 'seed': seed_rows, 'null': null}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def load_ref(seeds):
    saved = pickle.load(open(REF_NP, 'rb'))
    assert saved['tag']['n'] == 120 and saved['tag']['seeds'][:len(seeds)] == seeds
    out = saved['out']
    return {'S': out['S'][:len(seeds)], 'seed': [r for r in out['seed'] if r['seed'] in seeds]}


def run(log, out_dir, seeds, P, n_boot):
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

    d, n_grp, consistent = rank_dist(meta)
    log(f'  確認0 順位 q > 0.5 と y = 1 が全件で一致: {consistent}。|q − 0.5| の最小 {d.min():.3f}・最大 {d.max():.3f}・'
        f'集団の圃場数 {n_grp.min()}〜{n_grp.max()}')
    if not consistent or d.min() <= 0:
        raise SystemExit('順位とラベルが合わない、または重み0の件がある。止めて報告する')
    pd.DataFrame({'field_id': meta.field_id, 'year': meta.year, 'muniyear': meta.muniyear, 'y': y, 'dist': d,
                  'n_grp': n_grp, 'w_NP_wr': d, 'w_NP_wrs': np.sqrt(d)}).to_csv(
        os.path.join(out_dir, 'weights.csv'), index=False, encoding='utf-8-sig')
    log(f'  重みの平均(多収 / 低収): NP_wr {d[y == 1].mean():.3f} / {d[y == 0].mean():.3f}')

    # 置換の並べ方(段階13 の perm_sets と同じ乱数・同じ並べ替え)
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    Ym = s13.perm_sets('median', meta, P)[0]
    ok_perm = np.array_equal(y[PI], Ym)
    log(f'  確認1 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm

    # 確認2: 重みを1にした経路で段階39 の乱数0 の全体 AUC と一致
    refs = load_ref(seeds)
    feats0 = s6.fold_features('minirocket', 0, X, sp)
    aucs = []
    for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats0):
        dec, _, _ = wridge_batch(Ftr, Fte, y[tr][None].astype(float), np.ones((1, len(tr))), BASE_ALPHAS * len(tr))
        aucs.append(auc_or_nan(y[te], dec[0]))
    chk, sv = np.nanmean(aucs), refs['seed'][0]['all_auc']
    ok = np.isclose(chk, sv, rtol=0, atol=1e-9)
    log(f'  確認2 重み1 の経路の乱数0 の全体 AUC {chk:.6f} が段階39 の保存値 {sv:.6f} と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')
    del feats0

    t0 = time.time()
    res, rows = {}, []
    for nm, (role, fn) in CONFIGS.items():
        log(f'\n[{nm}]({role})')
        res[nm] = run_config(nm, X, meta, sp, seeds, PI, fn(d), log, out_dir)
        per = pd.DataFrame(res[nm]['seed'])
        a = per.all_auc.mean()
        null = res[nm]['null'][:, 1]
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        pb = (int(np.sum(res[nm]['null'][:, 0] >= per.all_bacc.mean())) + 1) / (P + 1)
        lo, hi = wilson(p, P)
        rows.append({'role': role, 'config': nm, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'bacc': per.all_bacc.mean(), 'p_bacc': pb, 'null_mean': np.nanmean(null),
                     'auc_null_q95': np.nanquantile(null, .95), 'p': p, 'mc_se': np.sqrt(p * (1 - p) / P),
                     'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
        log(f'  {nm}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、95%点 {rows[-1]["auc_null_q95"]:.4f}、'
            f'p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
    per = pd.DataFrame(refs['seed'])
    rows.append({'role': '参照(段階39 の保存済み)', 'config': 'NP', 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                 'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                 'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    # 差(市町村単位のクラスターブートストラップ)と地域内 W(記述)
    allres = {**res, 'NP': refs}
    pairs = [('NP_wr', 'NP'), ('NP_wrs', 'NP'), ('NP_wr', 'NP_wrs')]
    dd, boot = s39.diffs(allres, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, N0 = {}, None
    for nm in ['NP_wr', 'NP_wrs', 'NP']:
        C, Nn = s27.pair_sums(allres[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    for a_, b_ in pairs[:2]:
        dW = bootW[a_] - bootW[b_]
        dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': f'{a_} − {b_}',
                                           'point_pooled_pairs': pooledW[a_] - pooledW[b_], 'boot_q025': dW.quantile(.025),
                                           'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(),
                                           'n_boot': n_boot}])], ignore_index=True)
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))

    # 記述: 中央から遠い件・近い件に分けた地域内ペアの AUC(ペアの両方が遠い/近い)
    far = d >= np.median(d)
    for nm in ['NP_wr', 'NP_wrs', 'NP']:
        for lab, msk in (('遠い同士', far), ('近い同士', ~far)):
            sub = msk[:, None] & msk[None, :]
            C, Nn = s27.pair_sums(allres[nm]['S'], meta, sp)
            Csub, Nsub = (C * same * sub).sum(), (Nn * same * sub).sum()
            log(f'    {nm} 地域内・{lab}: AUC {Csub / Nsub:.4f}(ペア延べ {Nsub:.0f})')
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~{b_}': np.nanmean([np.corrcoef(S[a_][si, rr], S[b_][si, rr])[0, 1]
                                      for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_, b_ in (('NP_wr', 'NP'), ('NP_wrs', 'NP'))}
    log('\n[OOF スコアの Pearson 相関(記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    ps = pd.concat([pd.DataFrame(res[nm]['seed']) for nm in CONFIGS] + [per.assign(config='NP')])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC と alpha 上限の割合]\n'
        + ps.pivot_table(index='seed', columns='config', values=['all_auc', 'alpha_at_max']).round(3).to_string())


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
    log(f'A039({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-058')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
