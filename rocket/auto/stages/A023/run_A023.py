"""
A023(AEXP-023): NP の OOF スコアはクラスの中でも相対収量と順位がそろうか(Q-037)。

段階39 と同じ評価(120件、make_splits(y, muniCd, 5, 20, 0)、MiniRocket 乱数0〜9 → RidgeNTrain)で NP の
テスト側の decision を計算し直し、テスト fold の中の順位 (rank − 0.5)/n_te にして圃場ごとに平均した OOF スコア s を作る。
主の統計量 T = 層(市町村×年 × クラス)の中の正規化順位(層の平均を引く)どうしの s と y_rel の Pearson 相関。
y_rel を層の中で10,000回並べ替えた帰無と比べる(スコアは二値ラベルだけで学習しているので、層の中の並べ替えでは変わらない)。
設定と読み方は plan_queue.md の Q-037 のメモ(計算の前に記入)。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A023\\run_A023.py --part trial   (乱数0だけ・置換200回、確認)
  venv_rocket\\Scripts\\python auto\\stages\\A023\\run_A023.py --part main    (本番)
出力: rocket/auto/outputs/A023/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39 = a8.D39
O39 = a8.O39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A023')


def oof_scores(X, meta, sp, seeds):
    """乱数ごとに、テスト fold の中の順位 (rank − 0.5)/n_te を圃場ごとに平均したスコアと、fold の AUC。"""
    y = meta.y.values
    n = len(meta)
    per_seed, f_aucs = [], []
    for seed in seeds:
        feats = s6.fold_features('minirocket', seed, X, sp)
        acc, cnt, fa = np.zeros(n), np.zeros(n), []
        for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats):
            clf = s6.RidgeNTrain().fit(Ftr, y[tr])
            dec = clf.decision_function(Fte)
            fa.append(roc_auc_score(y[te], dec) if len(np.unique(y[te])) == 2 else np.nan)
            acc[te] += (stats.rankdata(dec) - 0.5) / len(te)
            cnt[te] += 1
        assert (cnt == s6.N_REPEATS).all()
        per_seed.append(acc / cnt)
        f_aucs.append(np.array(fa))
    return np.array(per_seed), f_aucs


def norm_rank(v, strata):
    """層ごとの正規化した順位 (rank − 0.5)/n から層の平均(= 0.5)を引いたもの。"""
    out = np.empty(len(v))
    for g in np.unique(strata):
        m = strata == g
        out[m] = (stats.rankdata(v[m]) - 0.5) / m.sum() - 0.5
    return out


def stat_T(us, uy):
    return float(np.corrcoef(us, uy)[0, 1])


def perm_null(s, yrel, strata, P):
    us = norm_rank(s, strata)
    idx = {g: np.flatnonzero(strata == g) for g in np.unique(strata)}
    null = np.empty(P)
    for i in range(P):
        rng = np.random.default_rng([23, i])
        yp = yrel.copy()
        for g, ii in idx.items():
            yp[ii] = yrel[rng.permutation(ii)]
        null[i] = stat_T(us, norm_rank(yp, strata))
    return null


def near_far_auc(s, meta):
    """集団の中で y_rel の順位が中央値に近い半分と遠い半分。同じ集団の多収 × 低収のペアの AUC(記述)。"""
    g = meta.muniyear.values
    ug = norm_rank(meta.y_rel.values, g)  # 集団の中の順位 − 0.5
    st = meta.stratum.values
    far = np.zeros(len(meta), bool)
    for k in np.unique(st):
        ii = np.flatnonzero(st == k)
        o = ii[np.argsort(-np.abs(ug[ii]), kind='stable')]
        far[o[:len(ii) // 2]] = True
    rows = []
    for name, mask in [('far', far), ('near', ~far), ('all', np.ones(len(meta), bool))]:
        c = npair = 0.0
        for gg in np.unique(g):
            hi = np.flatnonzero((g == gg) & mask & (meta.y.values == 1))
            lo = np.flatnonzero((g == gg) & mask & (meta.y.values == 0))
            for a in hi:
                c += (s[a] > s[lo]).sum() + 0.5 * (s[a] == s[lo]).sum()
                npair += len(lo)
        rows.append({'subset': name, 'n_fields': int(mask.sum()), 'n_pairs': int(npair),
                     'auc_within_group': c / npair if npair else np.nan})
    return pd.DataFrame(rows), far


def part_run(log, out_dir, seeds, P, seeds_alt):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    assert np.isfinite(meta.y_rel.values).all()
    # y_rel とラベルの整合: 集団の中で多収の y_rel は低収の y_rel より大きい
    for gg, d in meta.groupby('muniyear'):
        if d.y.nunique() == 2:
            assert d[d.y == 1].y_rel.min() > d[d.y == 0].y_rel.max(), gg
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')

    t0 = time.time()
    S, f_aucs = oof_scores(X, meta, sp, seeds)
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)['out']
    ok = np.allclose(f_aucs[0], saved['folds'][0].auc.values, equal_nan=True, rtol=0, atol=1e-12)
    log(f'  OOF スコア(乱数 {seeds[0]}〜{seeds[-1]})を作成 {time.time() - t0:.0f} 秒。乱数0の fold の AUC が段階39 の保存値と一致 {ok}')
    if not ok:
        raise SystemExit('保存済みの値と合わない。止めて報告する')
    log(f'  fold の AUC の平均(乱数の平均) {np.mean([np.nanmean(a) for a in f_aucs]):.4f}')
    s = S.mean(axis=0)
    meta['s'] = s
    meta['stratum'] = meta.muniyear + '_' + meta.y.astype(int).astype(str)
    sizes = meta.stratum.value_counts()
    keep = meta.stratum.map(sizes).values >= 2
    log(f'  層(市町村×年 × クラス): {len(sizes)} 層、2件以上 {int((sizes >= 2).sum())} 層・{int(keep.sum())} 件'
        f'(1件の層 {int((sizes == 1).sum())} 個を除く)')
    m = meta[keep].reset_index(drop=True)
    st = m.stratum.values
    us, uy = norm_rank(m.s.values, st), norm_rank(m.y_rel.values, st)
    T = stat_T(us, uy)
    t1 = time.time()
    null = perm_null(m.s.values, m.y_rel.values, st, P)
    p1 = (1 + (null >= T).sum()) / (1 + P)
    p2 = (1 + (np.abs(null) >= abs(T)).sum()) / (1 + P)
    q95 = float(np.quantile(null, 0.95))
    log(f'\n[主] T = {T:+.4f}、帰無の平均 {null.mean():+.4f}・SD {null.std(ddof=1):.4f}・95%点 {q95:+.4f}、'
        f'片側 p {p1:.4f}、両側 p {p2:.4f}(置換 {P} 回、{time.time() - t1:.0f} 秒)')
    np.save(os.path.join(out_dir, 'null_T.npy'), null)

    # ---- 記述
    rows = []
    for k, d in m.groupby('stratum'):
        rho = stats.spearmanr(d.s, d.y_rel)[0] if len(d) >= 3 else np.sign(
            (d.s.values[1] - d.s.values[0]) * (d.y_rel.values[1] - d.y_rel.values[0]))
        rows.append({'stratum': k, 'y': int(d.y.iloc[0]), 'n': len(d), 'spearman': rho})
    rs = pd.DataFrame(rows)
    rs.to_csv(os.path.join(out_dir, 'stratum_spearman.csv'), index=False, encoding='utf-8-sig')
    ok_rs = rs.dropna()
    wmean = float(np.average(ok_rs.spearman, weights=ok_rs.n))
    log(f'  記述: 層ごとの Spearman の件数重み平均 {wmean:+.4f}(n = 2 の層は ±1、同点の層 {int(rs.spearman.isna().sum())} 個を除く)、'
        f'正の層 {int((ok_rs.spearman > 0).sum())} / {len(ok_rs)}')
    cls = []
    for c in (1, 0):
        mk = m.y.values == c
        cls.append({'class': c, 'n': int(mk.sum()), 'T': stat_T(us[mk], uy[mk])})
    cls = pd.DataFrame(cls)
    log('  記述: クラス別の T  ' + '、'.join(f'{"多収" if r.cls == 1 else "低収"}の中 {r.T:+.4f}(n {r.n})'
                                          for r in cls.rename(columns={'class': 'cls'}).itertuples()))
    alt = None
    if seeds_alt:
        t2 = time.time()
        Sa, _ = oof_scores(X, meta, sp, seeds_alt)
        sa = Sa.mean(axis=0)[keep]
        alt = stat_T(norm_rank(sa, st), uy)
        log(f'  記述: カーネルの乱数 {seeds_alt[0]}〜{seeds_alt[-1]} のスコアでの T {alt:+.4f}(置換なし、{time.time() - t2:.0f} 秒)。'
            f'2つのスコアの Spearman {stats.spearmanr(s[keep], sa)[0]:.3f}')
    per_seed_T = [stat_T(norm_rank(S[k][keep], st), uy) for k in range(len(seeds))]
    log(f'  記述: 乱数ごとのスコアでの T  最小 {min(per_seed_T):+.4f}・最大 {max(per_seed_T):+.4f}')
    nf, far = near_far_auc(meta.s.values, meta)
    nf.to_csv(os.path.join(out_dir, 'near_far_auc.csv'), index=False, encoding='utf-8-sig')
    log('  記述: 集団の中で中央値から遠い半分・近い半分のペアの AUC(同じ集団の多収 × 低収)')
    log(nf.round(4).to_string(index=False))
    meta.assign(far=far, kept=keep).to_csv(os.path.join(out_dir, 'oof_scores.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'n_used': int(keep.sum()), 'n_strata': int((sizes >= 2).sum()), 'T': T, 'null_mean': null.mean(),
                   'null_sd': null.std(ddof=1), 'null_q95': q95, 'p_one_sided': p1, 'p_two_sided': p2, 'n_perm': P,
                   'wmean_spearman': wmean, 'T_high': cls.T.iloc[0], 'T_low': cls.T.iloc[1], 'T_alt_seeds': alt,
                   'T_seed_min': min(per_seed_T), 'T_seed_max': max(per_seed_T)}]).to_csv(
        os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial' if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A023({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        part_run(log, out_dir, [0], 200, [])
    else:
        part_run(log, out_dir, list(range(10)), 10000, list(range(10, 20)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
