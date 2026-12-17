"""
A092(AEXP-092): 主ラベルに使っていない105件を学習にだけ加えた NP(Q-114、計算の前に plan_queue.md に記入)。

  NP_aug (主)120件の make_splits(y, muniCd, 5, 20, 0) の各 fold で、学習 = 120件の学習側 ∪ 105件のうちテスト fold の
         市町村に含まれない件。テスト = 120件のテスト側。MiniRocket(乱数0〜9)→ StandardScaler(with_mean=False)
         → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)。観測と置換は A039 の fold_job でまとめて解き sklearn と照合
         置換 i: 225件の市町村×年の中で default_rng([114, i]) により並べ替え(120件・105件の層は重ならない)、1000回
  NP_ext (拡張の評価、記述、置換なし)225件を make_splits(y225, muniCd225, 5, 20, 0)、同じモデル
差 NP_aug − NP(段階39 の保存スコア)は市町村単位のクラスターブートストラップ2000回(段階39 の diffs)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A092/run_A092.py --part prep    (入力の確認と結合)
  venv_rocket/Scripts/python auto/stages/A092/run_A092.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A092/run_A092.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A092/(試運転は trial/)、入力は rocket/auto/data/A092/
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
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D47 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage47')
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A092')
HOLD_LABEL = 'label_muniyear_median_min2'


def load_meta120():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    return meta


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の確認と結合 ====')
    meta = load_meta120()
    X120 = np.load(os.path.join(D39, 'NP_X.npy'))
    X43 = np.load(os.path.join(D43, 'X_NP.npy'))
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same_order = np.array_equal(m43.field_id.values, meta.field_id.values) and np.array_equal(m43.year.values, meta.year.values)
    same_x = np.array_equal(X120[:, 0, :], X43)
    log(f'  確認 段階39 と段階43 の件の順が一致 {same_order}、NP の値が完全一致 {same_x}、形 {X120.shape}')
    assert same_order and same_x
    hm = pd.read_csv(os.path.join(D47, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    Xh = np.load(os.path.join(D47, 'X_NP_holdout.npy'))
    assert len(hm) == 105 and Xh.shape == (105, 59) and np.isfinite(Xh).all()
    lab = pd.read_csv(LABELED, encoding='utf-8-sig', dtype={'muniCd': str})
    hm = hm.merge(lab[['field_id', 'year', HOLD_LABEL, 'label_muniyear_median']], on=['field_id', 'year'],
                  how='left', validate='one_to_one')
    assert hm[HOLD_LABEL].isin([0, 1]).all() and hm.label_muniyear_median.isna().all()
    in120 = set(zip(meta.field_id, meta.year))
    assert not any((a, b) in in120 for a, b in zip(hm.field_id, hm.year))
    assert not (set(hm.muniyear) & set(meta.muniyear))
    hm['y'] = hm[HOLD_LABEL].astype(int)
    st = hm.groupby('muniyear').y.agg(['size', 'sum'])
    log(f'  105件: 多収 {int(hm.y.sum())} / 低収 {int((1 - hm.y).sum())}、層 {len(st)}(2件の層 {int((st["size"] == 2).sum())}、'
        f'そのうち多収1・低収1 {int(((st["size"] == 2) & (st["sum"] == 1)).sum())}、1件の層 {int((st["size"] == 1).sum())})、'
        f'市町村 {hm.muniCd.nunique()}(120件と重なる {len(set(hm.muniCd) & set(meta.muniCd))})、年 {hm.year.value_counts().sort_index().to_dict()}')
    m = pd.concat([meta[['field_id', 'year', 'muniCd', 'muniyear', 'y']].assign(src='main120'),
                   hm[['field_id', 'year', 'muniCd', 'muniyear', 'y']].assign(src='hold105')], ignore_index=True)
    X = np.concatenate([X120, Xh[:, None, :]], axis=0)
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'NP_X225.npy'), X)
    m.to_csv(os.path.join(NEW_DATA, 'meta225.csv'), index=False, encoding='utf-8-sig')
    log(f'  書き出し: NP_X225.npy {X.shape}、meta225.csv({len(m)} 件、多収 {int(m.y.sum())})')


# ---------------------------------------------------------------- 評価
def aug_splits(m, sp):
    """120件の分割に、テスト fold の市町村に含まれない105件を学習側として足す。"""
    hold = np.flatnonzero(m.src.values == 'hold105')
    mu = m.muniCd.values
    out = []
    for r, f, tr, te in sp:
        test_mu = set(mu[te])
        add = hold[~np.isin(mu[hold], list(test_mu))]
        out.append((r, f, np.concatenate([tr, add]), te))
    return out


def run_aug(X, m, sp_aug, seeds, PI, log, out_dir):
    part = os.path.join(out_dir, 'partial_NP_aug.pkl')
    tag = {'seeds': seeds, 'P': len(PI)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log('  NP_aug: 途中結果を読み込んだ')
            return saved['out']
    y = m.y.values
    P = len(PI)
    ones = np.ones(len(y))
    S = np.full((len(seeds), s6.N_REPEATS, 120), np.nan)
    nulls, rows = [], []
    Yall = np.vstack([y, y[PI]])
    for si, seed in enumerate(seeds):
        t0 = time.time()
        feats = Parallel(n_jobs=s6.N_JOBS)(delayed(s6._one_fold)('minirocket', seed, X, tr, te) for r, f, tr, te in sp_aug)
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, ones, PI, 3 if si == 0 else 1)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp_aug, feats))
        del feats
        max_dev = max(x[2] for x in res)
        al_ok = all(x[3] for x in res)
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'NP_aug 乱数{seed}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
        A = np.full((len(sp_aug), P + 1), np.nan)
        Bc = np.full((len(sp_aug), P + 1), np.nan)
        for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp_aug, res)):
            S[si, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
            Bc[k] = a39.bacc_rows(dec, Yte)
        row = {'config': 'NP_aug', 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res]),
               'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res]) if P else np.nan,
               'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in res)}
        rows.append(row)
        nulls.append(np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)])
        log(f'  乱数{seed}: NP_aug {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}'
            f'(置換 {row["alpha_at_max_perm"]:.2f})  学習し直し {row["n_redo_sklearn"]}  [{time.time() - t0:.0f}s]')
    out = {'S': S, 'seed': rows, 'null': np.mean(np.stack(nulls), 0)}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def _ext_fold(seed, X, y, tr, te):
    Ftr, Fte = s6._one_fold('minirocket', seed, X, tr, te)
    clf = s6.RidgeNTrain().fit(Ftr, y[tr])
    return clf.decision_function(Fte), clf.alpha_ / len(tr)


def run_ext(X, m, seeds, log, out_dir):
    part = os.path.join(out_dir, 'partial_NP_ext.pkl')
    tag = {'seeds': seeds}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log('  NP_ext: 途中結果を読み込んだ')
            return saved['out']
    y = m.y.values
    src = m.src.values
    sp = make_splits(y, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    rows = []
    for seed in seeds:
        t0 = time.time()
        res = Parallel(n_jobs=s6.N_JOBS)(delayed(_ext_fold)(seed, X, y, tr, te) for r, f, tr, te in sp)
        a_all, a_m, a_h, amax = [], [], [], []
        for (r, f, tr, te), (dec, al) in zip(sp, res):
            a_all.append(a39.auc_or_nan(y[te], dec))
            for sub, lst in [('main120', a_m), ('hold105', a_h)]:
                k = src[te] == sub
                lst.append(a39.auc_or_nan(y[te][k], dec[k]) if k.sum() > 1 else np.nan)
            amax.append(np.isclose(al, a39.BASE_ALPHAS[-1]))
        row = {'config': 'NP_ext', 'seed': seed, 'auc_ext_all': np.nanmean(a_all), 'auc_ext_main120': np.nanmean(a_m),
               'auc_ext_hold105': np.nanmean(a_h), 'alpha_at_max': np.mean(amax)}
        rows.append(row)
        log(f'  乱数{seed}: NP_ext 225件 {row["auc_ext_all"]:.4f}(テストの120件側 {row["auc_ext_main120"]:.4f}・105件側 '
            f'{row["auc_ext_hold105"]:.4f})  alpha 上限 {row["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    out = pd.DataFrame(rows)
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def evaluate(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = load_meta120()
    m = pd.read_csv(os.path.join(NEW_DATA, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = np.load(os.path.join(NEW_DATA, 'NP_X225.npy'))
    assert len(m) == 225 and X.shape == (225, 1, 59)
    assert np.array_equal(m.field_id.values[:120], meta.field_id.values) and np.array_equal(m.y.values[:120], meta.y.values)
    y120 = meta.y.values
    sp = make_splits(y120, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    sp_aug = aug_splits(m, sp)
    n_add = np.array([len(tr) - len(t0) for (r, f, tr, te), (_, _, t0, _) in zip(sp_aug, sp)])
    n_tr = np.array([len(tr) for r, f, tr, te in sp_aug])
    mu = m.muniCd.values
    leak = sum(len(set(mu[tr]) & set(mu[te])) for r, f, tr, te in sp_aug)
    log(f'  学習に加えた105件側の件数: fold の平均 {n_add.mean():.1f}(範囲 {n_add.min()}〜{n_add.max()})、学習の件数 平均 {n_tr.mean():.1f}'
        f'、学習とテストで重なる市町村 {leak}')
    assert leak == 0
    g = m.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(m)), g, np.random.default_rng([114, i])) for i in range(P)]).reshape(P, len(m))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は225件の市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    log('\n[NP_aug(主)]')
    aug = run_aug(X, m, sp_aug, seeds, PI, log, out_dir)
    log('\n[NP_ext(拡張の評価、記述)]')
    ext = run_ext(X, m, seeds, log, out_dir)
    ext.to_csv(os.path.join(out_dir, 'ext_per_seed.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(aug['seed']).to_csv(os.path.join(out_dir, 'aug_per_seed.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(out_dir, 'null_NP_aug.npy'), aug['null'])
    np.save(os.path.join(out_dir, 'scores_NP_aug.npy'), aug['S'])

    ref = a39.load_ref(seeds)
    res_all = {'NP_aug': aug, 'NP': ref}
    yr = meta.year.to_numpy()
    g1 = meta.muniyear.to_numpy(dtype=str)
    same = g1[:, None] == g1[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in ['NP_aug', 'NP']:
        a = np.mean([x['all_auc'] for x in res_all[nm]['seed']])
        C, Nn = s27.pair_sums(res_all[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'seed_min': min(x['all_auc'] for x in res_all[nm]['seed']),
             'seed_max': max(x['all_auc'] for x in res_all[nm]['seed']),
             'bacc': np.mean([x['all_bacc'] for x in res_all[nm]['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in res_all[nm]['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm == 'NP_aug':
            null = aug['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                      'ext_auc_225': ext.auc_ext_all.mean(), 'ext_auc_main120_side': ext.auc_ext_main120.mean(),
                      'ext_auc_hold105_side': ext.auc_ext_hold105.mean()})
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd, boot = s39.diffs(res_all, [('NP_aug', 'NP')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    Sm = pd.DataFrame({k: res_all[k]['S'].mean(axis=(0, 1)) for k in ['NP_aug', 'NP']})
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log(f'\n[拡張の評価 NP_ext(乱数の平均)] 225件 {ext.auc_ext_all.mean():.4f}(乱数 {ext.auc_ext_all.min():.4f}〜'
        f'{ext.auc_ext_all.max():.4f})、テストの120件側 {ext.auc_ext_main120.mean():.4f}、105件側 {ext.auc_ext_hold105.mean():.4f}、'
        f'alpha 上限 {ext.alpha_at_max.mean():.2f}')
    log(f'\n[OOF スコアの相関(記述)] Pearson {Sm.corr().iloc[0, 1]:.3f}、Spearman {Sm.corr(method="spearman").iloc[0, 1]:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A092({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-114')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        evaluate(log, out_dir, [0], 20, 100)
    else:
        evaluate(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
