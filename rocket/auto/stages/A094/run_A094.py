"""
A094(AEXP-094): このデータの NP 系列で学ぶ対照学習 TS2Vec の埋め込みで分類(Q-113、計算の前に plan_queue.md に記入)。

  符号化器  リポジトリルートの ts2vec/ts2vec.py の TS2Vec(読むだけ)。設定はすべて既定値
            (output 320、hidden 64、depth 10、lr 0.001、batch 16、n_iters 200)。fold ごとに
            「120件の学習 fold ∪ A055 のプールのうちテスト fold の市町村でない件」で学び直す(ラベルは読まない)。
            尺度は学習データの全値の平均・標準偏差の1組。乱数は各 fold で 0。
            埋め込みは encode(encoding_window='full_series')(320次元)
  分類      学習 fold だけで StandardScaler → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)。
            make_splits(y, muniCd, 5, 20, 0)。観測と置換1000回(市町村×年の中、default_rng([113, i]))を
            A039 の fold_job でまとめて解き sklearn と照合
  差        TS_NP − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ2000回

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A094/run_A094.py --part splits    (分割とプールを保存)
  auto/venv_auto/Scripts/python auto/stages/A094/run_A094.py --part embed  (符号化器を fold ごとに学ぶ。--folds で一部だけ)
  venv_rocket/Scripts/python auto/stages/A094/run_A094.py --part trial     (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A094/run_A094.py --part main      (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A094/(試運転は trial/)、分割・埋め込みは rocket/auto/data/A094/
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
MSTUDY_DIR = os.path.dirname(ROCKET_DIR)
TS2VEC_DIR = os.path.join(MSTUDY_DIR, 'ts2vec')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D55 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A055')
D93 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A093')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A094')
EMB_DIR = os.path.join(NEW_DATA, 'emb')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A094')
NM = 'TS_NP'


def load_meta():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    return meta


# ---------------------------------------------------------------- 分割(venv_rocket)
def part_splits(log):
    sys.path.insert(0, ROCKET_DIR)
    from src.evaluation import make_splits
    meta = load_meta()
    sp = make_splits(meta.y.values, meta.muniCd.values, 5, 20, 0)
    X = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :].astype(float)
    Xp = np.load(os.path.join(D55, 'NP_pool_X.npy'))[:, 0, :].astype(float)
    # プールはラベルの列を読まない
    mp = pd.read_csv(os.path.join(D55, 'pool_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str},
                     usecols=['field_id', 'year', 'muniCd'])
    assert X.shape == (120, 59) and Xp.shape == (len(mp), 59)
    assert not set(zip(mp.field_id, mp.year)) & set(zip(meta.field_id, meta.year))
    mc = meta.muniCd.values
    d = {'X': X, 'Xp': Xp}
    npool = []
    for k, (r, f, tr, te) in enumerate(sp):
        pool_idx = np.flatnonzero(~mp.muniCd.isin(set(mc[te])).values)
        d[f'r{k}'] = np.array([r, f])
        d[f'tr{k}'] = tr
        d[f'te{k}'] = te
        d[f'pool{k}'] = pool_idx
        npool.append(len(pool_idx))
    os.makedirs(NEW_DATA, exist_ok=True)
    np.savez(os.path.join(NEW_DATA, 'splits.npz'), n=len(sp), **d)
    log(f'  分割 {len(sp)} fold、プール {len(mp)} 件、fold ごとに使うプール {min(npool)}〜{max(npool)}(平均 {np.mean(npool):.1f})')


# ---------------------------------------------------------------- 符号化器(venv_auto)
def _embed_one(k, X, Xp, tr, te, pool_idx):
    import random
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, TS2VEC_DIR)
    from ts2vec import TS2Vec
    out_f = os.path.join(EMB_DIR, f'fold{k:03d}.npz')
    if os.path.exists(out_f):
        return k, None
    t0 = time.time()
    U = np.concatenate([X[tr], Xp[pool_idx]])
    mu, sd = U.mean(), U.std()
    z = lambda A: ((A - mu) / sd)[:, :, None].astype(np.float32)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = TS2Vec(input_dims=1, device='cpu')       # 既定値
    losses = []
    model.after_iter_callback = lambda m, l: losses.append(l)
    model.fit(z(U))
    Ztr = model.encode(z(X[tr]), encoding_window='full_series')
    Zte = model.encode(z(X[te]), encoding_window='full_series')
    assert np.isfinite(Ztr).all() and np.isfinite(Zte).all()
    np.savez(out_f, Ztr=Ztr.astype(np.float64), Zte=Zte.astype(np.float64), loss=np.array(losses),
             n_train_enc=len(U), mu=mu, sd=sd, sec=time.time() - t0)
    return k, (len(U), losses[0], np.mean(losses[-10:]), time.time() - t0)


def part_embed(log, folds):
    import torch
    from joblib import Parallel, delayed
    log(f'  torch {torch.__version__}、ts2vec は {TS2VEC_DIR} から import')
    S = np.load(os.path.join(NEW_DATA, 'splits.npz'))
    n = int(S['n'])
    os.makedirs(EMB_DIR, exist_ok=True)
    ks = range(n) if folds is None else range(*folds)
    res = Parallel(n_jobs=16, verbose=0)(delayed(_embed_one)(k, S['X'], S['Xp'], S[f'tr{k}'], S[f'te{k}'], S[f'pool{k}'])
                                         for k in ks)
    for k, info in res:
        if info is None:
            log(f'  fold {k}: 保存済み')
        else:
            log(f'  fold {k}: 符号化器の学習 {info[0]} 件、損失 最初 {info[1]:.3f} → 最後10回の平均 {info[2]:.3f}  [{info[3]:.0f}s]')


# ---------------------------------------------------------------- 評価(venv_rocket)
def _fold(Ztr, Zte, tr, y, ones, PI, n_check, a39):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ztr)
    return a39.fold_job(sc.transform(Ztr), sc.transform(Zte), tr, y, ones, PI, n_check)


def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
    s6.N_JOBS = s13.N_JOBS

    meta = load_meta()
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    S = np.load(os.path.join(NEW_DATA, 'splits.npz'))
    assert int(S['n']) == len(sp)
    assert all(np.array_equal(S[f'tr{k}'], tr) and np.array_equal(S[f'te{k}'], te) for k, (r, f, tr, te) in enumerate(sp))
    assert np.array_equal(S['X'], np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :])
    log('  確認 保存した分割・入力が venv_rocket の make_splits・段階39 の NP と一致')
    E = [np.load(os.path.join(EMB_DIR, f'fold{k:03d}.npz')) for k in range(len(sp))]
    assert all(e['Ztr'].shape[0] == len(tr) and e['Zte'].shape[0] == len(te) for e, (r, f, tr, te) in zip(E, sp))
    l0 = np.array([e['loss'][0] for e in E])
    l1 = np.array([e['loss'][-10:].mean() for e in E])
    ne = np.array([int(e['n_train_enc']) for e in E])
    log(f'  符号化器: 学習件数 {ne.min()}〜{ne.max()}、損失 最初 {np.median(l0):.3f} → 最後10回 {np.median(l1):.3f}(中央値)、'
        f'1 fold {np.median([float(e["sec"]) for e in E]):.0f} 秒(中央値)、埋め込み {E[0]["Ztr"].shape[1]} 次元')

    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([113, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    part = os.path.join(out_dir, f'partial_{NM}.pkl')
    tag = {'P': P, 'n': len(meta)}
    if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
        out = pickle.load(open(part, 'rb'))['out']
        log(f'  {NM}: 途中結果を読み込んだ')
    else:
        ones = np.ones(len(y))
        t0 = time.time()
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(_fold)(e['Ztr'], e['Zte'], tr, y, ones, PI, 3, a39)
                                          for e, (r, f, tr, te) in zip(E, sp))
        max_dev = max(x[2] for x in res)
        al_ok = all(x[3] for x in res)
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'{NM}: sklearn と一致しない({max_dev:.2e}, {al_ok})。止めて報告する')
        Sc = np.full((1, s6.N_REPEATS, len(y)), np.nan)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        Yall = np.vstack([y, y[PI]])
        for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
            Sc[0, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
            Bc[k] = a39.bacc_rows(dec, Yte)
        row = {'config': NM, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res]),
               'alpha_at_min': np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[0]) for x in res]),
               'alpha_at_max_perm': np.mean([np.isclose(x[1][1:], a39.BASE_ALPHAS[-1]).mean() for x in res]),
               'max_rel_dev_vs_sklearn': max_dev, 'fold_auc_sd': np.nanstd(A[:, 0])}
        log(f'  {NM}: 全体 AUC {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}・下限 '
            f'{row["alpha_at_min"]:.2f}(置換の上限 {row["alpha_at_max_perm"]:.2f})  sklearn との最大相対差 {max_dev:.1e}  '
            f'[{time.time() - t0:.0f}s]')
        out = {'S': Sc, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}
        pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {NM: {'S': np.repeat(out['S'], nref, axis=0), 'seed': out['seed']}, 'NP': ref}
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm, v in [(NM, out), ('NP', ref)]:
        a = np.mean([x['all_auc'] for x in v['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in v['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in v['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm == NM:
            null = out['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), out['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd, boot = s39.diffs(res_b, [(NM, 'NP')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({NM: out['S'].mean(axis=(0, 1)), 'NP': ref['S'].mean(axis=(0, 1))})
    f93 = os.path.join(D93, 'scores_MT_NP.npy')
    if os.path.exists(f93):
        Sm['MT_NP'] = np.load(f93).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='splits', choices=['splits', 'embed', 'trial', 'main'])
    ap.add_argument('--folds', type=int, nargs=2, default=None)
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    suffix = args.part if args.folds is None else f'{args.part}_{args.folds[0]}_{args.folds[1]}'
    logf = open(os.path.join(out_dir, f'run_log_{suffix}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A094({suffix})  設定は plan_queue.md の Q-113')
    if args.part == 'splits':
        part_splits(log)
    elif args.part == 'embed':
        part_embed(log, args.folds)
    elif args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
