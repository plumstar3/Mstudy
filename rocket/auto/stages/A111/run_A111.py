"""
A111(AEXP-111): A110 の TDA_NP を新しい分割で確かめ直す(Q-132、計算の前に plan_queue.md に記入)。

  分割      make_splits(y, muniCd, 5, 20, 20)(乱数 20〜39、A100・A109 と同じ)
  TDA_NP    A110 と同じ(run_A110.py の関数をそのまま使う)。置換1000回、市町村×年の中、default_rng([132, i])
  NP        A100 で同じ分割 20〜39 で計算し直した NP(カーネルの乱数 0〜9)の保存値を読む
  差        TDA_NP − NP(同じ分割、ペア合算)を市町村単位のクラスターブートストラップ2000回
  確認      (a) 120件・多収61 (b) 分割 0〜19 で計算し直した TDA_NP が A110 の保存値と ±0.001 (c) A100 の NP の tag と AUC

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A111/run_A111.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A111/run_A111.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A111/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A110'))
import run_A039 as a39  # noqa: E402
import run_A110 as a110  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A111')
SPLIT_SEED0 = 20
A110_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A110', 'summary.csv')
A100_NP = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A100', 'partial_NP_sp20.pkl')
A100_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A100', 'summary.csv')


def run_tda(F, sp, Yall, out_dir, name, P):
    from joblib import Parallel, delayed
    part = os.path.join(out_dir, f'partial_{name}.pkl')
    tag = {'P': P, 'n': 120, 'feats': a110.FEAT_NAMES, 'name': name}
    if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
        return pickle.load(open(part, 'rb'))['res'], 0.0
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(a110.fold_job)(F, tr, te, Yall) for r, f, tr, te in sp)
    pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))
    return res, time.time() - t0


def collect(sp, res, Yall, P):
    S = np.full((1, s6.N_REPEATS, 120), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for j, ((r, f, tr, te), dec) in enumerate(zip(sp, res)):
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
        Bc[j] = a39.bacc_rows(dec, Yte)
    return S, A, Bc


def evaluate(log, out_dir, P, n_boot):
    meta = pd.read_csv(os.path.join(a110.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    log('  確認 (a) 件数 120・多収 61: True')
    y = meta.y.values.astype(int)
    X = np.load(os.path.join(a110.D39, 'NP_X.npy')).astype(np.float64)
    X = X.reshape(X.shape[0], -1)
    if X.shape != (120, 59) or not np.all(np.isfinite(X)):
        raise SystemExit(f'NP の形・値が想定と違う: {X.shape}。止めて報告する')
    F = a110.tda_features(X, log, 'TDA_NP')
    F110 = pd.read_csv(os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A110', 'features_TDA_NP.csv'), encoding='utf-8-sig')
    log(f'  確認 特徴量が A110 の保存値と一致(最大の差 {np.max(np.abs(F110[a110.FEAT_NAMES].values - F)):.2e})')

    # 確認 (b): 分割 0〜19 で A110 の TDA_NP を再現(置換なし)
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    res0, t = run_tda(F, sp0, y[None, :], out_dir, 'TDA_NP_sp0', 0)
    _, A0, _ = collect(sp0, res0, y[None, :], 0)
    a0 = np.nanmean(A0[:, 0])
    ref = float(pd.read_csv(A110_SUM, encoding='utf-8-sig').set_index('config').loc['TDA_NP', 'auc'])
    log(f'  確認 (b) 分割 0〜19 の TDA_NP: {a0:.4f}(A110 の保存値 {ref:.4f}、差 {a0 - ref:+.5f})')
    if abs(a0 - ref) > 1e-3:
        raise SystemExit('A110 の TDA_NP を再現できない。止めて記録する')

    # 確認 (c): A100 の NP(分割 20〜39)
    saved = pickle.load(open(A100_NP, 'rb'))
    ok_tag = saved['tag'] == {'seeds': list(range(10)), 'P': 0, 'n': 120}
    rn = saved['out']
    a_np = np.mean([x['all_auc'] for x in rn['seed']])
    ref_np = float(pd.read_csv(A100_SUM, encoding='utf-8-sig').set_index('config').loc['NP', 'auc'])
    log(f'  確認 (c) A100 の NP: tag {ok_tag}、AUC {a_np:.4f}(A100 の summary {ref_np:.4f})')
    if not ok_tag or abs(a_np - ref_np) > 1e-9:
        raise SystemExit('A100 の NP の保存値が合わない。止めて記録する')

    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'主 120件(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    n_same = sum(np.array_equal(np.sort(a[3]), np.sort(b[3])) for a, b in zip(sp, sp0))
    log(f'  確認 分割 0〜19 と同じテスト fold の数(同じ番号どうし): {n_same} / {len(sp)}')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([132, i])) for i in range(P)]).reshape(P, 120)
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]

    res, t = run_tda(F, sp, Yall, out_dir, 'TDA_NP_sp20', P)
    log(f'\n[TDA_NP](主、分割 20〜39)計算 {t:.0f} 秒(並列 {s13.N_JOBS}、0 は途中結果の読み込み)')
    S, A, Bc = collect(sp, res, Yall, P)
    auc = np.nanmean(A[:, 0])
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]
    p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    log(f'  全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
    log(f'  帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
    np.save(os.path.join(out_dir, 'scores_TDA_NP_sp20.npy'), S)
    np.save(os.path.join(out_dir, 'null_TDA_NP_sp20.npy'), null)

    nref = rn['S'].shape[0]
    res_b = {'TDA_NP': {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]}, 'NP': rn}
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in ['TDA_NP', 'NP']:
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'split_seed0': SPLIT_SEED0,
             'auc': auc if nm == 'TDA_NP' else a_np,
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm == 'TDA_NP':
            r.update({'bacc': np.nanmean(Bc[:, 0]), 'n_perm': P, 'null_mean': np.nanmean(null[:, 1]),
                      'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                      'p_lt_005': p < 0.05})
        else:
            r.update({'bacc': np.mean([x['all_bacc'] for x in rn['seed']])})
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    dd, _ = s39.diffs(res_b, [('TDA_NP', 'NP')], meta, sp, n_boot, '主 120件(分割 20〜39)')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))

    Sm = pd.DataFrame({'TDA_NP_sp20': S.mean(axis=(0, 1)), 'NP_sp20': rn['S'].mean(axis=(0, 1)),
                       'TDA_NP_sp0': np.load(os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A110', 'scores_TDA_NP.npy')).mean(axis=(0, 1)),
                       'NP_sp0': a39.load_ref(list(range(10)))['S'].mean(axis=(0, 1))})
    pth = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A109', 'scores_MIL_GB_sp20.npy')
    if os.path.exists(pth):
        Sm['MIL_GB_sp20'] = np.load(pth).mean(axis=(0, 1))
    cr = Sm.corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + cr.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A111({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-132')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
