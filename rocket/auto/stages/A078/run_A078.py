"""
A078(AEXP-078): NP の全体 AUC の市町村ごとの影響(Q-098、計算の前に plan_queue.md に記入)。記述のみ・置換なし。

LOMO-R(主): 21市町村を1つずつ除いた件で、段階39 と同じ経路(MiniRocket 9,996 → StandardScaler(with_mean=False) → RidgeNTrain)で
            make_splits(y, muniCd, 5, 20, 0) を作り直して学習・評価し、全体 AUC(fold の AUC の平均の乱数平均)を出す。
LOMO-E(参考): 段階39 の保存 OOF スコアから、市町村 m のテスト件だけを除いて fold の AUC を出し直す(学習には m が入ったまま)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A078/run_A078.py --part trial   (確認 + 1市町村 × 乱数0 の時間)
  venv_rocket/Scripts/python auto/stages/A078/run_A078.py --part main --seeds 10
出力: rocket/auto/outputs/A078/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A078')
Q95 = None  # 段階39 の帰無の95%点(読み込んで入れる)


def auc_retrain(X, y, muni, seeds):
    sp = make_splits(y, muni, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    out = []
    for sd in seeds:
        f = s6.eval_cached(s27.fold_features('NP', sd, X, sp), y, sp)
        out.append({'seed': sd, 'auc': f.auc.mean(), 'alpha_at_max': float(np.mean(np.isclose(f.alpha_over_n, 1000)))})
    return pd.DataFrame(out)


def auc_eval_only(S, y, sp, keep):
    """保存 OOF スコア S(乱数, 繰り返し, 件)から、keep の件だけで fold の AUC を出し直した全体 AUC(乱数ごと)。"""
    res = []
    for si in range(S.shape[0]):
        a = []
        for r, f, tr, te in sp:
            t = te[keep[te]]
            a.append(roc_auc_score(y[t], S[si, r, t]) if len(t) and len(np.unique(y[t])) == 2 else np.nan)
        res.append(np.nanmean(a))
    return np.array(res)


def run(log, out_dir, part, n_seeds):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y, muni = meta.y.values, meta.muniCd.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    saved = pickle.load(open(os.path.join(O39, 'partial_NP.pkl'), 'rb'))
    per = pd.DataFrame(saved['out']['seed'])
    S = np.asarray(saved['out']['S'])
    q95 = float(np.quantile(np.load(os.path.join(O39, 'null_NP.npy'))[:, 1], .95))
    log(f'  件数 {len(meta)}・{meta.muniyear.nunique()} 集団・{meta.muniCd.nunique()} 市町村。段階39 の帰無の95%点 {q95:.4f}')
    sp = make_splits(y, muni, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)

    # ---- 確認1: 同じ経路で120件・乱数0 の全体 AUC が段階39 と一致
    t0 = time.time()
    full0 = auc_retrain(X, y, muni, [0]).auc.iloc[0]
    sv = per.query('seed == 0').all_auc.iloc[0]
    ok1 = np.isclose(full0, sv, rtol=0, atol=1e-12)
    log(f'  確認1 120件・乱数0 の全体 AUC {full0:.6f} が段階39 の保存値 {sv:.6f} と一致: {ok1}  [{time.time() - t0:.1f}s]')
    # ---- 確認2: LOMO-E で何も除かないと段階39 の all_auc と一致
    e_all = auc_eval_only(S, y, sp, np.ones(120, bool))
    ok2 = np.allclose(e_all, per.sort_values('seed').all_auc.values, rtol=0, atol=1e-9)
    log(f'  確認2 保存 OOF から出し直した全体 AUC(乱数0〜9)が保存値と一致: {ok2}(平均 {e_all.mean():.4f})')
    if not (ok1 and ok2):
        raise SystemExit('保存値と一致しない。止めて報告する')
    auc_full = per.all_auc.mean()

    munis = sorted(meta.muniCd.unique(), key=lambda m: (-int((muni == m).sum()), m))
    if part == 'trial':
        m = munis[0]
        keep = muni != m
        t0 = time.time()
        r = auc_retrain(X[keep], y[keep], muni[keep], [0])
        dt = time.time() - t0
        log(f'  試運転 {m} を除く({keep.sum()}件)乱数0: AUC {r.auc.iloc[0]:.4f}  {dt:.1f}s'
            f' → 21市町村 × 乱数10 の見込み {dt * 21 * 10 / 60:.1f} 分')
        return

    seeds = list(range(n_seeds))
    rows, seedrows = [], []
    t0 = time.time()
    for m in munis:
        keep = muni != m
        r = auc_retrain(X[keep], y[keep], muni[keep], seeds)
        e = auc_eval_only(S, y, sp, keep)
        sub = meta[~keep]
        rows.append({'muniCd': m, 'n_removed': int((~keep).sum()), 'n_hi_removed': int(sub.y.sum()),
                     'n_groups': sub.muniyear.nunique(), 'years': ','.join(map(str, sorted(sub.year.unique()))),
                     'n_left': int(keep.sum()), 'n_muni_left': len(set(muni[keep])),
                     'auc_R': r.auc.mean(), 'auc_R_min': r.auc.min(), 'auc_R_max': r.auc.max(),
                     'alpha_at_max_R': r.alpha_at_max.mean(),
                     'auc_E': e.mean(), 'auc_E_seeds0_%d' % (n_seeds - 1): e[:n_seeds].mean()})
        seedrows.append(r.assign(muniCd=m))
        log(f'  {m:>6} 除く {rows[-1]["n_removed"]:>2}件: LOMO-R {rows[-1]["auc_R"]:.4f}'
            f' [{r.auc.min():.3f}, {r.auc.max():.3f}]  LOMO-E {rows[-1]["auc_E"]:.4f}  [{time.time() - t0:.0f}s]')
    df = pd.DataFrame(rows)
    df['auc_full'] = auc_full
    df['dR'] = df.auc_R - auc_full
    df['dE'] = df.auc_E - auc_full
    df['share_excess_R'] = (auc_full - df.auc_R) / (auc_full - 0.5)
    df['below_q95_R'] = df.auc_R < q95
    df['below_q95_E'] = df.auc_E < q95
    df = df.sort_values('dR')
    df.to_csv(os.path.join(out_dir, 'lomo.csv'), index=False, encoding='utf-8-sig')
    pd.concat(seedrows).to_csv(os.path.join(out_dir, 'lomo_per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[1市町村ずつ除いた全体 AUC(Δ の小さい順)]\n' + df.round(4).to_string(index=False))

    rho_RE = spearmanr(df.dR, df.dE).correlation
    rho_nR = spearmanr(df.n_removed, df.dR).correlation
    nb = int(df.below_q95_R.sum())
    reading = 1 if nb == 0 else (2 if nb <= 2 else 3)
    summ = {'auc_full': auc_full, 'q95_stage39': q95, 'n_seeds': n_seeds,
            'auc_R_min': df.auc_R.min(), 'auc_R_median': df.auc_R.median(), 'auc_R_max': df.auc_R.max(),
            'auc_E_min': df.auc_E.min(), 'auc_E_max': df.auc_E.max(),
            'n_below_q95_R': nb, 'n_below_q95_E': int(df.below_q95_E.sum()),
            'muni_below_R': ','.join(df.loc[df.below_q95_R, 'muniCd']),
            'max_share_excess_R': df.share_excess_R.max(),
            'spearman_dR_dE': rho_RE, 'spearman_nremoved_dR': rho_nR, 'reading': reading}
    pd.DataFrame([summ]).to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + pd.Series(summ).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A078({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-098')
    run(log, out_dir, args.part, args.seeds)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
