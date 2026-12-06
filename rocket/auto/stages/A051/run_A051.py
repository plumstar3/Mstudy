"""
A051(AEXP-051): NP の学習曲線(Q-071、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の NP(120, 1, 59)、分割 make_splits(y, muniCd, 5, 20, 0)。各 fold で
  MiniRocket(9,996)→ StandardScaler(with_mean=False) は学習 fold 全体で fit(ラベルを使わない。s6._one_fold)
  Ridge(A039 の核の形の解き方を重み1で。alphas = logspace(−3, 3, 10) × 減らした件数)は減らした件だけで学習
学習件の減らし方: 学習 fold の市町村を default_rng([71, k])(k = fold の通し番号)で並べ、累計が round(f × n_train) 以上、
かつ両クラスがそろうまで先頭から加える(f = 0.4・0.55・0.7・0.85・1.0。小さい f は大きい f に含まれる)。テスト fold は変えない。
主の統計量: 割合ごとの全体 AUC(fold の平均 → 乱数の平均)を x = log2(割合ごとの学習件数の平均)に当てはめた最小二乗の傾き。
置換は市町村×年の中の並べ替え default_rng([0, i])(段階13・A049 の B3_120 と同じ)。同じ置換を全割合で使う。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A051/run_A051.py --part trial   (乱数0・置換20)
  venv_rocket/Scripts/python auto/stages/A051/run_A051.py --part main    (乱数0〜9・置換1000)
出力: rocket/auto/outputs/A051/(試運転は trial/)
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

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A049'))
import run_A049 as a49  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

a39, s38, s6, s13 = a49.a39, a49.s38, a49.s6, a49.s13
D39 = a49.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A051')
FRACS = [0.4, 0.55, 0.7, 0.85, 1.0]


def subsets(meta, sp):
    """fold ごと・割合ごとの学習件の位置(tr の中の位置)。入れ子になる。"""
    y = meta.y.values
    mc = meta.muniCd.values
    out = []
    for k, (r, f, tr, te) in enumerate(sp):
        munis = np.array(sorted(set(mc[tr])))
        order = np.random.default_rng([71, k]).permutation(munis)
        per = {}
        for fr in FRACS:
            target = int(round(fr * len(tr)))
            chosen = []
            for m in order:
                chosen.append(m)
                pos = np.flatnonzero(np.isin(mc[tr], chosen))
                if len(pos) >= target and len(set(y[tr][pos])) == 2:
                    break
            per[fr] = pos
        for a, b in zip(FRACS[:-1], FRACS[1:]):
            assert set(per[a]) <= set(per[b])
        assert len(per[1.0]) == len(tr)
        out.append(per)
    return out


def run_seed(seed, X, meta, sp, subs, PI, n_check):
    y = meta.y.values
    feats = s6.fold_features('minirocket', seed, X, sp)
    P = len(PI)
    Yall = np.vstack([y, y[PI]])
    A = {fr: np.full((len(sp), P + 1), np.nan) for fr in FRACS}
    amax = {fr: [] for fr in FRACS}
    jobs = [(k, fr) for k in range(len(sp)) for fr in FRACS]
    res = Parallel(n_jobs=s13.N_JOBS)(
        delayed(a39.fold_job)(feats[k][0][subs[k][fr]], feats[k][1], sp[k][2][subs[k][fr]], y, np.ones(len(y)), PI,
                              n_check) for k, fr in jobs)
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
    for (k, fr), (dec, aon, *_) in zip(jobs, res):
        te = sp[k][3]
        Yte = Yall[:, te]
        A[fr][k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        amax[fr].append(np.isclose(aon[0], a39.BASE_ALPHAS[-1]))
    return {fr: np.nanmean(A[fr], 0) for fr in FRACS}, {fr: float(np.mean(amax[fr])) for fr in FRACS}, \
        sum(x[4] for x in res)


def slope(x, Y):
    """Y: (n_frac, m) → 各列の最小二乗の傾き。"""
    xc = x - x.mean()
    return (xc[:, None] * (Y - Y.mean(0))).sum(0) / (xc ** 2).sum()


def part_eval(log, out_dir, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '段階39 の120件')
    subs = subsets(meta, sp)
    ntr = {fr: np.mean([len(s[fr]) for s in subs]) for fr in FRACS}
    nmu = {fr: np.mean([len(set(meta.muniCd.values[sp[k][2][s[fr]]])) for k, s in enumerate(subs)]) for fr in FRACS}
    log('  学習件数の平均(最小〜最大)・市町村数の平均: ' + '、'.join(
        f'f={fr} {ntr[fr]:.1f}({min(len(s[fr]) for s in subs)}〜{max(len(s[fr]) for s in subs)})・{nmu[fr]:.1f}'
        for fr in FRACS))
    PI = a49.make_perm(meta, P, 0)
    log('  確認 置換は市町村×年の中だけで並べ替える: True、小さい割合の件は大きい割合に含まれる: True')
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    part = os.path.join(out_dir, 'partial.pkl')
    tag = {'seeds': seeds, 'P': P, 'fracs': FRACS}
    done = {}
    if os.path.exists(part):
        sv = pickle.load(open(part, 'rb'))
        if sv['tag'] == tag:
            done = sv['done']
    for si, seed in enumerate(seeds):
        if seed in done:
            log(f'  乱数{seed}: 途中結果を読み込んだ')
            continue
        t0 = time.time()
        auc, amax, n_redo = run_seed(seed, X, meta, sp, subs, PI, 2 if si == 0 else 1)
        done[seed] = (auc, amax)
        pickle.dump({'tag': tag, 'done': done}, open(part, 'wb'))
        log(f'  乱数{seed}: ' + '、'.join(f'f={fr} {auc[fr][0]:.4f}(上限 {amax[fr]:.2f})' for fr in FRACS)
            + f'  学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    ref = {r['seed']: r['all_auc'] for r in a39.load_ref(seeds)['seed']}
    dev = max(abs(done[s][0][1.0][0] - ref[s]) for s in seeds)
    log(f'  確認 f=1.0 の観測 AUC と段階39 の NP の保存値の最大の差: {dev:.2e}')
    if dev > 1e-6:
        raise SystemExit('f=1.0 が段階39 の保存値と合わない。止めて報告する')
    M = np.stack([np.stack([done[s][0][fr] for fr in FRACS]) for s in seeds])  # (seed, frac, P+1)
    Mm = M.mean(0)
    x = np.log2([ntr[fr] for fr in FRACS])
    b = slope(x, Mm)
    b_obs, b_null = b[0], b[1:]
    p = (int(np.sum(b_null >= b_obs)) + 1) / (P + 1)
    rows = []
    for i, fr in enumerate(FRACS):
        a, nl = Mm[i, 0], Mm[i, 1:]
        rows.append({'frac': fr, 'n_train_mean': ntr[fr], 'n_muni_mean': nmu[fr], 'auc': a,
                     'seed_min': M[:, i, 0].min(), 'seed_max': M[:, i, 0].max(),
                     'null_mean': nl.mean(), 'null_q95': np.quantile(nl, .95),
                     'p': (int(np.sum(nl >= a)) + 1) / (P + 1),
                     'alpha_at_max': np.mean([done[s][1][fr] for s in seeds])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'curve.csv'), index=False, encoding='utf-8-sig')
    lo, hi = a39.wilson(p, P) if P else (np.nan, np.nan)
    sl = pd.DataFrame([{'slope_per_doubling': b_obs, 'null_mean': b_null.mean() if P else np.nan,
                        'null_sd': b_null.std() if P else np.nan,
                        'null_q95': np.quantile(b_null, .95) if P else np.nan, 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                        'seed_slopes_min': min(slope(x, M[s][:, :1])[0] for s in range(len(seeds))),
                        'seed_slopes_max': max(slope(x, M[s][:, :1])[0] for s in range(len(seeds))),
                        'extrap_auc_at_2x_n96(推測)': Mm[-1, 0] + b_obs, 'n_perm': P, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}'}])
    sl.to_csv(os.path.join(out_dir, 'slope.csv'), index=False, encoding='utf-8-sig')
    if P:
        np.save(os.path.join(out_dir, 'null_curve.npy'), Mm[:, 1:])
    log('\n[割合ごとの全体 AUC(乱数の平均)]\n' + df.round(4).to_string(index=False))
    log('\n[主: 傾き(AUC / 学習件数の倍)]\n' + sl.round(4).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = OUT_MAIN if args.part == 'main' else os.path.join(OUT_MAIN, args.part)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A051({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-071')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20)
    else:
        part_eval(log, out_dir, list(range(10)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
