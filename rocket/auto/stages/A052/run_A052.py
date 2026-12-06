"""
A052(AEXP-052): 件数と市町村の多様さを分ける(Q-072、設定・読み方は計算の前に plan_queue.md に記入)。

A051 の MR(学習件を市町村ごと減らす)と、同じ fold・同じ件数で全市町村を残した WG を比べる。
WG の抽出: fold k の学習件の各市町村の中で、クラスごとに default_rng([72, k]) で順番を付けて多収・低収を交互に並べ、
市町村 m の j 番目の件に鍵 j / n_m を付けて、鍵の小さい順(同じ鍵は同じ乱数の順)の先頭 T_k(f) 件(T_k(f) = MR の件数)。
MiniRocket と StandardScaler は学習 fold 全体で fit(A051 と同じ)、Ridge だけ減らした件で学習。
主: Δ0.4 = AUC_WG(0.4) − AUC_MR(0.4)、市町村単位のクラスターブートストラップ。副: WG の傾きの置換 p(f = 1.0 は A051 の値)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A052/run_A052.py --part trial   (乱数0・置換20・ブートストラップ200。傾きの f = 1.0 の帰無は A051 の10乱数の平均なので試運転の傾きの p は目安だけ)
  venv_rocket/Scripts/python auto/stages/A052/run_A052.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A052/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A051'))
import run_A051 as a51  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

a49, a39 = a51.a49, a51.a39
s39, s38, s6, s13 = a39.s39, a51.s38, a51.s6, a51.s13
D39 = a51.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A052')
O51 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A051')
FRACS = [0.4, 0.55, 0.7, 0.85]


def wg_subsets(meta, sp, mr):
    """WG: 全市町村を残し、fold ごとに MR と同じ件数。"""
    y = meta.y.values
    mc = meta.muniCd.values
    out = []
    for k, (r, f, tr, te) in enumerate(sp):
        rng = np.random.default_rng([72, k])
        keys, tie = np.empty(len(tr)), rng.permutation(len(tr))
        for m in sorted(set(mc[tr])):
            pos = np.flatnonzero(mc[tr] == m)
            by = [rng.permutation(pos[y[tr][pos] == c]) for c in (0, 1)]
            if rng.integers(2):
                by = by[::-1]
            seq = []
            for i in range(max(len(by[0]), len(by[1]))):
                seq += [b[i] for b in by if i < len(b)]
            keys[seq] = np.arange(len(seq)) / len(seq)
        order = np.lexsort((tie, keys))
        n_mu = len(set(mc[tr]))
        per = {}
        for fr in FRACS:
            T = len(mr[k][fr])
            assert T >= n_mu, (k, fr, T, n_mu)
            per[fr] = np.sort(order[:T])
            assert len(set(mc[tr][per[fr]])) == n_mu
            assert len(set(y[tr][per[fr]])) == 2
        for a, b in zip(FRACS[:-1], FRACS[1:]):
            assert set(per[a]) <= set(per[b])
        out.append(per)
    return out


def run_seed(seed, X, meta, sp, subs_by, PI, n_check):
    """subs_by: {設計名: subsets}。返り値 {設計: {f: (fold ごとの AUC (n_fold, P+1), OOF スコア (repeat, n), alpha 上限)}}。"""
    y = meta.y.values
    feats = s6.fold_features('minirocket', seed, X, sp)
    jobs = [(nm, k, fr, Pn) for nm, (subs, Pn) in subs_by.items() for k in range(len(sp)) for fr in FRACS]
    res = Parallel(n_jobs=s13.N_JOBS)(
        delayed(a39.fold_job)(feats[k][0][subs_by[nm][0][k][fr]], feats[k][1], sp[k][2][subs_by[nm][0][k][fr]], y,
                              np.ones(len(y)), PI[:Pn], n_check) for nm, k, fr, Pn in jobs)
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
    out = {nm: {fr: [np.full((len(sp), Pn + 1), np.nan), np.full((s6.N_REPEATS, len(y)), np.nan), []] for fr in FRACS}
           for nm, (subs, Pn) in subs_by.items()}
    for (nm, k, fr, Pn), (dec, aon, *_) in zip(jobs, res):
        r, f, tr, te = sp[k]
        Yall = np.vstack([y, y[PI[:Pn]]])[:, te]
        o = out[nm][fr]
        o[0][k] = [a39.auc_or_nan(Yall[j], dec[j]) for j in range(Pn + 1)]
        o[1][r, te] = dec[0]
        o[2].append(np.isclose(aon[0], a39.BASE_ALPHAS[-1]))
    for nm in out:
        for fr in FRACS:
            o = out[nm][fr]
            out[nm][fr] = (np.nanmean(o[0], 0), o[1], float(np.mean(o[2])))
    return out, sum(x[4] for x in res)


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    y = meta.y.values
    mc = meta.muniCd.values
    sp = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '段階39 の120件')
    a51.FRACS = FRACS + [1.0]
    mr = a51.subsets(meta, sp)
    wg = wg_subsets(meta, sp, mr)
    for nm, subs in (('MR', mr), ('WG', wg)):
        log(f'  {nm} 学習件数の平均・市町村数の平均・両クラスがそろう集団の割合の平均: ' + '、'.join(
            f'f={fr} {np.mean([len(s[fr]) for s in subs]):.1f}・'
            f'{np.mean([len(set(mc[sp[k][2][s[fr]]])) for k, s in enumerate(subs)]):.1f}・'
            f'{np.mean([pd.Series(y[sp[k][2][s[fr]]]).groupby(meta.muniyear.values[sp[k][2][s[fr]]]).nunique().eq(2).mean() for k, s in enumerate(subs)]):.2f}'
            for fr in FRACS))
    log('  確認 WG は fold ごとに MR と同じ件数・全市町村を残す・割合の間で入れ子: True')
    PI = a49.make_perm(meta, P, 0)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    sv51 = pickle.load(open(os.path.join(O51, 'partial.pkl'), 'rb'))['done']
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
        out, n_redo = run_seed(seed, X, meta, sp, {'MR': (mr, 0), 'WG': (wg, P)}, PI, 2 if si == 0 else 1)
        dev = max(abs(out['MR'][fr][0][0] - sv51[seed][0][fr][0]) for fr in FRACS)
        if dev > 1e-9:
            raise SystemExit(f'乱数{seed}: MR が A051 の保存値と合わない(最大の差 {dev:.2e})。止めて報告する')
        done[seed] = out
        pickle.dump({'tag': tag, 'done': done}, open(part, 'wb'))
        log(f'  乱数{seed}: ' + '、'.join(f'f={fr} MR {out["MR"][fr][0][0]:.4f} WG {out["WG"][fr][0][0]:.4f}'
                                        f'(上限 {out["WG"][fr][2]:.2f})' for fr in FRACS)
            + f'  A051 との差 {dev:.1e}・学習し直し {n_redo}  [{time.time() - t0:.0f}s]')

    # 割合ごとの AUC と WG の傾き(f = 1.0 は A051)
    c51 = pd.read_csv(os.path.join(O51, 'curve.csv'), encoding='utf-8-sig')
    n1 = float(c51.loc[c51.frac == 1.0, 'n_train_mean'].iloc[0])
    a1_obs = float(np.mean([sv51[s][0][1.0][0] for s in seeds]))
    rows = []
    WGm = np.stack([np.mean([done[s]['WG'][fr][0] for s in seeds], 0) for fr in FRACS])  # (frac, P+1)
    for i, fr in enumerate(FRACS):
        mr_a = np.mean([done[s]['MR'][fr][0][0] for s in seeds])
        nl = WGm[i, 1:]
        rows.append({'frac': fr, 'n_train_mean': np.mean([len(s_[fr]) for s_ in wg]),
                     'n_muni_MR': np.mean([len(set(mc[sp[k][2][s_[fr]]])) for k, s_ in enumerate(mr)]),
                     'n_muni_WG': np.mean([len(set(mc[sp[k][2][s_[fr]]])) for k, s_ in enumerate(wg)]),
                     'auc_MR': mr_a, 'auc_WG': WGm[i, 0], 'diff_WG_MR': WGm[i, 0] - mr_a,
                     'WG_seed_min': min(done[s]['WG'][fr][0][0] for s in seeds),
                     'WG_seed_max': max(done[s]['WG'][fr][0][0] for s in seeds),
                     'WG_null_mean': nl.mean() if P else np.nan, 'WG_null_q95': np.quantile(nl, .95) if P else np.nan,
                     'WG_p': (int(np.sum(nl >= WGm[i, 0])) + 1) / (P + 1),
                     'alpha_at_max_MR': np.mean([done[s]['MR'][fr][2] for s in seeds]),
                     'alpha_at_max_WG': np.mean([done[s]['WG'][fr][2] for s in seeds])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'curve.csv'), index=False, encoding='utf-8-sig')
    log('\n[割合ごとの全体 AUC(乱数の平均)]\n' + df.round(4).to_string(index=False))

    x = np.log2(list(df.n_train_mean) + [n1])
    lines = {}
    if P:
        null51 = np.load(os.path.join(O51, 'null_curve.npy'))  # (5 割合, P)
        assert null51.shape[0] == 5 and null51.shape[1] >= P  # A051 の置換 i = 0〜999(同じ default_rng([0, i]))
        Yw = np.vstack([WGm, np.r_[a1_obs, null51[4][:P]][None]])
        b = a51.slope(x, Yw)
        b_obs, b_null = b[0], b[1:]
        p = (int(np.sum(b_null >= b_obs)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        sl51 = pd.read_csv(os.path.join(O51, 'slope.csv'), encoding='utf-8-sig')
        lines = {'slope_WG_per_doubling': b_obs, 'null_mean': b_null.mean(), 'null_sd': b_null.std(),
                 'null_q95': np.quantile(b_null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                 'slope_MR_A051': float(sl51.slope_per_doubling.iloc[0]),
                 'slope_WG_minus_MR(記述)': b_obs - float(sl51.slope_per_doubling.iloc[0]), 'n_perm': P}
        sl = pd.DataFrame([lines])
        sl.to_csv(os.path.join(out_dir, 'slope.csv'), index=False, encoding='utf-8-sig')
        log('\n[副: WG の傾き(AUC / 学習件数の倍、f = 1.0 は A051 の値)]\n' + sl.round(4).T.to_string())

    # 差(市町村単位のクラスターブートストラップ)
    res = {}
    for nm in ('MR', 'WG'):
        for fr in FRACS:
            res[f'{nm}{fr}'] = {'S': np.stack([done[s][nm][fr][1] for s in seeds]),
                                'seed': [{'all_auc': done[s][nm][fr][0][0]} for s in seeds]}
    pairs = [(f'WG{fr}', f'MR{fr}') for fr in FRACS]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主の評価・乱数(全ペア)')
    dd['role'] = ['主'] + ['記述'] * (len(FRACS) - 1)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差 WG − MR(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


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
    log(f'A052({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-072')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 200)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
