"""
A015(AEXP-015): NP の日の無作為な並べ替え200通りの中での NP の位置(Q-024)。

NP(雨の直後の減少、段階39 の NP_X.npy)の各圃場の59日を default_rng([16, r, i]) で並べ替えた入力を
r = 0〜199 の200通り作り、段階39 と同じ評価(カーネルの乱数0だけ)で全体 AUC・W・B を出す。
NP(並べ替えなし、乱数0)の AUC がこの分布のどこにあるか(p_order)を見る。段階25 の S2a を NP に当てたもの。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A015\\run_A015.py --part trial   (並べ替え3通り、所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A015\\run_A015.py --part main    (本番、200通り。途中結果から再開できる)
出力: rocket/auto/outputs/A015/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
s12 = s38.s12
D39 = a8.D39
O39 = a8.O39
O14 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A014')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A015')
SEED = 0
TYPES = ['W', 'B']


def evaluate_one(X, meta, sp):
    """カーネルの乱数0で、fold の AUC の平均・W・B・alpha が上限の割合。fold の AUC も返す。"""
    y = meta.y.values
    feats = s6.fold_features('minirocket', SEED, X, sp)
    f_auc, alpha_max, counts = [], [], []
    for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats):
        clf = s6.RidgeNTrain().fit(Ftr, y[tr])
        dec = clf.decision_function(Fte)
        f_auc.append(roc_auc_score(y[te], dec) if len(np.unique(y[te])) == 2 else np.nan)
        alpha_max.append(np.isclose(clf.alpha_ / len(tr), s6.BASE_ALPHAS[-1]))
        counts.append(s12.pair_counts(dec, y[te], s12.pair_masks(meta, te)))
    row = {'all_auc': float(np.nanmean(f_auc)), 'alpha_at_max': float(np.mean(alpha_max))}
    for t in TYPES:
        a, _ = s12.repeat_auc(counts, sp, t)
        row[t] = float(np.nanmean(a))
    return row, np.array(f_auc)


def shuffled(NP, r):
    return np.vstack([NP[i, np.random.default_rng([16, r, i]).permutation(NP.shape[1])] for i in range(len(NP))])


def part_run(log, out_dir, n_shuf):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    assert NP.shape == (120, 59)
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')

    # 基準: NP(並べ替えなし)の乱数0。段階39 の保存済みの fold の AUC と照合する
    t0 = time.time()
    ref, f_auc = evaluate_one(NP[:, None, :], meta, sp)
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)['out']
    f0 = saved['folds'][0]
    ok = np.allclose(f_auc, f0.auc.values, equal_nan=True, rtol=0, atol=1e-12)
    s0 = pd.DataFrame(saved['seed']).iloc[0]
    okwb = all(np.isclose(ref[t], s0[t], atol=1e-12) for t in TYPES)
    log(f'  NP 乱数0: 全体 AUC {ref["all_auc"]:.4f} W {ref["W"]:.4f} B {ref["B"]:.4f} alpha 上限 {ref["alpha_at_max"]:.2f}'
        f'(段階39 の保存値と fold の AUC が一致 {ok}、W・B が一致 {okwb}、{time.time() - t0:.1f} 秒)')
    if not (ok and okwb):
        raise SystemExit('保存済みの値と合わない。止めて報告する')

    part = os.path.join(out_dir, 'partial_shuf.csv')
    done = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame()
    rows = done.to_dict('records')
    start = len(rows)
    if start:
        log(f'  途中結果 {start} 通りを読み込んだ')
    for r in range(start, n_shuf):
        t1 = time.time()
        Xs = shuffled(NP, r)
        assert all(np.array_equal(np.sort(Xs[i]), np.sort(NP[i])) for i in range(len(NP)))
        row, _ = evaluate_one(Xs[:, None, :], meta, sp)
        rows.append({'r': r, **row})
        pd.DataFrame(rows).to_csv(part, index=False)
        log(f'  並べ替え {r:3d}: 全体 AUC {row["all_auc"]:.4f} W {row["W"]:.4f} B {row["B"]:.4f} '
            f'alpha 上限 {row["alpha_at_max"]:.2f}({time.time() - t1:.1f} 秒)')
    sh = pd.DataFrame(rows)
    summarize(log, out_dir, ref, sh)


def summarize(log, out_dir, ref, sh):
    P = len(sh)
    null39 = np.load(os.path.join(O39, 'null_NP.npy'))
    q95_39 = float(np.quantile(null39[:, 1] if null39.ndim == 2 else null39, 0.95))
    a14 = pd.read_csv(os.path.join(O14, 'per_seed.csv'))
    a14 = a14[a14.seed == SEED].set_index('config')
    out = []
    for t in ['all_auc', 'W', 'B']:
        v = sh[t].values
        o = ref[t]
        out.append({'metric': t, 'NP_seed0': o, 'shuf_mean': v.mean(), 'shuf_sd': v.std(ddof=1),
                    'shuf_q025': np.quantile(v, 0.025), 'shuf_q975': np.quantile(v, 0.975),
                    'n_shuf': P, 'p_order': (1 + (v >= o).sum()) / (1 + P),
                    'NP_sort_seed0': a14.loc['NP_sort', t], 'NP_sort_upper_frac': (v >= a14.loc['NP_sort', t]).mean(),
                    'NP_shuf_seed0': a14.loc['NP_shuf', t], 'NP_shuf_upper_frac': (v >= a14.loc['NP_shuf', t]).mean()})
    sm = pd.DataFrame(out)
    m = sm.set_index('metric')
    frac = (m.loc['all_auc', 'shuf_mean'] - 0.5) / (ref['all_auc'] - 0.5)
    sm.to_csv(os.path.join(out_dir, 'order_summary.csv'), index=False, encoding='utf-8-sig')
    sh.to_csv(os.path.join(out_dir, 'shuffle_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[並べ替え {P} 通りの分布と NP(乱数0)の位置]')
    log(sm.round(4).to_string(index=False))
    log(f'\n  主の量 p_order(全体 AUC) = {m.loc["all_auc", "p_order"]:.4f}')
    log(f'  (並べ替えの平均 − 0.5) / (NP − 0.5) = {frac:.3f}')
    log(f'  段階39 の NP の置換の95%点(乱数0〜9 の平均の帰無) {q95_39:.4f}、並べ替えの平均がそれを上回る '
        f'{m.loc["all_auc", "shuf_mean"] > q95_39}、並べ替えのうち95%点を上回る割合 {(sh.all_auc > q95_39).mean():.3f}')
    log(f'  alpha が上限の fold の割合: NP {ref["alpha_at_max"]:.2f}、並べ替えの平均 {sh.alpha_at_max.mean():.2f}')
    pd.DataFrame([{'q95_stage39': q95_39, 'frac_excess': frac}]).to_csv(
        os.path.join(out_dir, 'extra.csv'), index=False, encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial' if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'a', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A015({args.part})  並列数 {s13.N_JOBS}')
    part_run(log, out_dir, 3 if args.part == 'trial' else 200)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
