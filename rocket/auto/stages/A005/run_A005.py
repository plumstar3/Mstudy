"""
A005(AEXP-005): 年の向きの非対称を、学習件数をそろえて見る(Q-008)。

AEXP-003 の LOYO の2017年テスト(2016・2018年の86件で学習、D_A_W3 0.541)を、学習件数を
2016年テスト側(41件)にそろえてやり直す。テストは2017年の34件。
  - 学習 = 2016年の市町村単位の部分集合(累計34件以上になるまで先頭から足す) + 2018年の全件
    部分集合は 2016年の市町村を default_rng([8, r]) で並べ替える(r = 0〜19 の20通り)
  - カーネルの乱数 0〜9
  - 置換: ラベルを市町村×年の中で120件すべてについて並べ替え、1000回、default_rng([9, i])。
    置換ごとに学習し直す(段階20 の一括 Ridge `_fold_m`。観測ラベルは sklearn と照合)
  - 主の指標: 2017年の34件の AUC を部分集合20通り × カーネルの乱数10通りで平均。帰無分布も同じ200通りで平均
主は D_A_W3、参考は D_full。読み込み・ペアの AUC は A003(run_A003.py)の関数を使う。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A005\\run_A005.py --part check   (部分集合の確認と、86件の学習で AEXP-003 の値が出るかの照合)
  venv_rocket\\Scripts\\python auto\\stages\\A005\\run_A005.py --part trial   (所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A005\\run_A005.py --part main    (本番)
出力: rocket/auto/outputs/A005/(試運転は trial/、確認は check/)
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
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A003'))
import run_A003 as a3  # noqa: E402

s20, BASE_ALPHAS, N_JOBS, permute_within = a3.s20, a3.BASE_ALPHAS, a3.N_JOBS, a3.permute_within
D41 = a3.D41
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A005')
SUB_BASE, PERM_BASE = 8, 9
N_SUB = 20
TARGET_2016 = 34  # 2016年から取る件数の下限(+ 2018年の7件 ≒ 41件)
TEST_YEAR = 2017
TARGETS = {'D_A_W3': '主', 'D_full': '参考'}
A003_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A003', 'summary.csv')


def make_subsets(meta, log):
    yr, y = meta.year.values, meta.y.values.astype(int)
    te = np.flatnonzero(yr == TEST_YEAR)
    i18 = np.flatnonzero(yr == 2018)
    m16 = meta[yr == 2016]
    munis = np.array(sorted(m16.muniCd.unique()))
    subs = []
    for r in range(N_SUB):
        order = np.random.default_rng([SUB_BASE, r]).permutation(munis)
        chosen, n = [], 0
        for m in order:
            chosen.append(m)
            n += int((m16.muniCd == m).sum())
            if n >= TARGET_2016:
                break
        tr = np.sort(np.concatenate([np.flatnonzero((yr == 2016) & meta.muniCd.isin(chosen).values), i18]))
        assert not (yr[tr] == TEST_YEAR).any()
        if y[tr].min() == y[tr].max():
            raise SystemExit(f'部分集合 {r} の学習側が片方のクラスだけ。止めて記録する')
        subs.append((r, tr, chosen))
        log(f'  部分集合 {r:2d}: 学習 {len(tr)} 件(2016年 {len(tr) - len(i18)}・2018年 {len(i18)}、多収 {int(y[tr].sum())})、'
            f'2016年の市町村 {len(chosen)}')
    ntr = [len(tr) for _, tr, _ in subs]
    log(f'  学習件数 {min(ntr)}〜{max(ntr)}(平均 {np.mean(ntr):.1f})、テスト {len(te)} 件')
    return te, subs


def run(log, out_dir, seeds, P, part):
    meta = a3.load(log)
    y = meta.y.values.astype(int)
    te, subs = make_subsets(meta, log)
    masks = a3.pair_masks(meta, te)
    a3s = pd.read_csv(A003_SUM, encoding='utf-8-sig').set_index(['config', 'metric'])
    if part == 'check':
        # 86件(2016・2018年の全件)で学習すると AEXP-003 の2017年テストの値に一致するか
        tr_full = np.flatnonzero(meta.year.values != TEST_YEAR)
        Y2 = np.vstack([y, y])
        for nm in TARGETS:
            X = np.load(os.path.join(D41, f'{nm}_X.npy'))
            v = [roc_auc_score(y[te], s20._fold_m(s, X, tr_full, te, Y2[:, tr_full])[1][0]) for s in range(10)]
            ref = a3s.loc[(nm, 'ALL_2017'), 'mean']
            log(f'  照合 {nm}: 86件で学習した2017年の AUC {np.mean(v):.6f}、AEXP-003 {ref:.6f}')
            assert np.isclose(np.mean(v), ref, atol=1e-9), '保存済みの値と合わない。止めて記録する'
        return
    Ym = np.array([permute_within(y, meta.muniyear.to_numpy(dtype=str), np.random.default_rng([PERM_BASE, i]))
                   for i in range(P)]).reshape(P, len(y))
    Yall = np.vstack([y, Ym]).astype(int)
    rows, sub_rows = [], []
    for nm, role in TARGETS.items():
        X = np.load(os.path.join(D41, f'{nm}_X.npy'))
        assert X.shape[0] == 120
        part_f = os.path.join(out_dir, f'partial_{nm}.pkl')
        t0 = time.time()
        if os.path.exists(part_f):
            with open(part_f, 'rb') as fh:
                saved = pickle.load(fh)
            assert saved['tag'] == (seeds, P)
            res = saved['res']
            log(f'\n[{nm}] 途中結果を読み込んだ')
        else:
            jobs = [(s, r) for s in seeds for r in range(N_SUB)]
            out = Parallel(n_jobs=N_JOBS)(delayed(s20._fold_m)(s, X, subs[r][1], te, Yall[:, subs[r][1]])
                                          for s, r in jobs)
            assert all(o[2] for o in out), '観測ラベルで、まとめて解いた結果が sklearn と一致しない'
            res = {j: o for j, o in zip(jobs, out)}
            with open(part_f, 'wb') as fh:
                pickle.dump({'tag': (seeds, P), 'res': res}, fh)
            log(f'\n[{nm}] 学習と置換 {time.time() - t0:.0f}s、学習し直した組 {sum(o[3] for o in out)}')
        stat = {t: [] for t in a3.TYPES}
        npair = {}
        for s in seeds:
            for r, tr, _ in subs:
                alpha, dec, ok, nr = res[(s, r)]
                pa = a3.pair_auc(dec, Yall[:, te], masks)
                assert np.isclose(roc_auc_score(y[te], dec[0]), pa['ALL'][0][0], rtol=0, atol=1e-12)
                for t in a3.TYPES:
                    stat[t].append(pa[t][0])
                    npair[t] = int(pa[t][1][0])
                sub_rows.append({'config': nm, 'seed': s, 'subset': r, 'n_train': len(tr),
                                 'auc': pa['ALL'][0][0], 'W': pa['W'][0][0], 'B': pa['B'][0][0],
                                 'bacc': balanced_accuracy_score(y[te], (dec[0] > 0).astype(int)),
                                 'alpha_at_max': float(np.isclose(alpha / len(tr), BASE_ALPHAS[-1]))})
        sr = pd.DataFrame([x for x in sub_rows if x['config'] == nm])
        per_sub = sr.groupby('subset').auc.mean()
        for t in a3.TYPES:
            A = np.stack(stat[t])               # (200, 1 + P)
            v = A[:, 0].mean()
            nl = np.nanmean(A[:, 1:], axis=0)
            np.save(os.path.join(out_dir, f'null_{nm}_{t}.npy'), nl)
            p = (1 + int(np.sum(nl >= v))) / (1 + P)
            ref = a3s.loc[(nm, f'{t}_2017'), 'mean']
            rows.append({'role': role, 'config': nm, 'metric': t, 'mean': v, 'null_mean': np.nanmean(nl),
                         'null_q95': np.nanquantile(nl, .95), 'p': p, 'n_perm': P, 'n_pairs': npair[t],
                         'subset_auc_min': per_sub.min() if t == 'ALL' else np.nan,
                         'subset_auc_max': per_sub.max() if t == 'ALL' else np.nan,
                         'subset_auc_sd': per_sub.std() if t == 'ALL' else np.nan,
                         'bacc': sr.bacc.mean() if t == 'ALL' else np.nan,
                         'alpha_at_max': sr.alpha_at_max.mean() if t == 'ALL' else np.nan,
                         'A003_2017_train86': ref,
                         'A003_2016_train41': a3s.loc[(nm, f'{t}_2016'), 'mean']})
            log(f'  {nm} {t:3s}: {v:.4f}、帰無の平均 {np.nanmean(nl):.3f}・95%点 {np.nanquantile(nl, .95):.4f}、'
                f'p {p:.4f}、ペア {npair[t]}(AEXP-003 2017年 86件学習 {ref:.4f})')
        log(f'  {nm}: 部分集合ごとの AUC {per_sub.min():.3f}〜{per_sub.max():.3f}(SD {per_sub.std():.3f})、'
            f'alpha 上限 {sr.alpha_at_max.mean():.2f}  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(sub_rows).to_csv(os.path.join(out_dir, 'per_subset_seed.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'subset': r, 'n_train': len(tr), 'munis_2016': ' '.join(c)} for r, tr, c in subs]).to_csv(
        os.path.join(out_dir, 'subsets.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='check', choices=['check', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part != 'main' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A005({args.part})  並列数 {N_JOBS}')
    if args.part == 'check':
        run(log, out_dir, None, 0, 'check')
    elif args.part == 'trial':
        run(log, out_dir, [0, 1], 20, 'trial')
    else:
        run(log, out_dir, list(range(10)), 1000, 'main')
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
