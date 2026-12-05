"""
A032(AEXP-032): 降水で決めた N_post(NP_apc5)を年をまたいで確かめる(Q-048、計算の前に plan_queue.md に記入)。

AEXP-010・011 の leave-one-year-out(テストの年 2016・2017、2018年は学習だけ)を、入力だけ替えて行う。
  - 入力: NP_apc5(主)・NP_apc1(参考)は AEXP-030 の保存済み、NP(参考)は段階39 の保存済み(120件)
  - alpha の選び方: AEXP-011 の G_base(GCV、logspace(−3, 3, 10) × n)・I_auc(19個から内側の GroupKFold(4) の AUC)。
    G_wide も同時に計算されるが記述
  - カーネルの乱数 0〜9。置換は市町村×年の中で120件すべてのラベルを1000回、default_rng([32, i])、置換ごとに alpha を選び直す
  - 判定: NP_apc5 の2016年テストの AUC が G_base と I_auc の両方で p < 0.05 のときだけ「年をまたいでも偶然以上」
  - 差(記述): 2016年テストの NP_apc5 − NP・NP_apc1 − NP を、テストの市町村単位のクラスターブートストラップ2000回

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A032/run_A032.py --part trial   (乱数0・1、置換20、ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A032/run_A032.py --part main    (乱数0〜9、置換1000、ブートストラップ2000)
出力: rocket/auto/outputs/A032/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A011'))
import run_A011 as a11  # noqa: E402
from run_stage19 import N_JOBS  # noqa: E402
from src.evaluation import permute_within  # noqa: E402

D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
DA30 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
A011_SUMMARY = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A011', 'summary.csv')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A032')
PERM_BASE = 32
CONFIGS = {'NP_apc5': ('主', os.path.join(DA30, 'NP_apc5_X.npy')),
           'NP_apc1': ('参考', os.path.join(DA30, 'NP_apc1_X.npy')),
           'NP': ('参考(AEXP-011 の再現の確認)', os.path.join(D39, 'NP_X.npy'))}
YEARS = [2016, 2017]
JUDGE_SETS = ['G_base', 'I_auc']


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def boot_diffs(scores, y, muni, pairs, n_boot, rng):
    """scores[(config, set)]: (seeds, n) のテストの決定関数。テストの市町村単位でリサンプルし、乱数ごとの AUC の平均の差。"""
    pos, neg = y == 1, y == 0
    G = {}
    for key, S in scores.items():
        g = (S[:, :, None] > S[:, None, :]) + 0.5 * (S[:, :, None] == S[:, None, :])
        G[key] = g[:, pos][:, :, neg]  # (seeds, n_pos, n_neg)
    um, inv = np.unique(muni, return_inverse=True)

    def auc(key, w):
        wp, wn = w[pos], w[neg]
        W = wp[:, None] * wn[None, :]
        return float(((G[key] * W[None]).sum(axis=(1, 2)) / W.sum()).mean())

    obs = {pr: auc(pr[0], np.ones(len(y))) - auc(pr[1], np.ones(len(y))) for pr in pairs}
    bs = {pr: [] for pr in pairs}
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(um), len(um)), minlength=len(um))
        w = cnt[inv].astype(float)
        if w[pos].sum() == 0 or w[neg].sum() == 0:
            continue
        for pr in pairs:
            bs[pr].append(auc(pr[0], w) - auc(pr[1], w))
    rows = []
    for pr in pairs:
        b = np.array(bs[pr])
        rows.append({'a': f'{pr[0][0]}|{pr[0][1]}', 'b': f'{pr[1][0]}|{pr[1][1]}', 'diff': obs[pr],
                     'lo': np.quantile(b, .025), 'hi': np.quantile(b, .975), 'frac_pos': float(np.mean(b > 0)),
                     'n_boot': len(b)})
    return pd.DataFrame(rows)


def run(log, out_dir, seeds, P, n_boot):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m30 = pd.read_csv(os.path.join(DA30, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(meta.field_id.values, m30.field_id.values) and np.array_equal(meta.year.values, m30.year.values)
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて記録する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values.astype(int)
    muni = meta.muniCd.to_numpy(dtype=str)
    my = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.values
    Yall = np.vstack([y] + [permute_within(y, my, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).astype(int)
    folds = []
    for Y in YEARS:
        tr, te = np.flatnonzero(yr != Y), np.flatnonzero(yr == Y)
        log(f'  LOYO テスト {Y}年: 学習 {len(tr)} 件(多収 {y[tr].sum()})・{len(set(muni[tr]))} 市町村、'
            f'テスト {len(te)} 件(多収 {y[te].sum()})・{len(set(muni[te]))} 市町村')
        folds.append((tr, te))
    X0 = np.load(CONFIGS['NP_apc5'][1])
    a11.check_inner(X0, folds[0][0], muni[folds[0][0]], y, seeds[0], log)
    a011 = pd.read_csv(A011_SUMMARY, encoding='utf-8-sig')
    allrows, scores, at_top = [], {}, []
    for nm, (role, path) in CONFIGS.items():
        X = np.load(path)
        assert X.shape == (120, 1, 59), X.shape
        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        t0 = time.time()
        if os.path.exists(part):
            with open(part, 'rb') as fh:
                saved = pickle.load(fh)
            assert saved['tag'] == (seeds, P)
            res = saved['res']
            log(f'\n[{nm}] 途中結果を読み込んだ')
        else:
            jobs = [(s, k) for s in seeds for k in range(len(folds))]
            outs = Parallel(n_jobs=N_JOBS)(delayed(a11.job)(s, X, folds[k][0], folds[k][1], Yall, muni[folds[k][0]],
                                                            my[folds[k][1]]) for s, k in jobs)
            assert all(o['ok'] for o in outs), '観測ラベルで、まとめて解いた結果が sklearn と一致しない'
            res = dict(zip(jobs, outs))
            with open(part, 'wb') as fh:
                pickle.dump({'tag': (seeds, P), 'res': res}, fh)
            log(f'\n[{nm}] {len(jobs)} 組 {time.time() - t0:.0f}s、sklearn で学習し直した置換 '
                f'{sum(o["n_redo"] for o in outs)}')
        sm, desc = a11.summarize(res, YEARS, seeds, P, 'loyo')
        sm.insert(1, 'input', nm)
        sm['role'] = [role if (r.metric == 'ALL_2016' and r.config in JUDGE_SETS) else '記述' for r in sm.itertuples()]
        allrows.append(sm)
        for st in a11.SETS:
            at_top.append({'input': nm, 'set': st, 'at_top_obs': desc[st]['at_top'],
                           'at_top_null': desc[st]['at_top_null'], 'hist': desc[st]['best_hist'].tolist()})
        if nm == 'NP' and len(seeds) == 10:
            for st in JUDGE_SETS:
                g = sm[(sm.config == st) & (sm.metric == 'ALL_2016')].auc.iloc[0]
                ref = a011[(a011.design == 'loyo') & (a011.config == st) & (a011.metric == 'ALL_2016')].auc.iloc[0]
                log(f'  確認: NP {st} の2016年テストの観測 AUC {g:.6f}、AEXP-011 {ref:.6f}')
                if not np.isclose(g, ref, rtol=0, atol=1e-9):
                    raise SystemExit('保存済みの値と合わない。止めて記録する')
        te16 = folds[0][1]
        for st in JUDGE_SETS:
            scores[(nm, st)] = np.array([res[(s, 0)][st]['dec0'] for s in seeds])
        recs = []
        for s in seeds:
            for k, Y in enumerate(YEARS):
                te = folds[k][1]
                for st in a11.SETS:
                    recs.append(pd.DataFrame({'input': nm, 'config': st, 'seed': s, 'test_year': Y,
                                              'field_id': meta.field_id.values[te], 'muniyear': my[te], 'y': y[te],
                                              'score': res[(s, k)][st]['dec0'], 'alpha_idx': res[(s, k)][st]['best'][0]}))
        pd.concat(recs).to_csv(os.path.join(out_dir, f'scores_{nm}.csv'), index=False, encoding='utf-8-sig')
    sm = pd.concat(allrows, ignore_index=True)
    lo, hi = zip(*[wilson(p, P) for p in sm.p])
    sm['p_wilson_lo'], sm['p_wilson_hi'] = lo, hi
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(at_top).to_csv(os.path.join(out_dir, 'alpha_at_top.csv'), index=False, encoding='utf-8-sig')
    show = ['input', 'config', 'metric', 'role', 'auc', 'seed_min', 'seed_max', 'null_mean', 'null_q95', 'p',
            'p_wilson_lo', 'p_wilson_hi', 'p_lower', 'alpha_at_top']
    log('\n[2016年テスト・全体 AUC]\n' + sm[sm.metric == 'ALL_2016'][show].round(4).to_string(index=False))
    log('\n[すべての指標]\n' + sm[show].round(4).to_string(index=False))
    log('\n[alpha の位置(観測)]\n' + pd.DataFrame(at_top).to_string(index=False))
    te16 = folds[0][1]
    pairs = [((a, st), ('NP', st)) for a in ('NP_apc5', 'NP_apc1') for st in JUDGE_SETS]
    dd = boot_diffs(scores, y[te16], muni[te16], pairs, n_boot, np.random.default_rng([PERM_BASE, 10 ** 6]))
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap_2016.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[2016年テストの差(テストの市町村単位のクラスターブートストラップ {n_boot} 回、記述)]\n' + dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part != 'main' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A032({args.part})  並列数 {N_JOBS}  設定は plan_queue.md の Q-048')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
