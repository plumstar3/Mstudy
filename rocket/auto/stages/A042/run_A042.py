"""
A042(AEXP-042): NP を感度分析のラベル label_muniyear(上下1/3)で学習・評価する(Q-061、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち label_muniyear が付く75件に絞り、
  NP_lm  段階39 の NP(主)
  D_lm   段階41 の D_full(参考、段階23 の再確認)
を段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)で評価する。
分類器は A039 の核の形の解き方を重み1で使う(sklearn と照合)。分割は make_splits(y75, muniCd75, 5, 20, 0)、
置換は75件の中で市町村×年の中の並べ替え default_rng([42, i])。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A042/run_A042.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A042/run_A042.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A042/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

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
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A042')
CONFIGS = {'NP_lm': '主', 'D_lm': '参考'}


def load_data(log):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    same_order = (np.array_equal(meta.field_id.values, m41.field_id.values)
                  and np.array_equal(meta.year.values, m41.year.values))
    lab = pd.read_csv(a39.LABELED, encoding='utf-8-sig', dtype={'muniCd': str})[['field_id', 'year', 'label_muniyear']]
    j = meta.merge(lab, on=['field_id', 'year'], how='left', suffixes=('', '_csv'))
    same_label = (j.label_muniyear.fillna(-1) == j.label_muniyear_csv.fillna(-1)).all()
    sel = j.label_muniyear_csv.notna().values
    m = meta[sel].reset_index(drop=True)
    agree = bool((j.label_muniyear_csv[sel].values == m.y.values).all())
    log(f'  確認1 段階39・41 の meta の順が同じ {same_order}、meta の label_muniyear が CSV と同じ {same_label}、'
        f'75件のラベルが主ラベル y と同じ {agree}')
    log(f'  対象 {len(m)} 件(多収 {int(m.y.sum())} / 低収 {int((1 - m.y).sum())})・{m.muniyear.nunique()} 集団・'
        f'{m.muniCd.nunique()} 市町村')
    if not (same_order and same_label and agree and len(m) == 75 and int(m.y.sum()) == 37):
        raise SystemExit('件・ラベル・順が想定と違う。止めて報告する')
    Xs = {'NP_lm': np.load(os.path.join(D39, 'NP_X.npy'))[sel],
          'D_lm': np.load(os.path.join(D41, 'D_full_X.npy'))[sel]}
    return m, Xs


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta, Xs = load_data(log)
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, 'label_muniyear 75件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([42, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認2 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    res, rows = {}, []
    for cn, role in CONFIGS.items():
        X = Xs[cn]
        log(f'\n[{cn}]({role}、形 {X.shape})')
        res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        per = pd.DataFrame(res[cn]['seed'])
        a = per.all_auc.mean()
        null = res[cn]['null']
        p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
        b = per.all_bacc.mean()
        p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
        p_low = (int(np.sum(null[:, 1] <= a)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'config': cn, 'role': role, 'n': len(y), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
                     'p_lower': p_low, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'bacc': b, 'bacc_null_q95': np.nanquantile(null[:, 0], .95), 'p_bacc': p_b,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
        log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 '
            f'{np.nanmean(null[:, 1]):.4f}・95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、'
            f'bacc {b:.4f}(p {p_b:.4f})、alpha 上限 {per.alpha_at_max.mean():.2f}')
    dd, _ = s39.diffs(res, [('NP_lm', 'D_lm')], meta, sp, n_boot, 'label_muniyear 75件')
    # 地域内 W / 地域間 B(同じ年・違う市町村)のペアの合算 AUC(記述)
    my = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    same = my[:, None] == my[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    Cw, Cb, Nw, Nb = {}, {}, None, None
    for cn in CONFIGS:
        C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
        Nw = Nn * same if Nw is None else Nw
        Nb = Nn * between if Nb is None else Nb
        Cw[cn], Cb[cn] = C * same, C * between
    bootW, pooledW = s27.boot_diff(Cw, Nw, meta, n_boot)
    _, pooledB = s27.boot_diff(Cb, Nb, meta, 1)
    dW = bootW['NP_lm'] - bootW['D_lm']
    dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': 'NP_lm − D_lm',
                                       'point_pooled_pairs': pooledW['NP_lm'] - pooledW['D_lm'],
                                       'boot_q025': dW.quantile(.025), 'boot_q975': dW.quantile(.975),
                                       'boot_frac_pos': (dW > 0).mean(), 'n_boot': n_boot}])], ignore_index=True)
    log('  地域内 W のペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    log('  地域間 B のペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledB.items()))
    for k, v in pooledW.items():
        rows[[r['config'] for r in rows].index(k)]['W_pooled'] = v
    for k, v in pooledB.items():
        rows[[r['config'] for r in rows].index(k)]['B_pooled'] = v
    cor = np.nanmean([np.corrcoef(res['NP_lm']['S'][si, rr], res['D_lm']['S'][si, rr])[0, 1]
                      for si in range(len(seeds)) for rr in range(s6.N_REPEATS)])
    log(f'  OOF スコアの Pearson 相関 NP_lm~D_lm(記述): {cor:.3f}')
    ps = pd.concat([pd.DataFrame(res[cn]['seed']) for cn in res])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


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
    log(f'A042({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-061')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
