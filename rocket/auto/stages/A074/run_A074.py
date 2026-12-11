"""
A074(AEXP-074): NP_S の窓の消去(Q-088、探索(事後))。

A063 の NP_S(3日以内に次の上昇が来た短いイベントの後の減少だけ、長さ59、列 c = 開花後 t = c + 1 日目)の
段階40 の窓 W1 = 1〜14・W2 = 15〜34・W3 = 35〜59 の中をそれぞれ0にした B_W1・B_W2・B_W3 を、A063 と同じ
MiniRocket(run_A039.run_config)・カーネルの乱数0〜9・分割 make_splits(y, muniCd, 5, 20, 0) で評価する。
置換は新しい default_rng([88, i]) 1000回(市町村×年の中、3設定で同じ)。相手の NPS_full は置換なしで計算し直し、
A063 の 0.6699 と一致することを確かめる。差 B_Wi − NPS_full は市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A074/run_A074.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A074/run_A074.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A074/(試運転は trial/)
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
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A074')
SPLIT_SEED0 = 0
WIN = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}
CONFIGS = [f'B_{w}' for w in WIN]
A063_AUC = 0.6699
NAMES = {'NPS_full': 'A063 の NP_S(窓の操作なし)',
         **{f'B_{w}': f'NP_S、{w}(t = {a}〜{b})の中を0' for w, (a, b) in WIN.items()}}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


def summarize(cn, res, meta, sp, seeds, P, same, between):
    per = pd.DataFrame(res['seed'])
    a = per.all_auc.mean()
    null = res['null']
    p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    C, Nn = s27.pair_sums(res['S'], meta, sp)
    return {'config': cn, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'split_seed0': SPLIT_SEED0, 'n_perm': P,
            'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
            'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
            'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'bacc': per.all_bacc.mean(),
            'alpha_at_max': per.alpha_at_max.mean(),
            'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}


def part_eval(log, out_dir, seeds, P, n_boot, check_full):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    NPS = np.load(os.path.join(D63, 'NP_S_X.npy'))[:, 0, :]
    assert NPS.shape == (120, 59)
    Xs = {'NPS_full': NPS[:, None, :]}
    desc = []
    for w, (a, b) in WIN.items():
        Xb = NPS.copy()
        Xb[:, a - 1:b] = 0.0
        Xs[f'B_{w}'] = Xb[:, None, :]
        nz_in = (NPS[:, a - 1:b] != 0).sum(1)
        all0 = int(((Xb != 0).sum(1) == 0).sum())
        desc.append({'window': w, 't_from': a, 't_to': b, 'nz_days_in_window_mean': nz_in.mean(),
                     'nz_days_in_window_mean_y1': nz_in[y == 1].mean(), 'nz_days_in_window_mean_y0': nz_in[y == 0].mean(),
                     'share_of_nz_days': nz_in.sum() / (NPS != 0).sum(), 'n_cases_all_zero_after_erase': all0})
        log(f'  {w}(t = {a}〜{b}): 窓の中の0でない日 平均 {nz_in.mean():.2f}(多収 {nz_in[y == 1].mean():.2f}・低収 '
            f'{nz_in[y == 0].mean():.2f})、全体に占める割合 {desc[-1]["share_of_nz_days"]:.3f}、消すと全部0の件 {all0}')
    log(f'  参考 元の NP_S で全部0の件 {int(((NPS != 0).sum(1) == 0).sum())}')
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'主 120件(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([88, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    res, rows = {}, []
    log('\n[NPS_full](相手、置換なし、A063 と同じ乱数・分割)')
    res['NPS_full'] = a39.run_config('NPS_full', Xs['NPS_full'], meta, sp, seeds, PI[:0], np.ones(len(y)), log, out_dir)
    a_full = np.mean([x['all_auc'] for x in res['NPS_full']['seed']])
    C, Nn = s27.pair_sums(res['NPS_full']['S'], meta, sp)
    log(f'  NPS_full: AUC {a_full:.4f}、W {(C * same).sum() / (Nn * same).sum():.4f}・B '
        f'{(C * between).sum() / (Nn * between).sum():.4f}')
    if check_full:
        ok = abs(a_full - A063_AUC) < 0.0005
        log(f'  確認 A063 の NP_S(0.6699)と一致: {ok}(差 {a_full - A063_AUC:+.5f})')
        if not ok:
            raise SystemExit('A063 の NP_S と一致しない。止めて報告する')
    for cn in CONFIGS:
        log(f'\n[{cn}]({NAMES[cn]}、0でない値の割合 {np.mean(Xs[cn] != 0):.3f})')
        res[cn] = a39.run_config(cn, Xs[cn], meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        rows.append(summarize(cn, res[cn], meta, sp, seeds, P, same, between))
        r = rows[-1]
        log(f'  {cn}: AUC {r["auc"]:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})、帰無の平均 {r["null_mean"]:.4f}・95%点 '
            f'{r["auc_null_q95"]:.4f}、p {r["p"]:.4f} [Wilson {r["wilson_lo"]:.4f}, {r["wilson_hi"]:.4f}]、bacc {r["bacc"]:.4f}、'
            f'alpha 上限 {r["alpha_at_max"]:.2f}、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}(記述)')
    pairs = [(cn, 'NPS_full') for cn in CONFIGS]
    dd, _ = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    pd.concat([pd.DataFrame(res[cn]['seed']) for cn in ['NPS_full'] + CONFIGS]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.insert(1, 'auc_full', a_full)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(desc).to_csv(os.path.join(out_dir, 'window_nonzero.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    below = [r.comparison for r in dd.itertuples() if r.boot_q975 < 0]
    log(f'\n[読み方の基準] 区間が0より下の比較: {below if below else "なし"}')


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
    log(f'A074({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-088(探索(事後))')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100, check_full=False)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000, check_full=True)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
