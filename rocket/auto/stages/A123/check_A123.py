"""
A123(AEXP-123): 依頼「精度を追う」以降の46行のまとめの更新と、単独の最高値の選択込みの補正 p(Q-144、計算なし・新しい学習 / 置換なし)。

  1. A119 の TABLE(試した数 1〜41)に 42〜46(A120〜A122)の5行を足し、各段階の summary.csv と diff_bootstrap.csv で照合する
  2. 保存済みの帰無分布(null_*.npy)から p を計算し直して帰無の AUC の列を確かめる。NP との Spearman(ラベルは読まない)
  3. 参考の補正 p を2通り:
       (i)  独立: 各設定の帰無の AUC を独立に1つずつ引いた最大値(A119 と同じ)
       (ii) 部分的に同時: 同じ置換の乱数を使った段階どうしは同じ置換番号 i を一緒に引く。群の間は独立
     置換の p としては数えない
  4. 確認 (c): (ii) の作り方の検算として、A120 の p_maxT_2・A121 の maxT_ref を全置換で厳密に再現する

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A123/check_A123.py
出力: rocket/auto/outputs/A123/(check_log.txt、table.csv、maxT.csv、null_corr_groups.csv)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A123')
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A119'))
import check_A119 as a119  # noqa: E402

LOG = []


def log(s=''):
    print(s)
    LOG.append(str(s))


# 42〜46(A119 の後の5行)。転記した値は report と summary.csv / diff_bootstrap.csv から
NEW_ROWS = [
    (42, 'A120', 'MIL_GBC', 'summary.csv', 'null_MIL_GBC.npy', 0, 'single', dict(auc=0.654, p=0.003, alpha=None, d_fold=0.001, d_pool=0.015, lo=-0.035, hi=0.057, rho=0.727)),
    (43, 'A121', 'CB_NP', 'summary.csv', 'null_CB_NP.npy', 0, 'single', dict(auc=0.576, p=0.165, alpha=0.44, d_fold=-0.076, d_pool=-0.070, lo=-0.174, hi=0.031, rho=0.457)),
    (44, 'A121', 'CB_D', 'summary.csv', 'null_CB_D.npy', 0, 'single', dict(auc=0.499, p=0.576, alpha=0.97, d_fold=-0.153, d_pool=-0.146, lo=-0.238, hi=-0.060, rho=None)),
    (45, 'A122', 'SC_NP', 'summary.csv', 'null_SC_NP.npy', 0, 'single', dict(auc=0.577, p=0.095, alpha=None, d_fold=-0.075, d_pool=-0.079, lo=-0.152, hi=0.006, rho=0.334)),
    (46, 'A122', 'SC_D', 'summary.csv', 'null_SC_D.npy', 0, 'single', dict(auc=0.514, p=0.364, alpha=None, d_fold=-0.139, d_pool=-0.148, lo=-0.263, hi=-0.052, rho=None)),
]
TABLE = a119.TABLE + NEW_ROWS
# 置換の乱数の群(各段階のスクリプトの default_rng / perm_sets を grep して確かめた。Q-144 のメモ)
PERM_GROUP = {'A091': 'g0', 'A101': 'g0', 'A106': 'g0',     # 段階13 の perm_sets default_rng([0, i])
              'A093': 'g115', 'A121': 'g115',               # default_rng([115, i])
              'A108': 'g129', 'A120': 'g129'}               # default_rng([129, i])
N_MC = 100_000
M = a119.M


def load_null_raw(stage, fname, j):
    a = np.load(os.path.join(AO, stage, fname))
    return a if a.ndim == 1 else a[:, j]


def main():
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    np_ref = a39.load_ref(list(range(10)))['S']
    np_mean0 = np_ref.reshape(-1, np_ref.shape[-1]).mean(axis=0)
    S40 = np.load(os.path.join(AO, 'A113', 'scores_NP_sp40.npy'))
    np_mean40 = S40.reshape(-1, S40.shape[-1]).mean(axis=0)

    counts = {'ok': 0, 'round': 0, 'NG': 0, 'skip': 0}
    counts_new = {'ok': 0, 'round': 0, 'NG': 0, 'skip': 0}
    rows, nulls_raw, n_perm_ok = [], {}, True
    for n_try, stage, cfg, sfile, nfile, split, kind, v in TABLE:
        sm = pd.read_csv(os.path.join(AO, stage, sfile), encoding='utf-8-sig')
        r = sm[sm.config == cfg].iloc[0]
        pcol = 'p_auc' if 'p_auc' in sm.columns else 'p'
        dd = pd.read_csv(os.path.join(AO, stage, 'diff_bootstrap.csv'), encoding='utf-8-sig')
        q = dd[dd.comparison == f'{cfg} {M} NP'].iloc[0]
        alpha = r['alpha_at_max'] if 'alpha_at_max' in r.index and pd.notna(r['alpha_at_max']) else np.nan
        got = dict(auc=r['auc'], p=r[pcol], alpha=alpha, d_fold=q['point_fold_mean'], d_pool=q['point_pooled_pairs'],
                   lo=q['boot_q025'], hi=q['boot_q975'])
        rho_c = np.nan
        ref = np_mean0 if split == 0 else (np_mean40 if split == 40 else None)
        f = os.path.join(AO, stage, f'scores_{cfg}.npy' if split == 0 else f'scores_{cfg}_sp{split}.npy')
        fc = os.path.join(AO, stage, 'score_corr_spearman.csv')
        if ref is not None and os.path.exists(f):
            S = np.load(f)
            S = S.reshape(-1, S.shape[-1]).mean(axis=0)
            rho_c = spearmanr(S, ref).statistic
        elif split == 0 and os.path.exists(fc):
            sc = pd.read_csv(fc, encoding='utf-8-sig')
            if f'{cfg}~NP' in sc.columns:
                rho_c = float(sc[f'{cfg}~NP'].iloc[0])
        got['rho'] = rho_c
        res = {}
        for k in ['auc', 'p', 'alpha', 'd_fold', 'd_pool', 'lo', 'hi']:
            if v[k] is None:
                res[k] = 'skip'
            elif isinstance(got[k], float) and np.isnan(got[k]):
                res[k] = 'NG'
            else:
                res[k] = a119.cmp(float(got[k]), v[k], tol=0.005 if k == 'alpha' else 0.0005)
        if v['rho'] is None:
            res['rho'] = 'skip'
        elif np.isnan(rho_c):
            res['rho'] = 'NG'
        else:
            res['rho'] = 'ok' if abs(rho_c - v['rho']) <= 0.002 else 'NG'
        ndim, nb = a119.null_auc(stage, nfile, float(got['auc']), float(got['p']))
        res['null'] = 'ok' if nb is not None else 'NG'
        n_null_raw = None
        if nb is not None:
            raw = load_null_raw(stage, nfile, nb[0])
            nulls_raw[(n_try, stage, cfg)] = raw
            n_null_raw = len(raw)
            if 'n_perm' in r.index and pd.notna(r['n_perm']) and int(r['n_perm']) != len(raw):
                n_perm_ok = False
                log(f'  !! 帰無の長さ {len(raw)} と n_perm {int(r["n_perm"])} が違う: {stage} {cfg}')
        for k, s in res.items():
            counts[s] += 1
            if n_try >= 42:
                counts_new[s] += 1
        rows.append({'n_try': n_try, 'stage': stage, 'config': cfg, 'split': split, 'kind': kind,
                     **{f'got_{k}': got[k] for k in got}, **{f'tab_{k}': v[k] for k in v},
                     **{f'chk_{k}': res[k] for k in res}, 'null_col': None if nb is None else nb[0],
                     'n_null': n_null_raw, 'n_nan_null': None if nb is None else int(np.isnan(raw).sum()),
                     'perm_group': PERM_GROUP.get(stage, stage), 'half_width': (got['hi'] - got['lo']) / 2})
        log(f'{n_try:2d} {stage} {cfg:7s} ' + ' '.join(f'{k}={res[k]}' for k in res)
            + f'  | rho計算 {rho_c:.3f}  半幅 {(got["hi"] - got["lo"]) / 2:.3f}  null列 {None if nb is None else nb[0]}'
            + f'  n_null {n_null_raw}')
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT, 'table.csv'), index=False, encoding='utf-8-sig')
    log(f'\n照合の数(全46行): {counts}')
    log(f'照合の数(新しい5行): {counts_new}')
    log(f'確認 (d) 帰無の長さ = n_perm: {"ok" if n_perm_ok else "NG"}')

    # 確認 (b): A119 の41行が A119 の table.csv と一致
    old = pd.read_csv(os.path.join(AO, 'A119', 'table.csv'), encoding='utf-8-sig')
    cols = ['got_auc', 'got_p', 'got_d_fold', 'got_d_pool', 'got_lo', 'got_hi', 'got_rho', 'got_alpha']
    mine = tb[tb.n_try <= 41].reset_index(drop=True)
    okb = (len(old) == len(mine)) and all(
        np.allclose(old[c].astype(float).values, mine[c].astype(float).values, equal_nan=True, atol=1e-12) for c in cols)
    log(f'確認 (b) A119 の41行の再現: {"ok" if okb else "NG"}')

    # 確認 (c): 同じ置換の2設定の同時の最大値を全置換で厳密に
    def exact_pair(k1, k2, obs):
        a, b = nulls_raw[k1], nulls_raw[k2]
        L = min(len(a), len(b))
        mx = np.fmax(a[:L], b[:L])
        return (int(np.sum(mx >= obs)) + 1) / (L + 1), float(np.corrcoef(a[:L], b[:L])[0, 1])
    k_gb = [k for k in nulls_raw if k[1] == 'A108' and k[2] == 'MIL_GB'][0]
    k_gbc = [k for k in nulls_raw if k[1] == 'A120'][0]
    k_mt = [k for k in nulls_raw if k[1] == 'A093' and k[2] == 'MT_NP'][0]
    k_cb = [k for k in nulls_raw if k[1] == 'A121' and k[2] == 'CB_NP'][0]
    a120 = pd.read_csv(os.path.join(AO, 'A120', 'summary.csv'), encoding='utf-8-sig').iloc[0]
    a121 = pd.read_csv(os.path.join(AO, 'A121', 'maxT_ref.csv'), encoding='utf-8-sig').iloc[0]
    auc_of = {(int(a), b, c): float(x) for a, b, c, x in zip(tb.n_try, tb.stage, tb.config, tb.got_auc)}
    p1, c1 = exact_pair(k_gb, k_gbc, auc_of[k_gbc])
    p2, _ = exact_pair(k_mt, k_cb, auc_of[k_cb])
    p3, c3 = exact_pair(k_mt, k_cb, auc_of[k_mt])
    okc = (abs(p1 - a120.p_maxT_2) < 1e-9 and abs(p2 - a121.CB_NP) < 1e-9 and abs(p3 - a121.MT_NP) < 1e-9)
    log(f'確認 (c) MIL_GBC {p1:.6f}(A120 {a120.p_maxT_2:.6f}、帰無の相関 {c1:.3f})、CB_NP {p2:.6f}(A121 {a121.CB_NP:.6f})、'
        f'MT_NP {p3:.6f}(A121 {a121.MT_NP:.6f}、相関 {c3:.3f}) → {"ok" if okc else "NG"}')

    # 記述: 群の中・群の間の帰無の AUC の相関(同じ置換なら正の相関が出やすい。ラベルは読まない)
    s39_null = np.load(os.path.join(ROCKET_DIR, 'outputs', 'stage39', 'null_NP.npy'))
    s39_np = s39_null if s39_null.ndim == 1 else s39_null[:, 1]
    cr = []
    singles = tb[tb.kind == 'single']
    keys_s = [(int(a), b, c) for a, b, c in zip(singles.n_try, singles.stage, singles.config)]
    for i, k1 in enumerate(keys_s):
        for k2 in keys_s[i + 1:]:
            a, b = nulls_raw[k1], nulls_raw[k2]
            L = min(len(a), len(b))
            m = ~(np.isnan(a[:L]) | np.isnan(b[:L]))
            same = PERM_GROUP.get(k1[1], k1[1]) == PERM_GROUP.get(k2[1], k2[1])
            cr.append({'a': f'{k1[1]}:{k1[2]}', 'b': f'{k2[1]}:{k2[2]}', 'same_group': same,
                       'same_stage': k1[1] == k2[1], 'L': L, 'r': float(np.corrcoef(a[:L][m], b[:L][m])[0, 1])})
        if PERM_GROUP.get(k1[1]) == 'g0':
            a = nulls_raw[k1]
            L = min(len(a), len(s39_np))
            cr.append({'a': f'{k1[1]}:{k1[2]}', 'b': 'stage39:NP', 'same_group': True, 'same_stage': False, 'L': L,
                       'r': float(np.corrcoef(a[:L], s39_np[:L])[0, 1])})
    cr = pd.DataFrame(cr)
    cr.to_csv(os.path.join(OUT, 'null_corr_groups.csv'), index=False, encoding='utf-8-sig')
    for lab, sub in [('同じ段階', cr[cr.same_stage]), ('別の段階・同じ群', cr[cr.same_group & ~cr.same_stage]),
                     ('別の群', cr[~cr.same_group])]:
        log(f'  [記述] 帰無の AUC の相関 {lab}: {len(sub)} 組、中央値 {sub.r.median():+.3f}、'
            f'範囲 [{sub.r.min():+.3f}, {sub.r.max():+.3f}]')
    log(cr[cr.same_group & ~cr.same_stage].round(3).to_string(index=False))

    # 数え上げ(記述)
    def tally(sub, name):
        a = int((sub.got_lo > 0).sum())
        b = int((sub.got_hi < 0).sum())
        log(f'{name}({len(sub)}行): 区間が0より上 {a}・0を含む {len(sub) - a - b}・0より下 {b}')
    new_single = tb[(tb.kind == 'single') & (tb.n_try >= 15)]
    all_single = tb[tb.kind == 'single']
    tally(new_single, 'S1 A099 以降の新しい単独の設定(15〜46)')
    tally(all_single, 'S2 依頼以降の単独の設定(1〜46)')
    tally(tb[(tb.kind == 'single') & (tb.n_try >= 42)], '新しい5行')
    s = all_single[all_single.got_p < 0.05]
    log(f'p < 0.05 の単独の設定: {len(s)} 個 / {len(all_single)}  ' + ', '.join(f'{c}({a:.3f})' for c, a in zip(s.config, s.got_auc)))

    # 参考の補正 p
    sets = [('S1 新しい単独の設定(15〜46)', new_single),
            ('S2 依頼以降の単独の設定(1〜46)', all_single),
            ('S3 S2 + ENS3(参考)', tb[tb.kind.isin(['single', 'ens'])])]
    mt_rows = []
    for method in ['independent', 'partial_joint']:
        rng = np.random.default_rng(144)
        for name, sub in sets:
            keys = [(int(a), b, c) for a, b, c in zip(sub.n_try, sub.stage, sub.config)]
            obs_best = float(sub.got_auc.max())
            best_cfg = sub.config.iloc[int(np.argmax(sub.got_auc.values))]
            mx = np.full(N_MC, -np.inf)
            if method == 'independent':
                for k in keys:
                    c = nulls_raw[k]
                    c = c[~np.isnan(c)]
                    mx = np.maximum(mx, c[rng.integers(0, len(c), N_MC)])
            else:
                groups = {}
                for k in keys:
                    groups.setdefault(PERM_GROUP.get(k[1], k[1]), []).append(k)
                for gname, ks in groups.items():
                    L = min(len(nulls_raw[k]) for k in ks)
                    idx = rng.integers(0, L, N_MC)
                    for k in ks:
                        mx = np.fmax(mx, nulls_raw[k][idx])
            p_corr = (1 + np.sum(mx >= obs_best - 1e-12)) / (N_MC + 1)
            q95 = float(np.quantile(mx, 0.95))
            ng = len(set(PERM_GROUP.get(k[1], k[1]) for k in keys))
            log(f'[{method}] {name}: 設定 {len(keys)} 個(群 {ng})、最高 {best_cfg} {obs_best:.4f}、'
                f'最大値の帰無の95%点 {q95:.4f}、補正 p {p_corr:.4f}')
            top = sub.sort_values('got_auc', ascending=False).head(6)
            for c, a in zip(top.config, top.got_auc):
                pc = (1 + np.sum(mx >= a - 1e-12)) / (N_MC + 1)
                log(f'    {c:7s} AUC {a:.4f}  max の分布での割合 {pc:.4f}')
                mt_rows.append({'method': method, 'set': name, 'n_settings': len(keys), 'n_groups': ng, 'config': c,
                                'auc': a, 'maxnull_q95': q95, 'p_corr_single_step': pc})
    pd.DataFrame(mt_rows).to_csv(os.path.join(OUT, 'maxT.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(OUT, 'check_log.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
