"""
A007(AEXP-007): 2017年規模(34件・7集団)での検出力を、2016年の部分集合で見積もる(Q-012)。

段階41 の入力(保存済み、120件)の D_A_W3 を year = 2016 の79件に絞り、2016年の市町村を
default_rng([11, r]) で並べ替えて累計34件以上になるまで先頭から足した部分集合(r = 0〜19)を作る。
ラベルは120件のときのまま。部分集合ごとに:
  - k は 5, 4, 3, 2 の順に、テスト側が片方のクラスだけの fold が1つも無い最大の k(AEXP-006 と同じ規則、
    AUC を見る前に分割だけで決める)。分割 make_splits(y, muniCd, k, 20, 0)
  - カーネルの乱数 0〜9、分類器は段階41 と同じ
  - 置換は市町村×年の中で200回、乱数 default_rng([12, r, i])
検出力 = p < 0.05 の部分集合の割合。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A007\\run_A007.py --part check   (部分集合と k の確認だけ。AUC は出さない)
  venv_rocket\\Scripts\\python auto\\stages\\A007\\run_A007.py --part trial   (部分集合2つ・乱数2つ・置換20回で所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A007\\run_A007.py --part main    (本番)
出力: rocket/auto/outputs/A007/(試運転は trial/、確認は check/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage42'))
import run_stage42 as s42  # noqa: E402
from src.evaluation import make_splits, permute_within, split_table  # noqa: E402

s41, s38, s6, s13 = s42.s41, s42.s38, s42.s6, s42.s13
D41 = s41.NEW_DATA
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A007')
YEAR = 2016
SUB_BASE = 11
PERM_BASE = 12
N_SUB = 20
MIN_N = 34
K_CANDIDATES = [5, 4, 3, 2]
A006_AUC = 0.536      # AEXP-006(2017年の中だけ、k = 4)の D_A_W3
A002_AUC = 0.648      # AEXP-002(2016年の79件、k = 5)の D_A_W3
CUR = {'r': 0}


def perm_sets_sub(key, meta, P):
    """段階13 の perm_sets と同じ形(市町村×年の中)で、置換の乱数を default_rng([PERM_BASE, r, i]) にしたもの。"""
    assert key != 'year_median'
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    r = CUR['r']
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, r, i])) for i in range(P)]).reshape(P, len(y))
    rows = np.arange(1, P + 1)
    return Ym, Ym, Ym, rows, rows, 'muniyear'


def load_2016(log):
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて報告する')
    assert not (meta.field_id == 515).any()
    idx16 = np.flatnonzero((meta.year == YEAR).to_numpy())
    m16 = meta.iloc[idx16].reset_index(drop=True)
    log(f'  {YEAR}年: {len(m16)} 件(多収 {int(m16.y.sum())})・{m16.muniyear.nunique()} 集団・{m16.muniCd.nunique()} 市町村')
    if len(m16) != 79:
        raise SystemExit('2016年が79件でない。止めて報告する')
    return idx16, m16


def make_subset(m16, r):
    munis = np.sort(m16.muniCd.unique())
    order = np.random.default_rng([SUB_BASE, r]).permutation(munis)
    cnt = m16.muniCd.value_counts()
    chosen, tot = [], 0
    for mc in order:
        chosen.append(mc)
        tot += cnt[mc]
        if tot >= MIN_N:
            break
    return np.flatnonzero(m16.muniCd.isin(chosen).to_numpy())


def choose_k(ms):
    info = []
    for k in K_CANDIDATES:
        if ms.muniCd.nunique() < k:
            continue
        sp = make_splits(ms.y.values, ms.muniCd.values, k, s6.N_REPEATS, 0)
        t = split_table(sp, ms.y.values, ms.muniCd.values)
        n_one = int(((t.n_test_pos == 0) | (t.n_test_neg == 0)).sum())
        info.append(f'k={k}:{n_one}/{len(t)}')
        if n_one == 0:
            return k, sp, ' '.join(info)
    return None, None, ' '.join(info)


def run(log, out_dir, subs, seeds, P):
    s6.N_JOBS = s13.N_JOBS
    idx16, m16 = load_2016(log)
    X16 = np.load(os.path.join(D41, 'D_A_W3_X.npy'))[idx16]
    s13.perm_sets = perm_sets_sub   # s27.run_input が使う置換を差し替える(この実行の中だけ)
    rows, t0 = [], time.time()
    for r in subs:
        sub = make_subset(m16, r)
        ms = m16.iloc[sub].reset_index(drop=True)
        g = ms.groupby('muniyear').y.agg(['size', 'sum'])
        n_both = int(((g['sum'] > 0) & (g['sum'] < g['size'])).sum())
        k, sp, kinfo = choose_k(ms)
        log(f'\n部分集合 r = {r}: {len(ms)} 件(多収 {int(ms.y.sum())})・{ms.muniCd.nunique()} 市町村・'
            f'両クラスがある集団 {n_both}、集団の件数 {g["size"].min()}〜{g["size"].max()}、'
            f'片方のクラスだけの fold {kinfo} → k = {k}')
        row = {'r': r, 'n': len(ms), 'n_pos': int(ms.y.sum()), 'n_muni': ms.muniCd.nunique(),
               'n_group_both': n_both, 'k': k, 'k_info': kinfo,
               'munis': ' '.join(sorted(ms.muniCd.unique()))}
        if k is None or seeds is None:
            rows.append(row)
            continue
        s38.check_splits(ms, sp, log, f'r = {r}、k = {k}')
        nm = f'D_A_W3_r{r:02d}'
        s38.NAMES[nm] = f'D_A_W3、2016年の部分集合 r = {r}'
        CUR['r'] = r
        out = s38.run_mr(nm, X16[sub], ms, sp, seeds, P, log, out_dir)
        sm = {x['metric']: x for x in out['summary']}
        a = sm['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        p = (int(np.sum(null >= a['mean'])) + 1) / (P + 1)
        assert np.isclose(p, a['p'])
        row.update({'auc': a['mean'], 'seed_min': a['seed_min'], 'seed_max': a['seed_max'],
                    'bacc': sm['all_bacc']['mean'], 'null_mean': np.nanmean(null),
                    'auc_null_q95': np.nanquantile(null, .95), 'p': p, 'p_lt_005': p < 0.05,
                    'alpha_at_max': a['alpha_at_max'], 'W': sm['W']['mean'], 'B': sm['B']['mean']})
        rows.append(row)
        log(f'  r = {r}: AUC {a["mean"]:.4f}、95%点 {row["auc_null_q95"]:.4f}、p {p:.4f}、'
            f'alpha 上限 {a["alpha_at_max"]:.2f}  [{time.time() - t0:.0f}s]')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'subsets.csv'), index=False, encoding='utf-8-sig')
    if seeds is None:
        log('\n' + df.drop(columns=['munis']).to_string(index=False))
        return
    ok = df[df.k.notna()]
    n_drop = len(df) - len(ok)
    power = ok.p_lt_005.mean()
    smry = {'n_subsets': len(df), 'n_dropped': n_drop, 'n_used': len(ok), 'n_perm': P,
            'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_mean': ok.n.mean(), 'n_min': ok.n.min(), 'n_max': ok.n.max(),
            'k_counts': ' '.join(f'k={int(kk)}:{c}' for kk, c in ok.k.value_counts().sort_index().items()),
            'power': power, 'n_detected': int(ok.p_lt_005.sum()),
            'auc_mean': ok.auc.mean(), 'auc_sd': ok.auc.std(), 'auc_min': ok.auc.min(), 'auc_max': ok.auc.max(),
            'auc_median': ok.auc.median(), 'share_auc_le_A006': (ok.auc <= A006_AUC).mean(),
            'q95_mean': ok.auc_null_q95.mean(), 'q95_min': ok.auc_null_q95.min(), 'q95_max': ok.auc_null_q95.max(),
            'W_mean': ok.W.mean(), 'B_mean': ok.B.mean(), 'alpha_at_max_mean': ok.alpha_at_max.mean(),
            'A006_auc': A006_AUC, 'A002_auc': A002_AUC}
    pd.DataFrame([smry]).to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[部分集合ごと]\n' + df.drop(columns=['munis', 'k_info']).round(4).to_string(index=False))
    log('\n[まとめ]\n' + pd.Series(smry).to_string())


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
    log(f'A007({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'check':
        run(log, out_dir, list(range(N_SUB)), None, 0)
    elif args.part == 'trial':
        run(log, out_dir, [0, 1], [0, 1], 20)
    else:
        run(log, out_dir, list(range(N_SUB)), list(range(10)), 200)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
