"""
A063(AEXP-063): NP を「乾燥が3日続いたイベントの後の日」と「3日以内に次の上昇が来たイベントの後の日」に分ける(Q-079)。

段階39 の NP(雨の直後の減少。雨の日 = Δθ > 0 の連続、その後1〜3日の Δθ、次の雨の日で打ち切り)のイベントを
  長い(L): イベントの終わり te の後 te+1〜te+3(窓の中)に Δθ > 0 の日が無い
  短い(S): te+1〜te+3 に Δθ > 0 の日がある(次の上昇で NP の日が1〜2日で打ち切られる)
に分け、NP の日を片方だけ残した2入力(ほかの日は0、長さ59)を作る。NP_L + NP_S = NP。
  NP_L    長いイベントの後の日だけ(主)
  NP_S    短いイベントの後の日だけ(主)
  NP_L12  長いイベントの後の1・2日目だけ(参考。NP_S と同じく j = 1・2 だけにそろえる)
prep: ラベルを使わずに、マスクの大きさと A059 の drydown のマスク(降水で決めたイベント)との重なりを記述する。
評価: 段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(A039 の run_config、重みなし)、
120件、make_splits(y, muniCd, 5, 20, 0)、カーネルの乱数0〜9、置換は市町村×年の中で default_rng([79, i]) 1000回(3設定で同じ)。
差は市町村単位のクラスターブートストラップ2000回(NP は段階39 の保存スコア、乱数0〜9)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A063/run_A063.py --part prep    (入力の作成と重なりの記述、ラベルは見ない)
  venv_rocket/Scripts/python auto/stages/A063/run_A063.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A063/run_A063.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A063/(試運転は trial/)、入力は rocket/auto/data/A063/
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
D59 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A059')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063')
K = 3
CONFIGS = {'NP_L': '主', 'NP_S': '主', 'NP_L12': '参考'}
NAMES = {'NP_L': 'NP のうち乾燥が3日続いたイベントの後の日', 'NP_S': 'NP のうち3日以内に次の上昇が来たイベントの後の日',
         'NP_L12': '参考: NP_L の1・2日目だけ'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


def classify(log):
    """段階39 の日の表に、イベントの長い/短いを付ける。"""
    D, E, NP, RISE, meta = s39.day_table(log)
    TH, m38 = s38.load_cases()
    th, ok = s38.theta_ext(TH, m38)
    pre = th[:, 1:4] - th[:, 0:3]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), np.diff(th[:, 3:], axis=1)], axis=1)   # t = −2 … 59
    rain_ext = dext > 0
    I = meta.reset_index(drop=True)
    key = {(f, y): i for i, (f, y) in enumerate(zip(I.field_id, I.year))}
    kinds, trunc = [], []
    for _, ev in E.iterrows():
        i = key[(ev.field_id, ev.year)]
        te = int(ev.t_end)
        follow = [t for t in range(te + 1, te + K + 1) if t <= 59]
        short = any(rain_ext[i, t + 2] for t in follow)
        kinds.append('S' if short else 'L')
        trunc.append((not short) and len(follow) < K)
    E = E.assign(kind=kinds, truncated=trunc)
    D = D.assign(kind=E.kind.values[D.ev.values])
    return D, E, NP, meta, th


def build(D, n):
    X = {}
    for nm, sel in [('NP_L', D.kind == 'L'), ('NP_S', D.kind == 'S'), ('NP_L12', (D.kind == 'L') & (D.j <= 2))]:
        g = D[sel]
        A = np.zeros((n, 59))
        A[g.i.values, g.t.values - 1] = g.d.values
        X[nm] = A
    return X


def part_prep(log, out_dir):
    log('\n==== 入力の作成と重なりの記述(ラベルは見ない) ====')
    D, E, NP, meta, th = classify(log)
    n = len(meta)
    if n != 120:
        raise SystemExit('件数が120でない。止めて報告する')
    X = build(D, n)
    ok_sum = np.array_equal(X['NP_L'] + X['NP_S'], NP)
    log(f'  確認 NP_L + NP_S = NP: {ok_sum}')
    assert ok_sum
    log(f'  NP のイベント {len(E)} 個: 長い L {int((E.kind == "L").sum())}(うち窓の終わりで打ち切り {int(E.truncated.sum())})、'
        f'短い S {int((E.kind == "S").sum())}')
    rows = []
    for k in ['L', 'S']:
        g = D[D.kind == k]
        rows.append({'kind': k, 'n_days': len(g), 'days_j1': int((g.j == 1).sum()), 'days_j2': int((g.j == 2).sum()),
                     'days_j3': int((g.j == 3).sum()), 'mean_d': g.d.mean(), 'median_d': g.d.median(),
                     'mean_rise': g.drop_duplicates('ev').r.mean(),
                     'frac_d_zero': float((g.d == 0).mean())})
    kd = pd.DataFrame(rows)
    log('  [NP の日の内訳]\n' + kd.round(4).to_string(index=False))
    per = pd.DataFrame({nm: (v != 0).sum(1) for nm, v in X.items()})
    per['NP'] = (NP != 0).sum(1)
    log('  [件ごとの0でない日の数] 平均 / 最小 / 0の件\n' + pd.DataFrame(
        {'mean': per.mean(), 'min': per.min(), 'n_zero_cases': (per == 0).sum()}).round(2).to_string())
    # A059 の drydown のマスクとの重なり
    EV = pd.read_csv(os.path.join(D59, 'events.csv'), encoding='utf-8-sig')
    m59 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig')
    assert np.array_equal(m59.field_id.values, meta.field_id.values)
    M_dd = np.zeros((n, 59), bool)                       # 採用した drydown の k = 1〜3 の日(t = p+1〜p+3)
    for _, e in EV.iterrows():
        for t in range(int(e.p) + 1, int(e.p) + 4):
            if 1 <= t <= 59:
                M_dd[int(e.i), t - 1] = True
    M = {'NP': np.zeros((n, 59), bool)}
    M['NP'][D.i.values, D.t.values - 1] = True
    for k in ['L', 'S']:
        g = D[D.kind == k]
        M[k] = np.zeros((n, 59), bool)
        M[k][g.i.values, g.t.values - 1] = True
    ov = []
    for k, mk in M.items():
        inter = (mk & M_dd).sum()
        ov.append({'mask': k, 'n_days': int(mk.sum()), 'n_dd_days': int(M_dd.sum()), 'overlap': int(inter),
                   'frac_of_mask_in_dd': inter / mk.sum(), 'frac_of_dd_in_mask': inter / M_dd.sum(),
                   'jaccard': inter / (mk | M_dd).sum()})
    ovd = pd.DataFrame(ov)
    log('  [A059 の採用 drydown の日(k = 1〜3)との重なり]\n' + ovd.round(3).to_string(index=False))
    os.makedirs(NEW_DATA, exist_ok=True)
    for nm, v in X.items():
        np.save(os.path.join(NEW_DATA, f'{nm}_X.npy'), v[:, None, :])
    D.to_csv(os.path.join(NEW_DATA, 'post_days_kind.csv'), index=False, encoding='utf-8-sig')
    E.to_csv(os.path.join(NEW_DATA, 'events_kind.csv'), index=False, encoding='utf-8-sig')
    kd.to_csv(os.path.join(out_dir, 'day_kinds.csv'), index=False, encoding='utf-8-sig')
    ovd.to_csv(os.path.join(out_dir, 'overlap_A059.csv'), index=False, encoding='utf-8-sig')
    per.to_csv(os.path.join(out_dir, 'nonzero_per_case.csv'), index=False, encoding='utf-8-sig')


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    Xs = {nm: np.load(os.path.join(NEW_DATA, f'{nm}_X.npy')) for nm in CONFIGS}
    NP = np.load(os.path.join(D39, 'NP_X.npy'))
    assert np.array_equal(Xs['NP_L'] + Xs['NP_S'], NP)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([79, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    res, rows = {'NP': a39.load_ref(seeds)}, []
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    for cn, role in CONFIGS.items():
        X = Xs[cn]
        log(f'\n[{cn}]({role}、0でない値の割合 {np.mean(X != 0):.3f})')
        res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        per = pd.DataFrame(res[cn]['seed'])
        a = per.all_auc.mean()
        null = res[cn]['null']
        p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
        rows.append({'config': cn, 'role': role, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P, 'auc': a,
                     'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(), 'null_mean': np.nanmean(null[:, 1]),
                     'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                     'p_lt_005': p < 0.05, 'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean(),
                     'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()})
        r = rows[-1]
        log(f'  {cn}: AUC {a:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})、帰無の平均 {r["null_mean"]:.4f}・95%点 '
            f'{r["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、bacc {r["bacc"]:.4f}、alpha 上限 '
            f'{r["alpha_at_max"]:.2f}、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}(記述)')
    a_np = np.mean([x['all_auc'] for x in res['NP']['seed']])
    log(f'\n  NP(段階39 の保存値、乱数 {seeds[0]}〜{seeds[-1]}): AUC {a_np:.4f}')
    pairs = [('NP_L', 'NP_S'), ('NP_L', 'NP'), ('NP_S', 'NP'), ('NP_L12', 'NP_S')]
    dd, _ = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    S = {k: res[k]['S'].mean(axis=(0, 1)) for k in ['NP', 'NP_L', 'NP_S', 'NP_L12']}
    cr = pd.DataFrame(S).corr()
    log('  OOF スコア(乱数・繰り返しの平均)の相関(記述)\n' + cr.round(3).to_string())
    pd.concat([pd.DataFrame(res[cn]['seed']) for cn in CONFIGS]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    cr.to_csv(os.path.join(out_dir, 'score_corr.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A063({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-079')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
