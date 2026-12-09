"""
A064(AEXP-064): NP_S と灌水の切り分け(Q-085、設定・読み方は計算の前に plan_queue.md に記入)。

  (a) ラベルなし: A063 のイベントで、件ごとの S / L イベントの数・NP_S の0でない日の数、
      S イベントの「次の上昇」の日(te+1〜te+3 で最初に Δθ > 0 の日)に降水(当日・前日とも < 1 mm)が無い割合を灌水あり/なしで。
  (b) 記述: A063 の NP_S の保存スコア(乱数0〜9)と段階39 の NP の保存スコアで、灌水あり/なしのペアの合算 AUC(A057 の pair_auc)。
  (c) 主: 灌水なしの102件で NP_S を学習・評価(NP_S_ni)。A057 と同じ分割・置換 default_rng([77, i]) 1000回、
      差 NP_S_ni − NP_ni(A057 の保存スコア)を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A064/run_A064.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A064/run_A064.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A064/(試運転は trial/)
"""
import argparse
import os
import pickle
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
for st in ['A039', 'A048', 'A057', 'A063']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A048 as a48  # noqa: E402
import run_A057 as a57  # noqa: E402
import run_A063 as a63  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D30 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
O63 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063')
O57 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A057')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A064')
NAMES = {'NP_S_ni': '灌水なし102件・NP のうち3日以内に次の上昇が来たイベントの後の日'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)
A063_NP_S = 0.670


def describe_a(log, out_dir, meta, irr):
    """(a) ラベルなしの記述。"""
    E = pd.read_csv(os.path.join(D63, 'events_kind.csv'), encoding='utf-8-sig')
    key = {(f, y): i for i, (f, y) in enumerate(zip(meta.field_id, meta.year))}
    E['i'] = [key[(f, y)] for f, y in zip(E.field_id, E.year)]
    TH, m38 = s38.load_cases()
    th, ok = s38.theta_ext(TH, m38)
    assert np.array_equal(m38.field_id.values, meta.field_id.values) and np.array_equal(m38.year.values, meta.year.values)
    pre = th[:, 1:4] - th[:, 0:3]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), np.diff(th[:, 3:], axis=1)], axis=1)   # t = −2 … 59
    rain_ext = dext > 0
    PR = np.load(os.path.join(D30, 'APCPRA.npy'))          # t = −3〜59
    meta30 = pd.read_csv(os.path.join(D30, 'meta.csv'), encoding='utf-8-sig')
    assert np.array_equal(meta30.field_id.values, meta.field_id.values) and PR.shape[1] == 63

    def norain(i, t):
        return (PR[i, t + 3] < 1.0) and (PR[i, t + 2] < 1.0)

    nxt, nr_next, nr_start = [], [], []
    for _, ev in E.iterrows():
        i, te = int(ev.i), int(ev.t_end)
        nr_start.append(norain(i, int(ev.t_start)))
        if ev.kind == 'S':
            t1 = next(t for t in range(te + 1, te + 4) if t <= 59 and rain_ext[i, t + 2])
            nxt.append(t1)
            nr_next.append(norain(i, t1))
        else:
            nxt.append(-1)
            nr_next.append(np.nan)
    E = E.assign(t_next=nxt, norain_next=nr_next, norain_start=nr_start)
    E['irr'] = irr[E.i.values]
    E.to_csv(os.path.join(out_dir, 'events_irr.csv'), index=False, encoding='utf-8-sig')
    XS = np.load(os.path.join(D63, 'NP_S_X.npy'))[:, 0, :]
    per = pd.DataFrame({'i': np.arange(len(meta)), 'irr': irr,
                        'n_S': np.bincount(E.i[E.kind == 'S'], minlength=len(meta)),
                        'n_L': np.bincount(E.i[E.kind == 'L'], minlength=len(meta)),
                        'S_days': (XS != 0).sum(1), 'S_sum': XS.sum(1)})
    per['frac_S'] = per.n_S / (per.n_S + per.n_L).clip(lower=1)
    rows = []
    for grp, mk in [('灌水あり18件', irr), ('灌水なし102件', ~irr)]:
        g, e = per[mk], E[np.isin(E.i, np.flatnonzero(mk))]
        es = e[e.kind == 'S']
        rows.append({'group': grp, 'n': int(mk.sum()), 'n_S_mean': g.n_S.mean(), 'n_S_median': g.n_S.median(),
                     'n_L_mean': g.n_L.mean(), 'frac_S_mean': g.frac_S.mean(), 'S_days_mean': g.S_days.mean(),
                     'S_sum_mean': g.S_sum.mean(), 'n_S_events': len(es),
                     'frac_S_next_rise_norain': es.norain_next.mean(),
                     'frac_all_events_start_norain': e.norain_start.mean(),
                     'frac_S_events_start_norain': es.norain_start.mean(),
                     'frac_L_events_start_norain': e[e.kind == 'L'].norain_start.mean()})
    da = pd.DataFrame(rows)
    da.to_csv(os.path.join(out_dir, 'describe_a.csv'), index=False, encoding='utf-8-sig')
    per.to_csv(os.path.join(out_dir, 'per_case_S.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述 a] 件ごとの S / L イベントと「次の上昇」の日の降水(当日・前日とも < 1 mm を降水なし)\n'
        + da.round(4).T.to_string())
    # 灌水ありを含む集団の中での比較
    gi = meta.assign(irr=irr, n_S=per.n_S, S_days=per.S_days)
    gg = gi[gi.muniyear.isin(meta.muniyear[irr])].groupby(['muniyear', 'irr'])[['n_S', 'S_days']].agg(['size', 'mean'])
    log('  灌水ありを含む集団の中での比較\n' + gg.round(3).to_string())
    gg.to_csv(os.path.join(out_dir, 'describe_a_irrgroups.csv'), encoding='utf-8-sig')


def describe_b(log, out_dir, meta, irr):
    """(b) 全件120件の保存スコアのペアの合算 AUC。"""
    sp120 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    sv = pickle.load(open(os.path.join(O63, 'partial_NP_S.pkl'), 'rb'))
    assert sv['tag']['n'] == 120 and sv['tag']['seeds'] == list(range(10))
    a_s = np.mean([r['all_auc'] for r in sv['out']['seed']])
    log(f'  確認 NP_S(A063 の保存値)の120件の AUC {a_s:.4f}(A063 の report {A063_NP_S})')
    if abs(a_s - A063_NP_S) > 5e-4:
        raise SystemExit('NP_S の保存値が A063 と一致しない。止めて報告する')
    S_np = a39.load_ref(list(range(10)))['S']
    rows = []
    for nm, S in [('NP(段階39)', S_np), ('NP_S(A063)', sv['out']['S'])]:
        for k, (a, n) in a57.pair_auc(S, meta, sp120, irr).items():
            rows.append({'model_120': nm, 'pairs': k, 'pooled_auc': a, 'n_scored_pairs_per_seed': n})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'full120_pairs.csv'), index=False, encoding='utf-8-sig')
    pv = df.pivot(index='pairs', columns='model_120', values='pooled_auc')
    log('\n[記述 b] 全件120件のモデル(保存スコア、乱数0〜9)のペアの合算 AUC\n' + pv.round(4).to_string())
    nn_s, nn_np = pv.loc['灌水なしどうし', 'NP_S(A063)'], pv.loc['灌水なしどうし', 'NP(段階39)']
    inc_s = pv.loc['灌水ありを含む', 'NP_S(A063)']
    conc = (nn_s <= nn_np - 0.05) and (inc_s >= nn_s + 0.10)
    log(f'  事前の基準「灌水ありを含むペアに集中」: 灌水なしどうし NP_S {nn_s:.4f} vs NP {nn_np:.4f}(差 {nn_s - nn_np:+.4f})、'
        f'灌水ありを含む − 灌水なしどうし {inc_s - nn_s:+.4f} → {conc}')
    return conc


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta_all, irr = a48.load_all(log)
    describe_a(log, out_dir, meta_all, irr)
    conc = describe_b(log, out_dir, meta_all, irr)
    sel = ~irr
    meta = meta_all[sel].reset_index(drop=True)
    log(f'\n  対象 {len(meta)} 件(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if not (len(meta) == 102 and int(meta.y.sum()) == 51):
        raise SystemExit('102件・多収51件にならない。止めて報告する')
    X = np.load(os.path.join(D63, 'NP_S_X.npy'))[sel]
    log(f'  NP_S_ni: 形 {X.shape}、0でない値の割合 {np.mean(X != 0):.3f}、すべて0の件 {int((np.abs(X).sum((1, 2)) == 0).sum())}')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '灌水なし102件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([77, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    cn = 'NP_S_ni'
    log(f'\n[{cn}](主)')
    res = {cn: a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)}
    per = pd.DataFrame(res[cn]['seed'])
    a = per.all_auc.mean()
    null = res[cn]['null']
    p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
    b = per.all_bacc.mean()
    p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
    row = {'config': cn, 'role': '主', 'n': len(y), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
           'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
           'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
           'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'bacc': b, 'p_bacc': p_b,
           'alpha_at_max': per.alpha_at_max.mean(), 'W_pooled': (C * same).sum() / (Nn * same).sum(),
           'B_pooled': (C * between).sum() / (Nn * between).sum(), 'concentrated_on_irr_pairs_120': conc}
    log(f'  {cn}: AUC {a:.4f}(乱数 {row["seed_min"]:.4f}〜{row["seed_max"]:.4f})、帰無の平均 {row["null_mean"]:.4f}・95%点 '
        f'{row["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、bacc {b:.4f}(p {p_b:.4f})、alpha 上限 '
        f'{row["alpha_at_max"]:.2f}、W {row["W_pooled"]:.4f}・B {row["B_pooled"]:.4f}(記述)')
    if seeds == list(range(10)) and P == 1000:
        sv = pickle.load(open(os.path.join(O57, 'partial_NP_ni.pkl'), 'rb'))
        assert sv['tag'] == {'seeds': seeds, 'P': P, 'n': 102}
        res['NP_ni'] = sv['out']
        a_ni = np.mean([r['all_auc'] for r in sv['out']['seed']])
        log(f'  NP_ni(A057 の保存値): AUC {a_ni:.4f}')
        dd, _ = s39.diffs(res, [('NP_S_ni', 'NP_ni')], meta, sp, n_boot, '灌水なし102件')
        S1, S2 = res['NP_S_ni']['S'], res['NP_ni']['S']
        r = np.nanmean([np.corrcoef(S1[k].mean(0), S2[k].mean(0))[0, 1] for k in range(S1.shape[0])])
        row['score_corr_with_NP_ni'] = r
        log(f'  NP_S_ni と NP_ni の OOF スコアの相関(乱数の平均) {r:.3f}(記述)')
        dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
        log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame([row])
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).T.to_string())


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
    log(f'A064({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-085')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
