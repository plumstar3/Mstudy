"""
A057(AEXP-057): 灌水なしの102件で、降水で雨の日を決めた NP_apc5(Q-077、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち irrigation が「無し」の102件(A048 と同じ選び方)で
  NP_apc5_ni  A030 の NP_apc5(降水 ≥ 5 mm の日の後1〜3日の min(Δθ, 0))(主)
  NP_ni       段階39 の NP(参考、A048 と同じ設定。置換だけ新しい)
を A048 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(A039 の run_config)で評価する。
分割は make_splits(y102, muniCd102, 5, 20, 0)、置換は102件の中で市町村×年の中の並べ替え default_rng([77, i])(2設定で同じ)。
記述: (a) 全件120件のモデル(A030 の NP_apc5・段階39 の NP の保存スコア)の灌水あり/なしのペアの合算 AUC、
      (b) VWC が上がった日のうち当日・前日とも降水 < 1 mm の日の割合(灌水あり/なし)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A057/run_A057.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A057/run_A057.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A057/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A048'))
import run_A039 as a39  # noqa: E402
import run_A048 as a48  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D30 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
O30 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A030')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A057')
CONFIGS = {'NP_apc5_ni': '主', 'NP_ni': '参考'}
NAMES = {'NP_apc5_ni': '灌水なし102件・降水 ≥ 5 mm の雨の日の後1〜3日の min(Δθ, 0)',
         'NP_ni': '灌水なし102件・N_post(段階39、VWC の上昇で雨の日)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)
A048_NP_NI = 0.5980


def pair_auc(S, meta, sp, irr):
    C, N = s27.pair_sums(S, meta, sp)
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    nn = (~irr)[:, None] & (~irr)[None, :]
    kinds = {'全ペア': np.ones_like(nn), '灌水なしどうし': nn, '灌水ありを含む': ~nn,
             '灌水なしどうし・地域内 W': nn & same, '灌水ありを含む・地域内 W': ~nn & same}
    return {k: ((C * mk).sum() / (N * mk).sum(), (N * mk).sum() / S.shape[0]) for k, mk in kinds.items()}


def describe(log, out_dir, meta, irr):
    """(a) 全件モデルのペアの AUC、(b) 降水の無い VWC の上昇の割合。"""
    meta30 = pd.read_csv(os.path.join(D30, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert np.array_equal(meta30.field_id.values, meta.field_id.values) and np.array_equal(meta30.year.values, meta.year.values)
    sp120 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    S_np = a39.load_ref(list(range(10)))['S']
    sv = pickle.load(open(os.path.join(O30, 'partial_NP_apc5.pkl'), 'rb'))
    assert sv['tag']['n'] == 120 and sv['tag']['seeds'] == list(range(10))
    S_apc = sv['out']['S']
    rows = []
    for nm, S in [('NP(段階39)', S_np), ('NP_apc5(A030)', S_apc)]:
        for k, (a, n) in pair_auc(S, meta, sp120, irr).items():
            rows.append({'model_120': nm, 'pairs': k, 'pooled_auc': a, 'n_scored_pairs_per_seed': n})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'full120_pairs.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述 a] 全件120件のモデル(保存スコア、乱数0〜9)のペアの合算 AUC\n'
        + df.pivot(index='pairs', columns='model_120', values='pooled_auc').round(4).to_string())

    # (b) VWC の上昇日と降水
    TH, m38 = s38.load_cases()
    th, ok = s38.theta_ext(TH, m38)
    assert ok and np.array_equal(m38.field_id.values, meta.field_id.values)
    PR = np.load(os.path.join(D30, 'APCPRA.npy'))          # t = −3〜59
    d = np.diff(th[:, 2:], axis=1)                          # Δθ(0)〜Δθ(59)、th の列3が t = 0
    assert d.shape == (120, 60)
    rise = d > 0
    rain_today = PR[:, 3:] >= 1.0                           # t = 0〜59
    rain_prev = PR[:, 2:-1] >= 1.0                          # t = −1〜58
    norain = ~rain_today & ~rain_prev
    rr = []
    for big in [0.0, 0.01]:
        r_ = d > big
        frac = np.array([(r_[i] & norain[i]).sum() / max(r_[i].sum(), 1) for i in range(120)])
        amt = np.array([d[i][r_[i] & norain[i]].sum() / max(d[i][r_[i]].sum(), 1e-12) for i in range(120)])
        for grp, mk in [('灌水あり18件', irr), ('灌水なし102件', ~irr)]:
            rr.append({'rise_threshold': big, 'group': grp, 'n': int(mk.sum()),
                       'rise_days_per_case': r_[mk].sum(1).mean(),
                       'frac_rise_days_without_rain_mean': frac[mk].mean(),
                       'frac_rise_days_without_rain_median': np.median(frac[mk]),
                       'frac_rise_amount_without_rain_mean': amt[mk].mean()})
    rd = pd.DataFrame(rr)
    rd.to_csv(os.path.join(out_dir, 'rise_without_rain.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述 b] 開花後0〜59日で VWC が上がった日のうち、当日・前日とも降水 < 1 mm の日の割合\n'
        + rd.round(4).to_string(index=False))
    # 集団ごと(灌水ありを含む集団)
    frac0 = np.array([(rise[i] & norain[i]).sum() / max(rise[i].sum(), 1) for i in range(120)])
    g = meta.assign(irr=irr, frac_norain=frac0).groupby(['muniyear', 'irr']).frac_norain.agg(['size', 'mean']).reset_index()
    g = g[g.muniyear.isin(meta.muniyear[irr])]
    g.to_csv(os.path.join(out_dir, 'rise_without_rain_irrgroups.csv'), index=False, encoding='utf-8-sig')
    log('  灌水ありを含む集団の中での比較(Δθ > 0)\n' + g.round(4).to_string(index=False))


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta_all, irr = a48.load_all(log)
    describe(log, out_dir, meta_all, irr)
    sel = ~irr
    meta = meta_all[sel].reset_index(drop=True)
    log(f'\n  対象 {len(meta)} 件(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if not (len(meta) == 102 and int(meta.y.sum()) == 51):
        raise SystemExit('102件・多収51件にならない。止めて報告する')
    Xs = {'NP_apc5_ni': np.load(os.path.join(D30, 'NP_apc5_X.npy'))[sel],
          'NP_ni': np.load(os.path.join(D39, 'NP_X.npy'))[sel]}
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '灌水なし102件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([77, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認2 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    res, rows = {}, []
    for cn, role in CONFIGS.items():
        X = Xs[cn]
        log(f'\n[{cn}]({role}、形 {X.shape}、0でない値の割合 {np.mean(X != 0):.3f})')
        res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        per = pd.DataFrame(res[cn]['seed'])
        a = per.all_auc.mean()
        null = res[cn]['null']
        p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
        b = per.all_bacc.mean()
        p_b = (int(np.sum(null[:, 0] >= b)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'config': cn, 'role': role, 'n': len(y), 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
                     'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'bacc': b, 'bacc_null_q95': np.nanquantile(null[:, 0], .95), 'p_bacc': p_b,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
        log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 '
            f'{np.nanmean(null[:, 1]):.4f}・95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、'
            f'bacc {b:.4f}(p {p_b:.4f})、alpha 上限 {per.alpha_at_max.mean():.2f}')
    if seeds == list(range(10)):
        a_ni = rows[1]['auc']
        log(f'  確認3 NP_ni の観測 AUC {a_ni:.4f} と A048 の {A048_NP_NI:.4f} の差 {a_ni - A048_NP_NI:+.5f}')
        if abs(a_ni - A048_NP_NI) > 5e-4:
            raise SystemExit('NP_ni が A048 と一致しない。止めて報告する')
    dd, _ = s39.diffs(res, [('NP_apc5_ni', 'NP_ni')], meta, sp, n_boot, '灌水なし102件')
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    for i, cn in enumerate(CONFIGS):
        C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
        rows[i]['W_pooled'] = (C * same).sum() / (Nn * same).sum()
        rows[i]['B_pooled'] = (C * between).sum() / (Nn * between).sum()
        log(f'  {cn} の地域内 W {rows[i]["W_pooled"]:.4f}・地域間 B {rows[i]["B_pooled"]:.4f}(記述)')
    S1, S2 = res['NP_apc5_ni']['S'], res['NP_ni']['S']
    r = np.nanmean([np.corrcoef(S1[k].mean(0), S2[k].mean(0))[0, 1] for k in range(S1.shape[0])])
    log(f'  NP_apc5_ni と NP_ni の OOF スコア(繰り返しの平均)の相関、乱数の平均 {r:.3f}(記述)')
    pd.concat([pd.DataFrame(res[cn]['seed']) for cn in res]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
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
    log(f'A057({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-077')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
