"""
段階44: 段階43の分類器パネルで畳み込み以外に p < 0.05 だった4つの確かめ直し(EXP-053、D-024)。

対象: DrCIF・N、1-NN(DTW)・N、Catch22・NP、RDST・NP。設定は段階43のまま、新しい乱数と多い置換回数でやり直し、
この段階の p を最終の値とする。手法・スコア・評価の計算は段階43の run_stage43.py を import して使い、
ここで書くのは乱数・置換回数・時間配分(14時間の規則)・置換のまとまりごとの保存と再開・まとめ・図だけ。

実行(リポジトリのルートから):
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage44\\run_stage44.py --part trial   (確認・所要時間・計画)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage44\\run_stage44.py --part seeds   (乱数による揺れ、置換なし)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage44\\run_stage44.py --part main    (本番。途中から再開できる)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage44\\run_stage44.py --part post    (参照との差のブートストラップ)
出力: rocket/outputs/stage44/
"""
import os
import sys

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
import run_stage43 as s43  # noqa: E402  (OMP などのスレッド数1の設定もここで入る)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage44')
O43 = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
RUNS = os.path.join(OUT, 'runs')
N_JOBS = s43.N_JOBS
BUDGET_H, BUDGET_MAX_H = 14.0, 18.0
P_TARGET = 1000
# 規則の順(D-024): (手法, 入力)
TARGETS = [('knn_dtw', 'N'), ('catch22', 'NP'), ('rdst', 'NP'), ('drcif', 'N')]
NEW_SEEDS = {'knn_dtw': [0], 'catch22': [3, 4, 5], 'rdst': [3, 4, 5], 'drcif': [1]}
ROBUST_SEEDS = {'catch22': [3, 4, 5, 6, 7], 'rdst': [3, 4, 5, 6, 7], 'drcif': [1, 2, 3, 4, 5]}
CHUNK = {'knn_dtw': 100, 'catch22': 100, 'rdst': 100, 'drcif': 50}


def key(m, k):
    return f'{m}_{k}'


# ====================================================================== 試運転と計画
def est_h(row, P, ns, chunk):
    """段階43の est_hours と同じ考え方に、置換のまとまりごとに観測ラベルを計算し直す分を足したもの(時間)。"""
    nch = max(1, math.ceil(P / chunk)) if P else 1
    cpu = ns * 100 * (nch * row['t_fixed_s'] + P * row['t_label_s'])
    return cpu / N_JOBS * max(row['wall_over_cpu_per_job'], 1.0) / 3600


def part_trial(log):
    meta, y, X, sp, Yp = s43.load_data()
    tdir = os.path.join(OUT, 'trial')
    os.makedirs(tdir, exist_ok=True)
    log('\n==== 試運転(venv_aeon): import した関数の確認と所要時間の見積もり ====')
    log('  確認: 段階43の乱数0・先頭20 fold を計算し直し、fold の AUC が段階43の保存値(outputs/stage43/runs/)と一致するか')
    for m, k in TARGETS:
        if m == 'knn_dtw':
            continue
        o = s43.run_config(m, k, X[k], y, sp, Yp, [0], 0, log, n_folds=20)
        z = np.load(os.path.join(O43, 'runs', f'{m}_{k}.npz'), allow_pickle=True)
        ref = z['fold_auc'][list(z['seeds']).index(0), :20]
        same = bool(np.allclose(o['fold_auc'][0], ref, atol=1e-12))
        log(f'    {m} {k}: 一致 {same}(最大の差 {np.nanmax(np.abs(o["fold_auc"][0] - ref)):.2e}、{o["wall"]:.0f} 秒)')
    log('  所要時間: 乱数は本番の最初の乱数・先頭20 fold、ラベルは観測 + 置換(cached・dist は5回、refit は2回)')
    rows = []
    for m, k in TARGETS:
        Pt = 2 if s43.METHODS[m][3] == 'refit' else 5
        o = s43.run_config(m, k, X[k], y, sp, Yp, NEW_SEEDS[m][:1], Pt, log, n_folds=20)
        tf, tl = o['t_fixed'].mean(), o['t_label'].mean()
        cpu = o['t_fixed'].sum() + o['t_label'].sum() * Pt
        eff = o['wall'] / (cpu / N_JOBS) if cpu > 0 else 1.0
        rows.append({'method': m, 'input': k, 'kind': s43.METHODS[m][3], 'trial_seed': NEW_SEEDS[m][0], 'trial_wall_s': o['wall'],
                     't_fixed_s': tf, 't_label_s': tl, 'wall_over_cpu_per_job': eff, 'check': o['check_all']})
        log(f'    {m:8s} {k:2s}: 試運転 {o["wall"]:.1f} 秒、1 fold の固定 {tf:.3f} 秒・ラベル1つ {tl:.4f} 秒、効率 {eff:.2f}、'
            f'確認 {o["check_all"]}')
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(tdir, 'trial_timing.csv'), index=False, encoding='utf-8-sig')
    make_plan(tr, log)


def make_plan(tr, log):
    R = {r.method: r for _, r in tr.iterrows()}

    def h(m, P, seeds):
        return est_h(R[m], P, len(seeds), CHUNK[m])
    log('\n  [置換1回・乱数1通りあたりの見積もり(100 fold、並列20)]')
    for m, _ in TARGETS:
        per = (h(m, 1000, [0]) - h(m, 0, [0])) / 1000 * 3600
        log(f'    {m:8s} 置換1回あたり {per:.1f} 秒(まとまりごとの観測の計算を除く)')
    plan, steps = {}, []
    plan['knn_dtw'] = {'P': P_TARGET, 'seeds': NEW_SEEDS['knn_dtw']}
    used = h('knn_dtw', P_TARGET, plan['knn_dtw']['seeds'])
    # 2. Catch22
    c = {'P': P_TARGET, 'seeds': NEW_SEEDS['catch22']}
    if used + h('catch22', c['P'], c['seeds']) > BUDGET_H:
        c['seeds'] = [3]
        steps.append('catch22: 乱数を3だけに')
    plan['catch22'] = c
    used += h('catch22', c['P'], c['seeds'])
    # 3. RDST
    r = {'P': P_TARGET, 'seeds': NEW_SEEDS['rdst']}
    if used + h('rdst', r['P'], r['seeds']) > BUDGET_H:
        r['seeds'] = [3]
        steps.append('rdst: 乱数を3だけに')
        if used + h('rdst', r['P'], r['seeds']) > BUDGET_H:
            r['P'] = 500
            steps.append('rdst: 置換500回に')
    plan['rdst'] = r
    used += h('rdst', r['P'], r['seeds'])
    # 4. DrCIF: 残りの時間で乱数1の置換をできるだけ(50回の倍数)
    cs = CHUNK['drcif']

    def pmax(budget, seeds):
        p = 0
        while p + cs <= 5000 and used + h('drcif', p + cs, seeds) <= budget:
            p += cs
        return p
    p1 = pmax(BUDGET_H, [1])
    budget_used = BUDGET_H
    if p1 > P_TARGET:
        if used + h('drcif', P_TARGET, [1, 2]) <= BUDGET_H:
            d = {'P': P_TARGET, 'seeds': [1, 2]}
            steps.append('drcif: 1000回を超えて余るので乱数2を追加(乱数1・2とも置換1000回)')
        else:
            d = {'P': P_TARGET, 'seeds': [1]}
            steps.append('drcif: 1000回を超えて余るが、乱数1・2の両方で1000回は収まらないので乱数1・置換1000回')
    elif p1 >= 200:
        d = {'P': p1, 'seeds': [1]}
        steps.append(f'drcif: 残りの時間で置換 {p1} 回')
    else:
        p18 = pmax(BUDGET_MAX_H, [1])
        budget_used = BUDGET_MAX_H
        if p18 >= 200:
            d = {'P': 200, 'seeds': [1]}
            steps.append(f'drcif: 14時間では {p1} 回しかできないので、予算を延ばして最低の200回')
        else:
            d = {'P': max(100, p18), 'seeds': [1]}
            steps.append(f'drcif: 18時間でも200回に届かない({p18} 回)ので {d["P"]} 回(規則の補い)')
    plan['drcif'] = d
    for m, k in TARGETS:
        plan[m]['input'] = k
        plan[m]['chunk'] = CHUNK[m]
        plan[m]['est_hours'] = round(h(m, plan[m]['P'], plan[m]['seeds']), 3)
    tot = sum(plan[m]['est_hours'] for m, _ in TARGETS)
    plan['_total_est_hours'] = round(tot, 3)
    plan['_budget_hours'] = budget_used
    plan['_steps'] = steps
    log(f'\n  決定(時間配分の規則、D-024): 合計の見積もり {tot:.2f} 時間(予算 {budget_used} 時間)。手順 {steps if steps else "減らさず"}')
    for m, k in TARGETS:
        log(f'    {m:8s} {k:2s} 置換 {plan[m]["P"]} 回・乱数 {plan[m]["seeds"]}・見積もり {plan[m]["est_hours"]:.2f} 時間')
    with open(os.path.join(OUT, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    log('  計画を outputs/stage44/plan.json に保存')
    return plan


# ====================================================================== 乱数による揺れ(置換なし)
def part_seeds(log):
    meta, y, X, sp, Yp = s43.load_data()
    os.makedirs(RUNS, exist_ok=True)
    log('\n==== 乱数による揺れの確認(置換なし) ====')
    rows = []
    for m, k in [('drcif', 'N'), ('catch22', 'NP'), ('rdst', 'NP')]:
        f = os.path.join(RUNS, f'seeds_{key(m, k)}.npz')
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            sa, sb, seeds, wall = z['seed_auc'], z['seed_bacc'], list(z['seeds']), float(z['wall'])
            log(f'  {m} {k}: 保存済みを読み込んだ')
        else:
            o = s43.run_config(m, k, X[k], y, sp, Yp, ROBUST_SEEDS[m], 0, log)
            sa, sb, seeds, wall = o['seed_auc'], o['seed_bacc'], o['seeds'], o['wall']
            np.savez(f, seed_auc=sa, seed_bacc=sb, seeds=np.array(seeds), fold_auc=o['fold_auc'], wall=wall)
        z43 = np.load(os.path.join(O43, 'runs', f'{key(m, k)}.npz'), allow_pickle=True)
        for s, a, b in zip(z43['seeds'], z43['seed_auc'], z43['seed_bacc']):
            rows.append({'method': m, 'input': k, 'stage': '段階43', 'seed': int(s), 'auc': float(a), 'bacc': float(b)})
        for s, a, b in zip(seeds, sa, sb):
            rows.append({'method': m, 'input': k, 'stage': '段階44', 'seed': int(s), 'auc': float(a), 'bacc': float(b)})
        log(f'  {m:8s} {k:2s}: 乱数 {seeds} の AUC {np.round(sa, 4).tolist()}  [{wall:.0f} 秒]')
    d = pd.DataFrame(rows)
    g = d.groupby(['method', 'input']).auc.agg(['count', 'mean', 'min', 'max']).reset_index()
    g['range'] = g['max'] - g['min']
    g['range_ge_003'] = g['range'] >= 0.03
    d.to_csv(os.path.join(OUT, 'seed_robustness.csv'), index=False, encoding='utf-8-sig')
    g.to_csv(os.path.join(OUT, 'seed_robustness_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n  [段階43と合わせた乱数ごとの全体 AUC]')
    log(g.round(4).to_string(index=False))


# ====================================================================== 本番
def part_main(log):
    meta, y, X, sp, Yp = s43.load_data()
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    os.makedirs(RUNS, exist_ok=True)
    tim_f = os.path.join(OUT, 'timing.csv')
    tim = pd.read_csv(tim_f, encoding='utf-8-sig').to_dict('records') if os.path.exists(tim_f) else []
    log(f'\n==== 本番(venv_aeon) 計画 outputs/stage44/plan.json(見積もり合計 {plan["_total_est_hours"]} 時間) ====')
    t_all = time.time()
    for m, k in TARGETS:
        P, seeds, cs = plan[m]['P'], plan[m]['seeds'], plan[m]['chunk']
        tag = json.dumps({'seeds': seeds})
        t_m = time.time()
        for a in range(0, P, cs):
            b = min(a + cs, P)
            f = os.path.join(RUNS, f'{key(m, k)}_p{a:04d}-{b:04d}.npz')
            if os.path.exists(f) and str(np.load(f, allow_pickle=True)['tag']) == tag:
                continue
            o = s43.run_config(m, k, X[k], y, sp, Yp[a:b], seeds, b - a, log)
            np.savez(f, tag=tag, S=o['S'], fold_auc=o['fold_auc'], fold_bacc=o['fold_bacc'], seed_auc=o['seed_auc'],
                     seed_bacc=o['seed_bacc'], null=o['null'], seeds=np.array(o['seeds']), wall=o['wall'], check_all=o['check_all'])
            tim = [t for t in tim if not (t['method'] == m and t['perm_from'] == a)]
            tim.append({'method': m, 'input': k, 'perm_from': a, 'perm_to': b, 'n_seeds': len(seeds), 'wall_s': o['wall']})
            pd.DataFrame(tim).to_csv(tim_f, index=False, encoding='utf-8-sig')
            log(f'  {m:8s} {k:2s} 置換 {a}〜{b - 1}: 観測 AUC {o["seed_auc"].mean():.4f}、確認 {o["check_all"]}  '
                f'[{o["wall"]:.0f} 秒、累計 {(time.time() - t_all) / 3600:.2f} 時間]')
        combine(m, k, P, seeds, cs, log)
        log(f'  {m} {k}: 完了({(time.time() - t_m) / 3600:.2f} 時間、見積もり {plan[m]["est_hours"]} 時間)')
    log(f'\n本番の合計 {(time.time() - t_all) / 3600:.2f} 時間(このプロセスで計算した分)')
    summarize(log)


def combine(m, k, P, seeds, cs, log):
    zs = [np.load(os.path.join(RUNS, f'{key(m, k)}_p{a:04d}-{min(a + cs, P):04d}.npz'), allow_pickle=True) for a in range(0, P, cs)]
    sa = np.array([z['seed_auc'] for z in zs])
    same = bool(np.allclose(sa, sa[0], atol=1e-12, rtol=0))
    null = np.vstack([z['null'] for z in zs])
    np.savez(os.path.join(RUNS, f'{key(m, k)}_final.npz'), S=zs[0]['S'], fold_auc=zs[0]['fold_auc'], seed_auc=zs[0]['seed_auc'],
             seed_bacc=zs[0]['seed_bacc'], null=null, seeds=np.array(seeds), chunks_same_obs=same,
             check_all=bool(all(bool(z['check_all']) for z in zs)), wall=float(sum(float(z['wall']) for z in zs)))
    log(f'  {m} {k}: まとまり {len(zs)} 個の観測の全体 AUC が一致 {same}、帰無分布 {null.shape[0]} 回')


def wilson(p, n, zq=1.959964):
    c = (p + zq ** 2 / (2 * n)) / (1 + zq ** 2 / n)
    hw = zq * math.sqrt(p * (1 - p) / n + zq ** 2 / (4 * n * n)) / (1 + zq ** 2 / n)
    return c - hw, c + hw


def summarize(log):
    s43s = pd.read_csv(os.path.join(O43, 'auc_summary.csv'), encoding='utf-8-sig')
    rows, nulls = [], {}
    for m, k in TARGETS:
        f = os.path.join(RUNS, f'{key(m, k)}_final.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        null = z['null']
        P = len(null)
        a, b = float(np.mean(z['seed_auc'])), float(np.mean(z['seed_bacc']))
        p = (1 + np.sum(null[:, 1] >= a)) / (1 + P)
        lo, hi = wilson(p, P)
        r43 = s43s[(s43s.method == m) & (s43s.input == k)].iloc[0]
        row = {'method': m, 'input': k, 'family': s43.METHODS[m][0], 'name': s43.METHODS[m][1],
               'seeds': ' '.join(map(str, z['seeds'])), 'n_perm': P, 'auc': a, 'seed_auc': ' '.join(f'{x:.4f}' for x in z['seed_auc']),
               'bacc': b, 'null_mean': float(np.mean(null[:, 1])), 'auc_null_q95': float(np.quantile(null[:, 1], .95)), 'p': p,
               'mc_err': math.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'wilson_crosses_005': bool(lo < 0.05 < hi),
               'p_lt_005': bool(p < 0.05), 'bacc_null_q95': float(np.quantile(null[:, 0], .95)),
               'p_bacc': (1 + np.sum(null[:, 0] >= b)) / (1 + P), 'chunks_same_obs': bool(z['chunks_same_obs']),
               'check': bool(z['check_all']), 's43_auc': r43.auc, 's43_p': r43.p, 's43_n_perm': int(r43.n_perm),
               's43_n_seeds': int(r43.n_seeds)}
        row['verdict'] = '段階43の判定を確認できた' if p < 0.05 else '段階43の判定は乱数・置換回数による揺れだった'
        if row['wilson_crosses_005']:
            row['verdict'] += '(Wilson の区間は0.05をまたぐ)'
        if m == 'knn_dtw':
            z43 = np.load(os.path.join(O43, 'runs', f'{key(m, k)}.npz'), allow_pickle=True)
            row['same_as_s43_obs'] = bool(np.isclose(a, float(np.mean(z43['seed_auc'])), atol=1e-12))
            row['same_as_s43_null200'] = bool(np.allclose(null[:len(z43['null'])], z43['null'], atol=1e-12))
        rows.append(row)
        nulls[key(m, k)] = (null[:, 1], a, row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'perm_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[置換検定のまとめ(補正前の p、置換は市町村×年の中)]')
    cols = ['method', 'input', 'seeds', 'n_perm', 'auc', 'auc_null_q95', 'p', 'mc_err', 'wilson_lo', 'wilson_hi', 'p_bacc',
            's43_auc', 's43_p', 's43_n_perm']
    log(d[cols].round(4).to_string(index=False))
    for _, r in d.iterrows():
        log(f'  {r.method} {r.input}: {r.verdict}')
    if 'same_as_s43_obs' in d:
        r = d[d.method == 'knn_dtw'].iloc[0]
        log(f'  確認 knn_dtw N: 観測 AUC が段階43と一致 {r.same_as_s43_obs}、最初の200回の帰無分布が段階43と一致 {r.same_as_s43_null200}')
    plot_null(nulls)


def plot_null(nulls):
    plt = s43._mpl()
    fig, axs = plt.subplots(1, len(nulls), figsize=(4.2 * len(nulls), 3.4), squeeze=False)
    for ax, (kk, (nl, a, r)) in zip(axs[0], nulls.items()):
        ax.hist(nl, bins=40, color=s43.GRID, edgecolor=s43.MUTED, lw=0.4)
        ax.axvline(np.quantile(nl, .95), color=s43.MUTED, ls='--', lw=1, label=f'95%点 {np.quantile(nl, .95):.3f}')
        ax.axvline(a, color=s43.C_RED, lw=2, label=f'実データ {a:.3f}(p = {r["p"]:.3f})')
        ax.axvline(r['s43_auc'], color=s43.C_HI, lw=1, ls=':', label=f'段階43 {r["s43_auc"]:.3f}(p = {r["s43_p"]:.3f})')
        ax.set_title(f'{r["name"]}・{r["input"]}\n乱数 {r["seeds"]}、置換 {r["n_perm"]} 回', fontsize=9)
        ax.set_xlabel('全体 AUC', fontsize=8.5)
        s43.style(ax)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
    axs[0][0].set_ylabel('置換の回数', fontsize=8.5)
    fig.suptitle('段階44: 帰無分布(市町村×年の中の置換)と実データの全体 AUC', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_null.png'), dpi=150)
    plt.close(fig)


# ====================================================================== venv_rocket: 参照との差
def part_post(log):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
    import run_stage41 as s41
    s43.s27 = s41.s38.s27
    meta, y, X, sp, Yp = s43.load_data()
    log('\n==== post(venv_rocket): 参照との差(市町村単位のクラスターブートストラップ2000回、diffs_seed_norm) ====')
    res, pairs = {}, []
    for m, k in TARGETS:
        f = os.path.join(RUNS, f'{key(m, k)}_final.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        res[key(m, k)] = {'S': z['S'], 'seed': [{'all_auc': a} for a in z['seed_auc']]}
        if f'ref_{k}' not in res:
            rz = np.load(os.path.join(s43.DATA, f'ref_{k}.npz'))
            res[f'ref_{k}'] = {'S': rz['S'], 'seed': [{'all_auc': a} for a in rz['all_auc']]}
        pairs.append((key(m, k), f'ref_{k}'))
    dd, _ = s43.diffs_seed_norm(res, pairs, meta, sp, 2000, '120件')
    dd['method'] = [p[0].rsplit('_', 1)[0] for p in pairs]
    dd['input'] = [p[0].rsplit('_', 1)[1] for p in pairs]
    dd['ci_contains_0'] = (dd.boot_q025 <= 0) & (dd.boot_q975 >= 0)
    dd.to_csv(os.path.join(OUT, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(dd[['input', 'method', 'point_fold_mean', 'point_pooled_pairs', 'boot_q025', 'boot_q975', 'ci_contains_0']].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['trial', 'plan', 'seeds', 'main', 'summary', 'post'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log, fh = s43.open_log(os.path.join(OUT, 'run_log.txt'), append=True)
    t0 = time.time()
    log(f'\n######## 段階44 --part {args.part}  {time.strftime("%Y-%m-%d %H:%M:%S")}  Python {sys.version.split()[0]}  '
        f'({sys.executable})  並列数 {N_JOBS}')
    if args.part == 'trial':
        part_trial(log)
    elif args.part == 'plan':
        make_plan(pd.read_csv(os.path.join(OUT, 'trial', 'trial_timing.csv'), encoding='utf-8-sig'), log)
    elif args.part == 'seeds':
        part_seeds(log)
    elif args.part == 'main':
        part_main(log)
    elif args.part == 'summary':
        summarize(log)
    elif args.part == 'post':
        part_post(log)
    log(f'--part {args.part} の時間 {time.time() - t0:.0f} 秒')
    fh.close()


if __name__ == '__main__':
    main()
