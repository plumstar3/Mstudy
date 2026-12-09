"""
A067(AEXP-067): NP_S の位置が開花後のどの時期かの記述(Q-086)。置換なし・p なし・再学習なし。

A063 の S イベント(3日以内に次の上昇が来た短いイベント)と S の日を、段階40 の窓
W1 = 開花後1〜14日、W2 = 15〜34日、W3 = 35〜59日(10日あたりに直す)と5日ごとの区間に分け、
同じ市町村×年の中の多収 − 低収の差を集団1票で平均する。参考に L も同じく。
区間は市町村単位のクラスターブートストラップ2000回(default_rng(86)、記述)。
モデルとの対応: A063・A065 の NP_S の保存 OOF スコアと、時期ごとの S の減少の量の集団の中の Spearman。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A067/run_A067.py
出力: rocket/auto/outputs/A067/
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402

D39 = a39.D39
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
O63 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063')
O65 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A065')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A067')
WINDOWS = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}
BINS5 = {f'{a}-{min(a + 4, 59)}': (a, min(a + 4, 59)) for a in range(1, 60, 5)}
N_BOOT = 2000


def case_features(meta, E, D, kind, bins):
    """件 × 時期の (i) イベント数 / 10日、(ii) d の和 / 10日、(iii) d の平均。"""
    n = len(meta)
    key = {(f, y): i for i, (f, y) in enumerate(zip(meta.field_id, meta.year))}
    Ek = E[E.kind == kind]
    ei = np.array([key[(f, y)] for f, y in zip(Ek.field_id, Ek.year)])
    ts = np.clip(Ek.t_start.values, 1, 59)          # 開花前に始まった雨(t_start ≤ 0)は W1 / 1日目の区間に入れる
    Dk = D[D.kind == kind]
    out = {}
    for b, (lo, hi) in bins.items():
        L = (hi - lo + 1) / 10
        cnt = np.bincount(ei[(ts >= lo) & (ts <= hi)], minlength=n) / L
        sel = (Dk.t >= lo) & (Dk.t <= hi)
        s = np.bincount(Dk.i[sel], weights=Dk.d[sel], minlength=n)
        m = np.bincount(Dk.i[sel], minlength=n)
        out[(kind, 'n_ev_per10d', b)] = cnt
        out[(kind, 'sum_d_per10d', b)] = s / L
        out[(kind, 'mean_d', b)] = np.where(m > 0, s / np.maximum(m, 1), np.nan)
    return out


def group_diff(v, y, g, groups):
    """集団ごとの 多収平均 − 低収平均(欠測は除く)。"""
    d = []
    for k in groups:
        ix = g == k
        a, b = v[ix & (y == 1)], v[ix & (y == 0)]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        d.append(a.mean() - b.mean() if len(a) and len(b) else np.nan)
    return np.array(d)


def group_spearman(v, s, g, groups):
    r = []
    for k in groups:
        ix = (g == k) & ~np.isnan(v)
        if ix.sum() >= 3 and np.std(v[ix]) > 0:
            r.append(spearmanr(v[ix], s[ix]).correlation)
        else:
            r.append(np.nan)
    return np.array(r)


def boot_ci(per_group, gmuni, rng_idx):
    """市町村単位のクラスターブートストラップで、集団1票の平均の95%区間。"""
    munis = np.unique(gmuni)
    by_m = {m: np.flatnonzero(gmuni == m) for m in munis}
    vals = []
    for idx in rng_idx:
        sel = np.concatenate([by_m[munis[j]] for j in idx])
        x = per_group[sel]
        vals.append(np.nanmean(x))
    return np.nanquantile(vals, [0.025, 0.975])


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    log('A067  設定は plan_queue.md の Q-086(記述のみ、置換なし・p なし)')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    E = pd.read_csv(os.path.join(D63, 'events_kind.csv'), encoding='utf-8-sig')
    D = pd.read_csv(os.path.join(D63, 'post_days_kind.csv'), encoding='utf-8-sig')
    NPS = np.load(os.path.join(D63, 'NP_S_X.npy'))[:, 0, :]
    A = np.zeros_like(NPS)
    g = D[D.kind == 'S']
    A[g.i.values, g.t.values - 1] = g.d.values
    assert np.allclose(A, NPS, atol=1e-12) and np.array_equal(A != 0, NPS != 0),'post_days_kind の S の日が NP_S_X と一致しない'
    log(f'  確認 S の日の表と NP_S_X.npy が一致。S イベント {int((E.kind == "S").sum())}(t_start ≤ 0: '
        f'{int(((E.kind == "S") & (E.t_start <= 0)).sum())})、L イベント {int((E.kind == "L").sum())}')

    y = meta.y.values
    gname = meta.muniyear.to_numpy(dtype=str)
    groups = [k for k in pd.unique(gname) if len(set(y[gname == k])) == 2]
    gmuni = np.array([meta.muniCd[gname == k].iloc[0] for k in groups])
    log(f'  両クラスのある集団 {len(groups)}・市町村 {len(set(gmuni))}')

    # 保存 OOF スコア
    scores = {}
    for nm, path, seeds in [('A063', os.path.join(O63, 'partial_NP_S.pkl'), list(range(10))),
                            ('A065', os.path.join(O65, 'partial_NP_S.pkl'), list(range(10, 20)))]:
        sv = pickle.load(open(path, 'rb'))
        assert sv['tag']['n'] == 120 and sv['tag']['seeds'] == seeds
        a = np.mean([r['all_auc'] for r in sv['out']['seed']])
        scores[nm] = np.nanmean(sv['out']['S'], axis=(0, 1))
        log(f'  確認 {nm} の NP_S の保存値 AUC {a:.4f}')
    log(f'  2つの保存スコアの相関 {np.corrcoef(scores["A063"], scores["A065"])[0, 1]:.3f}')

    rng = np.random.default_rng(86)
    munis = np.unique(gmuni)
    boot_idx = [rng.integers(0, len(munis), len(munis)) for _ in range(N_BOOT)]

    rows = []
    for bins_name, bins in [('window', WINDOWS), ('5day', BINS5)]:
        F = {}
        for kind in ['S', 'L']:
            F.update(case_features(meta, E, D, kind, bins))
        for (kind, q, b), v in F.items():
            pg = group_diff(v, y, gname, groups)
            lo, hi = boot_ci(pg, gmuni, boot_idx)
            row = {'bins': bins_name, 'kind': kind, 'quantity': q, 'bin': b,
                   'mean_high': np.nanmean(v[y == 1]), 'mean_low': np.nanmean(v[y == 0]),
                   'n_groups': int(np.sum(~np.isnan(pg))), 'diff_group_mean': np.nanmean(pg), 'ci_lo': lo, 'ci_hi': hi,
                   'frac_groups_high_gt_low': np.mean(pg[~np.isnan(pg)] > 0)}
            if kind == 'S' and q == 'sum_d_per10d':
                for nm, s in scores.items():
                    rs = group_spearman(v, s, gname, groups)
                    row[f'rho_score_{nm}'] = np.nanmean(rs)
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, 'time_profile.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    for bins_name in ['window', '5day']:
        log(f'\n[{bins_name}] 集団の中の差(多収 − 低収、集団1票)と区間(記述)')
        log(R[R.bins == bins_name].drop(columns='bins').round(4).to_string(index=False))

    # 事前の読み方
    W = R[(R.bins == 'window') & (R.kind == 'S') & (R.quantity == 'sum_d_per10d')].set_index('bin')
    top_diff = W.diff_group_mean.abs().idxmax()
    top_rho = {nm: W[f'rho_score_{nm}'].abs().idxmax() for nm in scores}
    all_zero = all((W.ci_lo <= 0) & (W.ci_hi >= 0))
    log(f'\n[事前の読み方] (ii) S の減少の量: |差| が最大の時期 {top_diff}、スコアとの |相関| が最大の時期 {top_rho}、'
        f'全時期で区間が0を含む {all_zero}')
    reading = 1 if (top_diff == 'W3' and all(v == 'W3' for v in top_rho.values())) else 2
    log(f'  → 読み方 {reading}')

    # 図
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, q, ttl in [(axes[0], 'sum_d_per10d', 'Sum of decrease per 10 days (high - low)'),
                           (axes[1], 'n_ev_per10d', 'Events per 10 days (high - low)')]:
            for kind, c in [('S', '#2a6fbb'), ('L', '#b0b0b0')]:
                x = R[(R.bins == '5day') & (R.kind == kind) & (R.quantity == q)]
                mid = [np.mean(BINS5[b]) for b in x.bin]
                ax.plot(mid, x.diff_group_mean, marker='o', color=c, label=kind)
                ax.fill_between(mid, x.ci_lo, x.ci_hi, color=c, alpha=0.15)
            for lo in (14.5, 34.5):
                ax.axvline(lo, color='k', lw=0.6, ls=':')
            ax.axhline(0, color='k', lw=0.6)
            ax.set_xlabel('Days after flowering')
            ax.set_title(ttl, fontsize=10)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'time_profile.png'), dpi=120)
    except Exception as e:  # 図は記述の補助なので失敗しても止めない
        log(f'  図の作成に失敗: {e}')
    logf.close()


if __name__ == '__main__':
    main()
