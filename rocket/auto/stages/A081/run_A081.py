"""
A081(AEXP-081): OOF スコアの相関で「情報の重なり」を読む方法の感度(Q-101、計算の前に plan_queue.md に記入)。
記述のみ・置換なし・学習なし。105件(確認用)は読まない。

保存 OOF スコア(乱数・繰り返しで平均した s_i)の4組について
  観測: Pearson r(主)、Spearman、クラスの中で中心化した r_within、市町村×年の中で中心化した r_strat、
        クラス間の成分、r の市町村単位のクラスターブートストラップ95%区間
  シミュレーション(n = 120、多収61): 潜在の相対収量 L、各スコア = ρ L + 雑音(ρ は fold の AUC の平均に合わせる)
        S(共有): A と B が同じ L を使う / I(独立): L = (U1 + U2)/√2 で A は U1、B は U2 だけ
        観測の r が各分布の何%点か、分離度 = (平均_S − 平均_I) / SD の平均

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A081/run_A081.py
出力: rocket/auto/outputs/A081/
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
from src.evaluation import make_splits  # noqa: E402

D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT = os.path.join(AO, 'A081')
N_SIM = 10000
N_BOOT = 2000


def fold_auc(S, y, sp):
    """S: (乱数, 繰り返し, 件)。乱数ごとに fold の AUC の平均 → 乱数の平均"""
    return float(np.mean([np.mean([roc_auc_score(y[te], S[si, r, te]) for r, f, tr, te in sp])
                          for si in range(S.shape[0])]))


def auc_of_rho(rho, n_pos_frac, rng_seed=12345, n=400000):
    rng = np.random.default_rng(rng_seed)
    L = rng.standard_normal(n)
    A = rho * L + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    lab = (L > np.quantile(L, 1 - n_pos_frac)).astype(int)
    return roc_auc_score(lab, A)


def rho_for_auc(target, frac):
    lo, hi = 0.0, 0.95
    for _ in range(40):
        mid = (lo + hi) / 2
        if auc_of_rho(mid, frac) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(rho_a, rho_b, n, n_pos, rng):
    rs, ri = np.empty(N_SIM), np.empty(N_SIM)
    ra2, rb2 = np.sqrt(2) * rho_a, np.sqrt(2) * rho_b
    assert ra2 < 1 and rb2 < 1
    for b in range(N_SIM):
        U1, U2 = rng.standard_normal(n), rng.standard_normal(n)
        L = (U1 + U2) / np.sqrt(2)
        e = rng.standard_normal((4, n))
        # S(共有): 同じ L
        A = rho_a * L + np.sqrt(1 - rho_a ** 2) * e[0]
        B = rho_b * L + np.sqrt(1 - rho_b ** 2) * e[1]
        rs[b] = np.corrcoef(A, B)[0, 1]
        # I(独立): A は U1、B は U2 だけ(corr(A, L) = rho_a になるよう √2 倍)
        A = ra2 * U1 + np.sqrt(1 - ra2 ** 2) * e[2]
        B = rb2 * U2 + np.sqrt(1 - rb2 ** 2) * e[3]
        ri[b] = np.corrcoef(A, B)[0, 1]
    return rs, ri


def center(v, g):
    out = v.astype(float).copy()
    for k in np.unique(g):
        out[g == k] -= out[g == k].mean()
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('A081  設定は plan_queue.md の Q-101')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y, muni, grp = meta.y.values, meta.muniCd.values, meta.muniyear.values
    n, n_pos = len(y), int(y.sum())
    sp0 = make_splits(y, muni, 5, 20, 0)
    sp20 = make_splits(y, muni, 5, 20, 20)

    def pk(path):
        return np.asarray(pickle.load(open(path, 'rb'))['out']['S'])

    scores = {
        'NP(段階39)': (pk(os.path.join(O39, 'partial_NP.pkl')), sp0, 0.652228721003754),
        'WX(A077)': (np.stack([pickle.load(open(os.path.join(AO, 'A077', f'partial_seed{k}.pkl'), 'rb'))['S']
                               for k in range(10)]), sp0, 0.5501601342850481),
        'NP_L(A063)': (pk(os.path.join(AO, 'A063', 'partial_NP_L.pkl')), sp0, 0.6260583663462448),
        'NP_S(A063)': (pk(os.path.join(AO, 'A063', 'partial_NP_S.pkl')), sp0, 0.6699306472518284),
        'NP(A065)': (pk(os.path.join(AO, 'A065', 'partial_NP.pkl')), sp20, 0.651585),
        'NP_S(A065)': (pk(os.path.join(AO, 'A065', 'partial_NP_S.pkl')), sp20, 0.6551026915928924),
        'DTW_S(A070)': (np.load(os.path.join(AO, 'A070', 'scores.npz'))['S_dtw'], sp20, 0.6113245559809986),
    }
    auc, smean = {}, {}
    for k, (S, sp, ref) in scores.items():
        assert S.shape[1:] == (20, 120) and np.all(np.isfinite(S)), k
        a = fold_auc(S, y, sp)
        ok = abs(a - ref) < 5e-6
        log(f'  確認 {k:<12} fold の AUC の平均 {a:.6f}(保存値 {ref:.6f}) 一致 {ok}')
        if not ok:
            raise SystemExit(f'{k} の AUC が保存値と一致しない。止めて報告する')
        auc[k], smean[k] = a, S.mean(axis=(0, 1))

    pairs = [('P1', 'NP(段階39)', 'WX(A077)', 'A077', 'pearson', 0.08076972060819637),
             ('P2', 'NP_L(A063)', 'NP_S(A063)', 'A063', 'pearson', 0.04996511548143039),
             ('P3', 'NP(A065)', 'NP_S(A065)', 'A065', 'pearson', 0.09620993719453019),
             ('P4', 'NP_S(A065)', 'DTW_S(A070)', 'A070', 'spearman', 0.16025126832164846)]
    frac = n_pos / n
    rho = {k: rho_for_auc(auc[k], frac) for k in auc}
    log('\n[AUC に合わせた潜在との相関 ρ]\n' + pd.Series(rho).round(4).to_string())

    munis = np.unique(muni)
    rng_b = np.random.default_rng(202)
    boot_idx = []
    for b in range(N_BOOT):
        pick = rng_b.choice(munis, size=len(munis), replace=True)
        boot_idx.append(np.concatenate([np.where(muni == m)[0] for m in pick]))

    rng = np.random.default_rng(101)
    rows, sims = [], {}
    for pid, a, b, src, kind, saved_r in pairs:
        sa, sb = smean[a], smean[b]
        r = np.corrcoef(sa, sb)[0, 1]
        rsp = spearmanr(sa, sb).statistic
        chk = rsp if kind == 'spearman' else r
        ok = abs(chk - saved_r) < 1e-9
        log(f'\n[{pid}] {a} – {b}  保存の相関({src}, {kind}) {saved_r:.4f} と一致 {ok}')
        if not ok:
            raise SystemExit(f'{pid} の相関が保存値と一致しない。止めて報告する')
        r_within = np.corrcoef(center(sa, y), center(sb, y))[0, 1]
        r_strat = np.corrcoef(center(sa, grp), center(sb, grp))[0, 1]
        dA = sa[y == 1].mean() - sa[y == 0].mean()
        dB = sb[y == 1].mean() - sb[y == 0].mean()
        r_betw = frac * (1 - frac) * dA * dB / (sa.std() * sb.std())
        bs = np.array([np.corrcoef(sa[ix], sb[ix])[0, 1] for ix in boot_idx])
        rs, ri = simulate(rho[a], rho[b], n, n_pos, rng)
        sims[pid] = (rs, ri)
        sd = (rs.std() + ri.std()) / 2
        sep = (rs.mean() - ri.mean()) / sd
        pct_s, pct_i = float((rs < r).mean()), float((ri < r).mean())
        reading = 1 if sep < 1 else (2 if (sep >= 2 and r < np.quantile(rs, .05)) else 3)
        row = {'pair': pid, 'A': a, 'B': b, 'auc_A': auc[a], 'auc_B': auc[b], 'rho_A': rho[a], 'rho_B': rho[b],
               'r_pearson': r, 'r_spearman': rsp, 'r_boot_lo': np.quantile(bs, .025), 'r_boot_hi': np.quantile(bs, .975),
               'r_within_class': r_within, 'r_within_strat': r_strat, 'r_between_class_part': r_betw,
               'S_mean': rs.mean(), 'S_sd': rs.std(), 'S_q05': np.quantile(rs, .05), 'S_q95': np.quantile(rs, .95),
               'I_mean': ri.mean(), 'I_sd': ri.std(), 'I_q05': np.quantile(ri, .05), 'I_q95': np.quantile(ri, .95),
               'separation': sep, 'obs_pct_in_S': pct_s, 'obs_pct_in_I': pct_i, 'reading': reading}
        rows.append(row)
        log(f'  r {r:+.4f} [{row["r_boot_lo"]:+.3f}, {row["r_boot_hi"]:+.3f}]  Spearman {rsp:+.4f}  '
            f'クラス内 {r_within:+.4f}  市町村×年内 {r_strat:+.4f}  クラス間の成分 {r_betw:+.4f}')
        log(f'  S(共有) 平均 {rs.mean():+.4f} SD {rs.std():.4f} [5% {row["S_q05"]:+.3f}, 95% {row["S_q95"]:+.3f}]  '
            f'I(独立) 平均 {ri.mean():+.4f} SD {ri.std():.4f}')
        log(f'  分離度 {sep:.3f}  観測の r は S の {pct_s:.3f}・I の {pct_i:.3f} 点  → 読み方 {reading}')

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    np.savez(os.path.join(OUT, 'sims.npz'), **{f'{k}_S': v[0] for k, v in sims.items()},
             **{f'{k}_I': v[1] for k, v in sims.items()})

    # 参考: 片方の AUC を変えたときの分離度(A は 0.652 に固定)
    grid = []
    for ab in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        rs, ri = simulate(rho_for_auc(0.652, frac), rho_for_auc(ab, frac), n, n_pos, np.random.default_rng(303))
        grid.append({'auc_A': 0.652, 'auc_B': ab, 'S_mean': rs.mean(), 'S_sd': rs.std(), 'I_sd': ri.std(),
                     'separation': (rs.mean() - ri.mean()) / ((rs.std() + ri.std()) / 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(OUT, 'separation_grid.csv'), index=False, encoding='utf-8-sig')
    log('\n[参考 A = 0.652 に固定して B の AUC を変えたときの分離度]\n' + grid.round(4).to_string(index=False))
    log('\n[まとめ]\n' + res[['pair', 'r_pearson', 'S_mean', 'I_mean', 'separation', 'obs_pct_in_S', 'reading']]
        .round(4).to_string(index=False))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
