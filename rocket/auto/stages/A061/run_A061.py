"""
A061(AEXP-061): 集団ごとの NP の地域内 W の違いは偶然の揺れより大きいか(Q-081、設定・読み方は計算の前に plan_queue.md に記入)。
置換なし・p は付けない記述。

段階39 の NP の保存 OOF スコア(乱数0〜9)から、A058 と同じ pair_sums で集団ごとの W を出し、
「全集団で W が同じ W0」とした基準(N1: 2正規のスコア、N2: ペアごとの独立なベルヌーイ)の分布と比べる。

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A061/run_A061.py
出力: rocket/auto/outputs/A061/
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A061')
HARD9 = {'17210_2016', '20202_2016', '2209_2017', '23212_2017', '23213_2016', '32203_2016', '32203_2017',
         '8201_2016', '8302_2017'}
B = 10000


def stats(W, m, hard):
    """W: (..., G)。T1 = SD(同じ重み)、T2 = ペア数で重みを付けた分散、T3 = 18集団側 − 9集団の平均、W < 0.5 の数。"""
    t1 = W.std(axis=-1)
    wm = (W * m).sum(-1, keepdims=True) / m.sum()
    t2 = ((W - wm) ** 2 * m).sum(-1) / m.sum()
    t3 = W[..., ~hard].mean(-1) - W[..., hard].mean(-1)
    t4 = (W < 0.5).sum(-1)
    return t1, t2, t3, t4


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')

    meta = pd.read_csv(os.path.join(a39.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    ref = a39.load_ref(list(range(10)))
    sp = make_splits(meta.y.values, meta.muniCd.values, a39.s6.N_SPLITS, a39.s6.N_REPEATS, a39.s6.SEED0)
    C, N = a39.s27.pair_sums(ref['S'], meta, sp)
    g = meta.muniyear.to_numpy(dtype=str)
    y = meta.y.values

    rows = []
    for k in sorted(set(g)):
        idx = np.flatnonzero(g == k)
        nh, nl = int(y[idx].sum()), int((1 - y[idx]).sum())
        if nh == 0 or nl == 0:
            continue
        Ns = N[np.ix_(idx, idx)].sum()
        # 同じ市町村は必ず同じテスト fold なので、地域内のペアは毎回採点される(確認)
        assert np.isclose(Ns, nh * nl * ref['S'].shape[0] * a39.s6.N_REPEATS)
        rows.append({'muniyear': k, 'hard9': int(k in HARD9), 'n_high': nh, 'n_low': nl, 'm': nh * nl,
                     'W': C[np.ix_(idx, idx)].sum() / Ns})
    G = pd.DataFrame(rows)
    log(f'確認1 両クラスのある集団 {len(G)}(想定 25)、うち9集団 {int(G.hard9.sum())}(想定 9)')
    if len(G) != 25 or G.hard9.sum() != 9:
        raise SystemExit('集団の数が想定と違う。止めて報告する')
    m = G.m.values.astype(float)
    hard = G.hard9.values.astype(bool)
    Wobs = G.W.values
    W0 = (Wobs * m).sum() / m.sum()
    log(f'確認2 地域内の合算 W0 = {W0:.4f}、9集団の同じ重みの平均 {Wobs[hard].mean():.3f}(A058 0.509)、'
        f'16集団 {Wobs[~hard].mean():.3f}(A058 0.750)')

    # 基準
    rng = np.random.default_rng(81)
    delta = np.sqrt(2) * norm.ppf(W0)
    W1 = np.zeros((B, len(G)))
    W2 = np.zeros((B, len(G)))
    for j, r in G.iterrows():
        hi = rng.normal(delta, 1, (B, r.n_high))
        lo = rng.normal(0, 1, (B, r.n_low))
        W1[:, j] = (hi[:, :, None] > lo[:, None, :]).mean(axis=(1, 2))
        W2[:, j] = rng.binomial(int(r.m), W0, B) / r.m
    log(f'  N1 の δ = {delta:.4f}、N1 の集団 W の平均 {W1.mean():.4f}・N2 {W2.mean():.4f}(どちらも W0 付近のはず)')

    names = ['T1 SD(同じ重み)', 'T2 ペア数で重みの分散', 'T3 16集団 − 9集団', 'T4 W < 0.5 の集団の数']
    obs = stats(Wobs, m, hard)
    sims = {'N1': stats(W1, m, hard), 'N2': stats(W2, m, hard)}
    out = []
    for i, nm in enumerate(names):
        r = {'stat': nm, 'observed': float(obs[i])}
        for key, s in sims.items():
            v = s[i]
            r[f'{key}_mean'] = v.mean()
            r[f'{key}_q05'] = np.quantile(v, 0.05)
            r[f'{key}_q95'] = np.quantile(v, 0.95)
            r[f'{key}_q975'] = np.quantile(v, 0.975)
            r[f'{key}_pct_le'] = (v <= obs[i]).mean()   # 観測以下の割合(%点)
        out.append(r)
    S = pd.DataFrame(out)
    S.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    G.to_csv(os.path.join(OUT, 'groups.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    log('\n[集団ごと]\n' + G.round(3).to_string(index=False))
    log('\n[統計量と基準](pct_le = 基準のうち観測以下の割合。p ではない)\n' + S.round(4).to_string(index=False))

    # 記述: ペアの数ごとの、観測の W と N1 の 5〜95% の範囲
    log('\n[ペアの数ごとの N1 の集団 W の 5〜95% 範囲と、範囲の外の観測の集団]')
    for mm in sorted(set(G.m)):
        cols = np.flatnonzero(G.m.values == mm)
        lo_, hi_ = np.quantile(W1[:, cols[0]], [0.05, 0.95])
        outside = G.iloc[cols][(G.W.iloc[cols] < lo_) | (G.W.iloc[cols] > hi_)]
        log(f'  m = {mm:2d}({len(cols)} 集団): N1 の範囲 [{lo_:.3f}, {hi_:.3f}]、外: '
            + ('、'.join(f'{a} {w:.3f}' for a, w in zip(outside.muniyear, outside.W)) or 'なし'))
    n_out = 0
    for j in range(len(G)):
        lo_, hi_ = np.quantile(W1[:, j], [0.05, 0.95])
        n_out += int(Wobs[j] < lo_ or Wobs[j] > hi_)
    # 各集団で 5〜95% の外に出る数の基準の分布(同じ W1 の行を観測とみなす)
    q = np.quantile(W1, [0.05, 0.95], axis=0)
    out_null = ((W1 < q[0]) | (W1 > q[1])).sum(1)
    log(f'  範囲の外の集団の数: 観測 {n_out} / 25。N1 の下で同じ数え方をすると平均 {out_null.mean():.2f}・'
        f'95%点 {np.quantile(out_null, 0.95):.0f}(m が小さい集団は W が離散で、外に出る割合は10%未満になる)')

    # 探索(事後): 観測の W は200回の合算で、1回ごとの 0/1 の当たり外れより極端な値が出にくい。
    # 基準 N1 は1回の引き(0/1)に当たるので、乱数 × 繰り返しの1回ごとの集団 W でも T1〜T4 を出し、その平均を並べる
    S_ = ref['S']
    per = []
    for s in range(S_.shape[0]):
        for r in range(S_.shape[1]):
            Wr = []
            for k in G.muniyear:
                idx = np.flatnonzero(g == k)
                d = S_[s, r, idx]
                yy = y[idx]
                h, l_ = d[yy == 1], d[yy == 0]
                Wr.append(((h[:, None] > l_[None, :]) + 0.5 * (h[:, None] == l_[None, :])).mean())
            per.append(stats(np.array(Wr), m, hard))
    per = np.array(per)   # (200, 4)
    log('\n[探索(事後)1回ごとの集団 W での統計量(200回の平均と範囲)と、その平均の N1 の中の位置]')
    rows2 = []
    for i, nm in enumerate(names):
        v = per[:, i]
        pct = (sims['N1'][i] <= v.mean()).mean()
        rows2.append({'stat': nm, 'per_run_mean': v.mean(), 'per_run_min': v.min(), 'per_run_max': v.max(),
                      'N1_pct_le_of_mean': pct})
        log(f'  {nm}: 平均 {v.mean():.4f}(最小 {v.min():.4f}・最大 {v.max():.4f})、N1 の中で {pct:.4f} の位置')
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, 'per_run_stats.csv'), index=False, encoding='utf-8-sig')
    logf.close()


if __name__ == '__main__':
    main()
