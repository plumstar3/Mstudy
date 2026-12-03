"""
A021(AEXP-021): まとめた Δ を集団の中と集団の間に分ける(Q-033、記述・置換なし)。

並べた NP(NP_sort)の位置9〜24 の平均 m9_24(主)・位置17〜24 の m17_24(参考)について、
集合 S(学習側 = 2017・2018年の41件(主)、2016年の79件、120件全体)の
まとめた Δ = x̄_h − x̄_l を、厳密に W(集団の中)+ B(集団の間)に分ける。
  W = Σ_g [w^h_g (x̄_hg − μ_g) − w^l_g (x̄_lg − μ_g)]
  B = Σ_g (w^h_g − w^l_g) μ_g
w^h_g = n_hg / N_h、w^l_g = n_lg / N_l、μ_g = S の中の集団 g の全件の平均。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A021/run_A021.py
出力: rocket/auto/outputs/A021/
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A021')
QTYS = {'m9_24': (8, 24), 'm17_24': (16, 24)}
SETS = {'train_1718': lambda d: d.year.isin([2017, 2018]),
        'test_2016': lambda d: d.year == 2016,
        'all_120': lambda d: d.year > 0}


def decompose(d, q):
    """集合 d(列 y, muniyear, q)のまとめた Δ と W・B、集団ごとの寄与。"""
    Nh, Nl = int(d.y.sum()), int((1 - d.y).sum())
    pooled = d.loc[d.y == 1, q].mean() - d.loc[d.y == 0, q].mean()
    rows = []
    for g, s in d.groupby('muniyear', sort=True):
        nh, nl = int(s.y.sum()), int((1 - s.y).sum())
        mu = s[q].mean()
        wh, wl = nh / Nh, nl / Nl
        xh = s.loc[s.y == 1, q].mean() if nh else mu
        xl = s.loc[s.y == 0, q].mean() if nl else mu
        rows.append({'muniyear': g, 'n_hi': nh, 'n_lo': nl, 'mu': mu,
                     'w_hi': wh, 'w_lo': wl,
                     'W_g': wh * (xh - mu) - wl * (xl - mu),
                     'B_g': (wh - wl) * mu,
                     'B_g_centered': (wh - wl) * (mu - d[q].mean())})
    G = pd.DataFrame(rows)
    W, B = G.W_g.sum(), G.B_g.sum()
    assert abs(W + B - pooled) < 1e-12, f'W + B がまとめた Δ と一致しない({W + B} vs {pooled})'
    assert abs(G.B_g_centered.sum() - B) < 1e-12
    return pooled, W, B, G


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    meta, _ = a9.load_data(log)
    y = meta.y.values.astype(int)
    F = np.load(os.path.join(ROCKET_DIR, 'auto', 'data', 'A014', 'NP_sort_X.npy')).reshape(len(meta), -1)
    NP = np.load(os.path.join(a9.D39, 'NP_X.npy'))[:, 0, :]
    assert np.array_equal(np.sort(NP, axis=1), F), 'NP_sort が段階39 の NP を並べたものと一致しない'

    df = meta[['field_id', 'year', 'muniCd', 'muniyear']].copy()
    df['y'] = y
    for q, (a, b) in QTYS.items():
        df[q] = F[:, a:b].mean(1)

    srows, grows, jrows = [], [], []
    for sname, sel in SETS.items():
        d = df[sel(df)].reset_index(drop=True)
        log(f'\n[{sname}] {len(d)} 件(多収 {int(d.y.sum())})・{d.muniyear.nunique()} 集団')
        for q in QTYS:
            pooled, W, B, G = decompose(d, q)
            srows.append({'set': sname, 'qty': q, 'n': len(d), 'pooled': pooled, 'W': W, 'B': B,
                          'B_share_abs': abs(B) / (abs(W) + abs(B))})
            log(f'  {q}: まとめた Δ {pooled:+.6f} = W {W:+.6f} + B {B:+.6f}(|B| / (|W| + |B|) = '
                f'{abs(B) / (abs(W) + abs(B)):.2f})')
            G.insert(0, 'qty', q)
            G.insert(0, 'set', sname)
            grows.append(G)
            top = G.reindex(G.B_g.abs().sort_values(ascending=False).index[:3])
            for _, r in top.iterrows():
                log(f'    B の寄与の大きい集団 {r.muniyear}: 多収/低収 {r.n_hi}/{r.n_lo}、B_g {r.B_g:+.6f}'
                    f'(全体の平均を引いた版 {r.B_g_centered:+.6f})、W_g {r.W_g:+.6f}')
            # ジャックナイフ(1集団ずつ除く)
            for g in sorted(d.muniyear.unique()):
                dd = d[d.muniyear != g]
                if dd.y.min() == dd.y.max():
                    continue
                p2, W2, B2, _ = decompose(dd, q)
                jrows.append({'set': sname, 'qty': q, 'dropped': g, 'pooled': p2, 'W': W2, 'B': B2})
            J = pd.DataFrame([r for r in jrows if r['set'] == sname and r['qty'] == q])
            log(f'    1集団ずつ除いたとき: まとめた Δ {J.pooled.min():+.6f}〜{J.pooled.max():+.6f}、'
                f'W {J.W.min():+.6f}〜{J.W.max():+.6f}、B {J.B.min():+.6f}〜{J.B.max():+.6f}')
    pd.DataFrame(srows).to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(grows).to_csv(os.path.join(OUT, 'groups.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(jrows).to_csv(os.path.join(OUT, 'jackknife.csv'), index=False, encoding='utf-8-sig')
    log(f'\n出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
