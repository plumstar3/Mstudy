"""
A019(AEXP-019): 年で向きが変わる「中くらいの減少」の集団ごとの符号(Q-032、記述・置換なし)。

並べた NP(NP_sort)の位置9〜24 の平均 m9_24 について、市町村×年の集団ごとに
d_g = 多収の平均 − 低収の平均 を出し、年ごとに符号を数える。
参考: 位置17〜24 だけの版、時刻ありの NP の0でない日の平均 nzmean の版。
同じ市町村が2016年と2017年の両方にあれば、2年の符号を並べる。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A019/run_A019.py
出力: rocket/auto/outputs/A019/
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

OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A019')
QTYS = {'m9_24': (8, 24), 'm17_24': (16, 24)}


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
    df['nzmean'] = np.array([r[r < 0].mean() for r in NP])

    rows = []
    for g, d in df.groupby('muniyear', sort=True):
        if d.y.min() == d.y.max():
            log(f'  集団 {g} は片方のクラスだけ(想定と違う)。除いて記録する')
            continue
        row = {'muniyear': g, 'year': int(d.year.iloc[0]), 'muniCd': d.muniCd.iloc[0],
               'n': len(d), 'n_hi': int(d.y.sum()), 'n_lo': int((1 - d.y).sum())}
        for q in [*QTYS, 'nzmean']:
            row[f'd_{q}'] = d.loc[d.y == 1, q].mean() - d.loc[d.y == 0, q].mean()
        rows.append(row)
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, 'groups.csv'), index=False, encoding='utf-8-sig')
    log(f'  集団 {len(G)} 個(年ごと: {G.year.value_counts().sort_index().to_dict()})')

    srows = []
    for q in [*QTYS, 'nzmean']:
        c = f'd_{q}'
        log(f'\n[{q}] d_g < 0 = 多収の減少が大きい(2016年の向き)')
        for Y in sorted(G.year.unique()):
            s = G[G.year == Y]
            neg = int((s[c] < 0).sum())
            eq_w = s[c].mean()
            n_w = np.average(s[c], weights=s.n)
            tot = s[c].sum()
            top3 = s[c].reindex(s[c].abs().sort_values(ascending=False).index[:3]).sum()
            share = top3 / tot if tot != 0 else np.nan
            srows.append({'qty': q, 'year': Y, 'n_groups': len(s), 'n_neg': neg, 'n_pos': int((s[c] > 0).sum()),
                          'mean_equal_w': eq_w, 'mean_n_w': n_w, 'sum': tot, 'top3_sum': top3, 'top3_share': share})
            log(f'  {Y}: 集団 {len(s)}、d<0 {neg} / d>0 {int((s[c] > 0).sum())}、平均(集団同じ重み){eq_w:+.5f}、'
                f'件数重み {n_w:+.5f}、上位3集団の和 / 全体の和 {top3:+.5f} / {tot:+.5f} = {share:.2f}')
    S = pd.DataFrame(srows)
    S.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')

    # 両年にある市町村
    both = sorted(set(G.loc[G.year == 2016, 'muniCd']) & set(G.loc[G.year == 2017, 'muniCd']))
    log(f'\n[2016年と2017年の両方にある市町村] {len(both)} 個')
    brows = []
    for m in both:
        r16 = G[(G.muniCd == m) & (G.year == 2016)].iloc[0]
        r17 = G[(G.muniCd == m) & (G.year == 2017)].iloc[0]
        row = {'muniCd': m, 'n16': r16.n, 'n17': r17.n}
        for q in [*QTYS, 'nzmean']:
            row[f'd16_{q}'] = r16[f'd_{q}']
            row[f'd17_{q}'] = r17[f'd_{q}']
            row[f'flip_{q}'] = bool(np.sign(r16[f'd_{q}']) != np.sign(r17[f'd_{q}']))
        brows.append(row)
        log(f'  {m}: n {r16.n}/{r17.n}、m9_24 の d 2016 {r16.d_m9_24:+.5f} / 2017 {r17.d_m9_24:+.5f}、'
            f'nzmean の d {r16.d_nzmean:+.5f} / {r17.d_nzmean:+.5f}')
    B = pd.DataFrame(brows)
    B.to_csv(os.path.join(OUT, 'both_years.csv'), index=False, encoding='utf-8-sig')
    if len(B):
        for q in [*QTYS, 'nzmean']:
            log(f'  {q}: 2年で符号が逆の市町村 {int(B[f"flip_{q}"].sum())} / {len(B)}')
    log(f'\n出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
