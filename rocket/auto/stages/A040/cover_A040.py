"""
A040 の準備(ラベルの結果は見ない): 主ラベル120件のうち、開花起点 −3 〜 +L 日の VWC が欠けなくそろい、
+L 日が収穫日以前の件数を L ごとに数える(クラス・集団・市町村の数も)。窓の長さを決めるためだけに使う。

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A040/cover_A040.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
TS = os.path.join(ROCKET_DIR, 'data', 'processed', 'soilmoisture_timeseries_fixed.csv')
META = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39', 'meta.csv')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A040')


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = pd.read_csv(META, encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ['flower_date', 'harvest_date']:
        meta[c] = pd.to_datetime(meta[c])
    ts = pd.read_csv(TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515]
    ts['date'] = pd.to_datetime(ts.date)
    ser = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    last_ok = []
    for _, r in meta.iterrows():
        s = ser[(r.field_id, r.year)]
        L = 59
        while True:
            d = r.flower_date + pd.Timedelta(days=L + 1)
            if d > r.harvest_date or d not in s.index or not np.isfinite(s[d]):
                break
            L += 1
        last_ok.append(L)
    meta['last_ok'] = last_ok
    rows = []
    for L in range(59, 100, 5):
        m = meta[meta.last_ok >= L]
        rows.append({'L': L, 'n': len(m), 'hi': int(m.y.sum()), 'lo': int((1 - m.y).sum()),
                     'groups': m.muniyear.nunique(), 'munis': m.muniCd.nunique(),
                     'y2016': int((m.year == 2016).sum()), 'y2017': int((m.year == 2017).sum()),
                     'y2018': int((m.year == 2018).sum())})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    meta[['field_id', 'year', 'muniyear', 'last_ok']].to_csv(os.path.join(OUT, 'coverage.csv'), index=False,
                                                              encoding='utf-8-sig')
    tab.to_csv(os.path.join(OUT, 'coverage_by_L.csv'), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
