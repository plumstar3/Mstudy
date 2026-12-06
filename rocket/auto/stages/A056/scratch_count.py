"""A056 の準備: 開花前の窓がそろう件数を数える(ラベルの数だけを見る。NP の値・AUC は見ない)。"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
TS = os.path.join(ROCKET_DIR, 'data', 'processed', 'soilmoisture_timeseries_fixed.csv')
LAB = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')

meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
lab = pd.read_csv(LAB, encoding='utf-8-sig', dtype={'muniCd': str})
lab['flower_date'] = pd.to_datetime(lab.flower_date)
lab['seed_date'] = pd.to_datetime(lab.seed_date)
m = meta[['field_id', 'year', 'y', 'muniyear', 'muniCd']].merge(lab[['field_id', 'year', 'flower_date', 'seed_date']])
ts = pd.read_csv(TS, encoding='utf-8-sig')
ts = ts[ts.field_id != 515]
ts['date'] = pd.to_datetime(ts.date)
obs = {k: set(g.date) for k, g in ts.groupby(['field_id', 'year'])}
print('120件の開花の DAP:', (m.flower_date - m.seed_date).dt.days.describe().round(1).to_dict())
for L in [15, 20, 25, 30, 35, 40]:
    ok = []
    for _, r in m.iterrows():
        need = {r.flower_date + pd.Timedelta(days=d) for d in range(-L - 3, 0)}
        ok.append(need <= obs.get((r.field_id, r.year), set()))
    s = m[np.array(ok)]
    g = s.groupby('muniyear').y.agg(['sum', 'count'])
    both = g[(g['sum'] > 0) & (g['sum'] < g['count'])]
    print(f'L={L}: {len(s)} 件(多収 {int(s.y.sum())})、市町村 {s.muniCd.nunique()}、集団 {s.muniyear.nunique()}、'
          f'両クラスの集団 {len(both)}、年 {s.merge(m[["field_id","year"]]).year.value_counts().sort_index().to_dict()}')
