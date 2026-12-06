"""A051 の件数の確認(Q-071 の設計の前に、ラベルは見るが NP のスコアは見ない)。
段階39 の120件のうち、同じ field_id が別の年に label_muniyear_median を持つ件の数と、ラベルの年をまたいだ一致。
"""
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')

meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
lab = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv'),
                  encoding='utf-8-sig', dtype={'muniCd': str})
lab = lab[lab.field_id != 515]
print('120件', len(meta), '年', meta.year.value_counts().sort_index().to_dict())
print('全304件で field_id が複数年にある圃場:', (lab.groupby('field_id').year.nunique() > 1).sum())
L = lab[lab.label_muniyear_median.notna()][['field_id', 'year', 'label_muniyear_median', 'yield', 'muniCd']]
j = meta[['field_id', 'year', 'y', 'muniyear']].merge(L, on='field_id', suffixes=('', '_o'))
j = j[j.year != j.year_o]
print('別の年に median ラベルがある組:', len(j), ' 件(重複なし):', j[['field_id', 'year']].drop_duplicates().shape[0])
print(j.groupby(['year', 'year_o']).size())
print('ラベルの一致率:', (j.y == j.label_muniyear_median_o).mean().round(3), ' n', len(j))
print(pd.crosstab(j.y, j.label_muniyear_median_o))
# 120件の中どうし
k = meta[['field_id', 'year', 'y']].merge(meta[['field_id', 'year', 'y']], on='field_id', suffixes=('', '_o'))
k = k[k.year != k.year_o]
print('120件の中どうしの組:', len(k), ' 一致率', (k.y == k.y_o).mean().round(3))
# 別の年のラベル(どの年でもよい、ラベルなしの年は ラベル有り のみ)を持つ件の集団ごとの数
jj = j.drop_duplicates(['field_id', 'year'])
c = jj.groupby('muniyear').label_muniyear_median_o.agg(['size', 'sum'])
print('集団', len(c), ' 両クラスある集団', ((c['sum'] > 0) & (c['sum'] < c['size'])).sum())
print(c)
