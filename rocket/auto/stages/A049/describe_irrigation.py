"""
A049 の事後の記述(置換なし、判定には使わない): 本番の NP_bh の OOF スコア(保存値)を、
灌水なしどうしのペアと灌水ありを含むペアに分けた合算 AUC。AEXP-048 の灌水の交絡との重なりを読むため。

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A049/describe_irrigation.py
出力: rocket/auto/outputs/A049/describe_irrigation.csv
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A049')

m = pd.read_csv(os.path.join(a39.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
ok = m.groupby('muniyear').breed.agg(lambda s: s.notna().all() and s.nunique() == 1)
m = m[m.muniyear.isin(ok[ok].index)].reset_index(drop=True)
assert len(m) == 74
sp = make_splits(m.y.values, m.muniCd.values, a39.s6.N_SPLITS, a39.s6.N_REPEATS, a39.s6.SEED0)
saved = pickle.load(open(os.path.join(OUT, 'partial_NP_bh.pkl'), 'rb'))
assert saved['tag']['n'] == 74 and saved['tag']['P'] == 1000
S = saved['out']['S']
C, N = a39.s27.pair_sums(S, m, sp)
irr = (m.irrigation.fillna('NA').astype(str).str.strip() != '無し').values
g = m.muniyear.to_numpy(dtype=str)
same = g[:, None] == g[None, :]
nn = (~irr)[:, None] & (~irr)[None, :]
kinds = {'全ペア': np.ones_like(nn), '灌水なしどうし': nn, '灌水ありを含む': ~nn,
         '灌水なしどうし・地域内 W': nn & same, '灌水ありを含む・地域内 W': ~nn & same}
rows = [{'pairs': k, 'pooled_auc': (C * mk).sum() / (N * mk).sum(), 'n_scored_pairs_per_seed': (N * mk).sum() / S.shape[0]}
        for k, mk in kinds.items()]
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'describe_irrigation.csv'), index=False, encoding='utf-8-sig')
print(f'灌水あり {int(irr.sum())} 件(多収 {int(m.y[irr].sum())})・{m.muniyear[irr].nunique()} 集団')
print(df.round(4).to_string(index=False))
