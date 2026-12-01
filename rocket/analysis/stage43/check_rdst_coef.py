r"""段階43の補足(記述): RDST(全120件・乱数0)の Ridge の alpha と、係数の絶対値の分布(上位10個がほかと区別できるか)。
実行: rocket\venv_aeon\Scripts\python rocket\analysis\stage43\check_rdst_coef.py
出力: outputs/stage43/rdst_coef_dist.csv"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_stage43 as s  # noqa: E402
from aeon.classification.shapelet_based import RDSTClassifier  # noqa: E402
meta, y, X, sp, Yp = s.load_data()
rows = []
for k in s.INPUTS:
    c = RDSTClassifier(random_state=0, n_jobs=1).fit(X[k], y)
    rd = c.estimator_[-1]
    a = np.abs(rd.coef_.ravel()).reshape(-1, 3).max(1)
    q = np.quantile(a, [0.5, 0.9, 0.99])
    top = np.sort(a)[::-1]
    rows.append({'input': k, 'alpha': rd.alpha_, 'alpha_is_max_of_grid': bool(np.isclose(rd.alpha_, 1e4)),
                 'n_shapelets': len(a), 'abs_coef_median': q[0], 'abs_coef_q90': q[1], 'abs_coef_q99': q[2],
                 'top1': top[0], 'top10': top[9], 'top10_over_median': top[9] / q[0]})
d = pd.DataFrame(rows)
d.to_csv(os.path.join(s.OUT_MAIN, 'rdst_coef_dist.csv'), index=False, encoding='utf-8-sig')
print(d.to_string(index=False))
