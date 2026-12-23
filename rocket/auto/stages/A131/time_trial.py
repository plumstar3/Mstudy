"""
A131 の試運転(所要時間だけ): sktime 1.2.0 の ProximityForest・RandomIntervalSpectralEnsemble(RISE)・ElasticEnsemble を
NP(120, 1, 59)の1 fold で学習・予測する時間を測る。**ラベルは読まない**(乱数の 0/1 を使う)。
実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A131/time_trial.py
"""
import os
import sys
sys.dont_write_bytecode = True
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
X = np.load(os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39', 'NP_X.npy'))
rng = np.random.default_rng(0)
yr = rng.integers(0, 2, len(X))
tr, te = np.arange(96), np.arange(96, 120)

from sktime.classification.distance_based import ProximityForest, ElasticEnsemble  # noqa: E402
from sktime.classification.interval_based import RandomIntervalSpectralEnsemble  # noqa: E402

which = sys.argv[1:] or ['rise', 'pf']
for nm in which:
    if nm == 'rise':
        clf = RandomIntervalSpectralEnsemble(n_estimators=500, random_state=0, n_jobs=1)
    elif nm == 'rise8':
        clf = RandomIntervalSpectralEnsemble(n_estimators=500, random_state=0, n_jobs=8)
    elif nm == 'pf':
        clf = ProximityForest(n_estimators=100, random_state=0, n_jobs=8)
    elif nm == 'pf10':
        clf = ProximityForest(n_estimators=10, random_state=0, n_jobs=1)
    elif nm == 'ee':
        clf = ElasticEnsemble(proportion_of_param_options=0.1, proportion_train_in_param_finding=0.5,
                              proportion_train_for_test=0.5, random_state=0, n_jobs=8)
    t0 = time.time()
    clf.fit(X[tr], yr[tr])
    p = clf.predict_proba(X[te])
    print(f'{nm}: {time.time() - t0:.1f} 秒  proba の形 {p.shape}  一意な値 {len(np.unique(p[:, 1]))}', flush=True)
