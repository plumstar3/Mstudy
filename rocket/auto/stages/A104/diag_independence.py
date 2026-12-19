"""A104 の独立性の確認が合わなかった原因の切り分け(乱数のラベル、本物のラベルは使わない)。
エポック数ごとに、まとまり 40 と 2 で学習したモデル 3・7 のテストのロジットの差を見る。"""
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_A104 as a  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
S = np.load(os.path.join(a.NEW_DATA, 'splits.npz'))
X = S['X']
tr, te = S['tr0'], S['te0']
Xs = X / X[tr].std()
rng = np.random.default_rng(999)
Yr = rng.integers(0, 2, size=(40, len(tr))).astype(float)
plist = [a.init_params([999, j]) for j in range(40)]
# 初期値のまま(0 エポック)の出力が一致するか = 構造(重みの並び)の確認
for ep in [0, 1, 5, 20, 50, 100, 300]:
    dA, _, _ = a.train_group(Xs[tr], Yr.T, Xs[te], plist, 'float64', epochs=ep)
    dB, _, _ = a.train_group(Xs[tr], Yr[[3, 7]].T, Xs[te], [plist[3], plist[7]], 'float64', epochs=ep)
    d1 = np.abs(dA[3] - dB[0]).max()
    d2 = np.abs(dA[7] - dB[1]).max()
    print(f'エポック {ep:3d}: 最大絶対差 モデル3 {d1:.2e}  モデル7 {d2:.2e}  (ロジットの SD {dB.std():.3f})', flush=True)
