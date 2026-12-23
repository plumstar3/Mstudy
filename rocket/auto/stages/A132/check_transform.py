"""
A132: Hydra の変換を、ラベルを使わない乱数の系列で、ループの直接計算と照合する(1つの dilation・1つの群)。
実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A132/check_transform.py
"""
import os
import sys
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import run_A132 as h  # noqa: E402

X = np.random.default_rng(5).standard_normal((3, 1, 59))
F, dils = h.hydra_features(X, 0)
print('特徴量の形', F.shape, 'dilation', dils)
rng = np.random.default_rng(0)
ok = True
for di, d in enumerate(dils):
    W = rng.standard_normal((64, 8, 9))
    W -= W.mean(-1, keepdims=True)
    W /= np.abs(W).sum(-1, keepdims=True)
    for h_, z in enumerate((X[0, 0], np.diff(X[0, 0]))):
        g = h_ * 32          # 各半分の最初の群
        zp = np.pad(z, 4 * d)
        out = np.array([[np.dot(W[g, k], zp[t:t + 9 * d:d]) for t in range(len(z))] for k in range(8)])
        soft, hard = np.zeros(8), np.zeros(8)
        for t in range(len(z)):
            soft[out[:, t].argmax()] += out[:, t].max()
            hard[out[:, t].argmin()] += 1
        base = di * 1024 + h_ * 512
        ok &= np.allclose(F[0, base:base + 8], soft) and np.allclose(F[0, base + 256:base + 264], hard)
        print(f'  dilation {d} 側 {"NP" if h_ == 0 else "差分"}: soft 一致 {np.allclose(F[0, base:base + 8], soft)}'
              f'・hard 一致 {np.allclose(F[0, base + 256:base + 264], hard)}(hard の和 {hard.sum():.0f} = 長さ {len(z)})')
print('すべて一致:', ok)
