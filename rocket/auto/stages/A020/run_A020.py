"""
A020(AEXP-020): 並べ替え200通りの AUC のばらつきの理由(Q-027、記述・置換なし)。

AEXP-015 の NP の日の並べ替え(default_rng([16, r, i]))を作り直し、並べ方の性質5つ
(P_sync・P_clust・|dW3|・dSumW3・dCent、plan_queue.md の Q-027 で事前に固定)と、
AEXP-015 で計算済みの全体 AUC・W・B との Spearman を、並べ替えを単位にしたブートストラップの区間付きで記述する。
新しい評価(MiniRocket の学習)はしない。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A020\\run_A020.py
出力: rocket/auto/outputs/A020/
"""
import os
import pickle
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
O15 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A015')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A020')
W3 = slice(34, 59)  # 開花後35〜59日(列 c = t − 1)
PROPS = ['P_sync', 'P_clust', 'abs_dW3', 'dSumW3', 'dCent']
N_BOOT = 2000


def shuffled(NP, r):
    """AEXP-015 の run_A015.shuffled と同じ式。"""
    return np.vstack([NP[i, np.random.default_rng([16, r, i]).permutation(NP.shape[1])] for i in range(len(NP))])


def properties(X, y, pairs):
    nz = X < 0
    # 1. 同じ市町村×年の組の Jaccard の平均
    jac = []
    for i, j in pairs:
        u = (nz[i] | nz[j]).sum()
        jac.append((nz[i] & nz[j]).sum() / u if u else np.nan)
    p_sync = float(np.nanmean(jac))
    # 2. 0でない日の翌日も0でない割合(圃場ごと → 平均)
    nxt = nz[:, :-1] & nz[:, 1:]
    p_clust = float(np.mean(nxt.sum(1) / np.maximum(nz[:, :-1].sum(1), 1)))
    # 3. 0でない日のうち W3 の割合のクラス差の絶対値
    fw3 = nz[:, W3].sum(1) / nz.sum(1)
    abs_dw3 = float(abs(fw3[y == 1].mean() - fw3[y == 0].mean()))
    # 4. W3 の NP の和のクラス差(符号つき)
    sw3 = X[:, W3].sum(1)
    dsum = float(sw3[y == 1].mean() - sw3[y == 0].mean())
    # 5. 減少の大きさで重み付けた時刻の重心(日)のクラス差
    m = np.clip(-X, 0, None)
    t = np.arange(1, X.shape[1] + 1)
    cent = (m * t).sum(1) / m.sum(1)
    dcent = float(cent[y == 1].mean() - cent[y == 0].mean())
    return {'P_sync': p_sync, 'P_clust': p_clust, 'abs_dW3': abs_dw3, 'dSumW3': dsum, 'dCent': dcent}


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        logf.write(msg + '\n')

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    assert NP.shape == (120, 59)
    assert (NP <= 0).all()
    pairs = [(i, j) for _, g in meta.groupby('muniyear') for i, j in combinations(g.index.values, 2)]
    log(f'A020  120件(多収 {int(y.sum())})、市町村×年 {meta.muniyear.nunique()} 集団、同じ集団の組 {len(pairs)}')

    # カーネルの乱数による NP の AUC のばらつき(段階39 の保存値)
    sd = pd.DataFrame(pickle.load(open(os.path.join(O39, 'partial_NP.pkl'), 'rb'))['out']['seed'])
    log(f'段階39 の NP、カーネルの乱数0〜9 の全体 AUC: 平均 {sd.all_auc.mean():.4f}、SD {sd.all_auc.std(ddof=1):.4f}')

    sh = pd.read_csv(os.path.join(O15, 'shuffle_auc.csv'), encoding='utf-8-sig')
    assert len(sh) == 200 and (sh.r.values == np.arange(200)).all()
    log(f'AEXP-015 の並べ替え200通り: 全体 AUC 平均 {sh.all_auc.mean():.4f}、SD {sh.all_auc.std(ddof=1):.4f}、'
        f'範囲 {sh.all_auc.min():.3f}〜{sh.all_auc.max():.3f}')

    rows = []
    for r in range(200):
        Xs = shuffled(NP, r)
        assert all(np.array_equal(np.sort(Xs[i]), np.sort(NP[i])) for i in range(len(NP)))
        rows.append({'r': r, **properties(Xs, y, pairs)})
    pr = pd.DataFrame(rows).merge(sh, on='r')
    pr.to_csv(os.path.join(OUT, 'shuffle_properties.csv'), index=False, encoding='utf-8-sig')
    orig = properties(NP, y, pairs)

    rng = np.random.default_rng(20)
    idx = rng.integers(0, 200, size=(N_BOOT, 200))
    out = []
    for p in PROPS:
        v = pr[p].values
        rec = {'property': p, 'NP_orig': orig[p], 'shuf_mean': v.mean(), 'shuf_sd': v.std(ddof=1),
               'shuf_min': v.min(), 'shuf_max': v.max(), 'orig_upper_frac': float((v >= orig[p]).mean())}
        for t in ['all_auc', 'W', 'B']:
            a = pr[t].values
            rho = stats.spearmanr(v, a)[0]
            bs = np.array([stats.spearmanr(v[k], a[k])[0] for k in idx])
            rec[f'rho_{t}'] = rho
            rec[f'lo_{t}'], rec[f'hi_{t}'] = np.quantile(bs, [0.025, 0.975])
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, 'property_spearman.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    log('\n[性質ごと: 元の NP の値、並べ替えの分布、全体 AUC・W・B との Spearman と95%区間(並べ替えのブートストラップ2000回)]')
    log(res.round(4).to_string(index=False))

    # 性質どうしの相関(記述)
    log('\n[性質どうしの Spearman]')
    log(pr[PROPS].corr(method='spearman').round(3).to_string())
    # 全体 AUC の上位・下位 20 通りの性質の平均(記述)
    o = pr.sort_values('all_auc')
    log('\n[全体 AUC の下位20通り・上位20通りの性質の平均]')
    log(pd.DataFrame({'low20': o.head(20)[PROPS + ['all_auc']].mean(),
                      'high20': o.tail(20)[PROPS + ['all_auc']].mean()}).round(4).to_string())
    logf.close()


if __name__ == '__main__':
    main()
