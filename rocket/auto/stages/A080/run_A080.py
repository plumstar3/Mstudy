"""
A080(AEXP-080): 同じスコアでラベルの付け方だけを「2圃場の層の上下」にしたときの全体 AUC(Q-100、計算の前に plan_queue.md に記入)。
記述のみ・置換なし・学習なし。105件(確認用)は読まない。

段階39 の NP の保存 OOF スコア S(乱数10 × 繰り返し20 × 120件)を件ごとに平均した s_i を固定し、
  主  S_pair: 各市町村×年(2件以上)から2件を無作為に選び、収量の高い方を1とした擬似ラベルでの全体 AUC(2000回)
  併記 S_orig: 同じ件で元のラベルのままの全体 AUC、W_pair: ペアの中で収量の高い方のスコアが高い割合
  参考 S_tri: 3件以上の集団から3件(中央を除く)、2件の集団は2件
  参考 全ペアの向きの一致率を相対収量の差の3分位ごとに

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A080/run_A080.py
出力: rocket/auto/outputs/A080/
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
from src.evaluation import make_splits  # noqa: E402

D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A080')
N_DRAW = 2000
AUC_105 = 0.522  # EXP-056 の H3(docs/experiments.md の転記。105件は読まない)


def pair_labels(idx, yld, fid):
    """選んだ件(同じ集団)の中で、収量の上下で 1/0。3件なら中央は -1(除く)。同じ収量は field_id の小さい方を上に。"""
    order = sorted(idx, key=lambda i: (-yld[i], fid[i]))
    lab = {order[0]: 1, order[-1]: 0}
    for i in order[1:-1]:
        lab[i] = -1
    return lab


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('A080  設定は plan_queue.md の Q-100')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y, muni = meta.y.values, meta.muniCd.values
    yld, fid, grp = meta['yield'].values, meta.field_id.values, meta.muniyear.values
    assert np.all(np.isfinite(yld))

    saved = pickle.load(open(os.path.join(O39, 'partial_NP.pkl'), 'rb'))
    per = pd.DataFrame(saved['out']['seed'])
    S = np.asarray(saved['out']['S'])
    log(f'  S の形 {S.shape}(乱数, 繰り返し, 件)')
    assert S.shape[2] == 120 and np.all(np.isfinite(S))

    # 確認: 保存 OOF から fold の AUC の平均を出し直すと段階39 の保存値と一致
    sp = make_splits(y, muni, 5, 20, 0)
    re = []
    for si in range(S.shape[0]):
        re.append(np.mean([roc_auc_score(y[te], S[si, r, te]) for r, f, tr, te in sp]))
    ok = np.allclose(re, per.sort_values('seed').all_auc.values, rtol=0, atol=1e-9)
    auc_fold = float(np.mean(re))
    log(f'  確認 fold の AUC の平均(乱数0〜9)を出し直すと保存値と一致: {ok}(平均 {auc_fold:.4f})')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')

    s = S.mean(axis=(0, 1))
    R0 = roc_auc_score(y, s)
    log(f'  基準 R0(平均スコア s_i、120件・元のラベル、全体をまとめた AUC) {R0:.4f}')
    # 元のラベルと収量の上下の整合(各集団で多収の収量 > 低収の収量のはず)
    groups = {g: np.where(grp == g)[0] for g in pd.unique(grp)}
    bad = 0
    for g, ix in groups.items():
        if len(set(y[ix])) == 2 and yld[ix][y[ix] == 1].min() < yld[ix][y[ix] == 0].max():
            bad += 1
    sizes = pd.Series({g: len(ix) for g, ix in groups.items()})
    log(f'  集団 {len(groups)} 個(大きさ {sizes.min()}〜{sizes.max()}、2件以上 {(sizes >= 2).sum()} 個)。'
        f'元のラベルが収量の上下と食い違う集団 {bad} 個')

    rng = np.random.default_rng(100)
    rows = []
    for b in range(N_DRAW):
        rec = {'draw': b}
        for mode in ('pair', 'tri'):
            ids, labs, conc = [], [], []
            for g, ix in groups.items():
                if len(ix) < 2:
                    continue
                k = 2 if mode == 'pair' or len(ix) < 3 else 3
                pick = rng.choice(ix, size=k, replace=False)
                lab = pair_labels(list(pick), yld, fid)
                for i in pick:
                    if lab[i] >= 0:
                        ids.append(i)
                        labs.append(lab[i])
                hi = [i for i in pick if lab[i] == 1][0]
                lo = [i for i in pick if lab[i] == 0][0]
                conc.append(1.0 if s[hi] > s[lo] else (0.5 if s[hi] == s[lo] else 0.0))
            ids, labs = np.array(ids), np.array(labs)
            rec[f'S_{mode}'] = roc_auc_score(labs, s[ids])
            rec[f'W_{mode}'] = float(np.mean(conc))
            yo = y[ids]
            rec[f'S_orig_{mode}'] = roc_auc_score(yo, s[ids]) if len(set(yo)) == 2 else np.nan
            rec[f'agree_{mode}'] = float(np.mean(yo == labs))
            rec[f'n_{mode}'] = len(ids)
        rows.append(rec)
    dr = pd.DataFrame(rows)
    dr.to_csv(os.path.join(OUT, 'draws.csv'), index=False, encoding='utf-8-sig')

    def q(v):
        v = v.dropna()
        return f'{v.mean():.4f} [{v.quantile(.025):.4f}, {v.quantile(.975):.4f}]'

    log('\n[2000回の平均 [2.5%, 97.5%]]')
    for c in ['S_pair', 'S_orig_pair', 'W_pair', 'agree_pair', 'n_pair', 'S_tri', 'S_orig_tri', 'W_tri', 'agree_tri', 'n_tri']:
        log(f'  {c:<12} {q(dr[c])}')
    d_lab = (dr.S_orig_pair - dr.S_pair).dropna()
    frac_le = float((dr.S_pair <= AUC_105).mean())
    m = dr.S_pair.mean()
    reading = 1 if m <= 0.56 else (2 if m >= 0.61 else 3)
    log(f'  S_orig_pair − S_pair(ラベルの定義の分) {d_lab.mean():+.4f} [{d_lab.quantile(.025):+.4f}, {d_lab.quantile(.975):+.4f}]')
    log(f'  S_pair ≤ {AUC_105}(EXP-056 の H3)の割合 {frac_le:.3f}')
    log(f'  事前の読み方 → {reading}(S_pair の平均 {m:.4f})')

    # 参考 (b): 集団の中のすべてのペアの向きの一致率を、相対収量の差の3分位ごとに
    pr = []
    for g, ix in groups.items():
        for a in range(len(ix)):
            for c in range(a + 1, len(ix)):
                i, j = ix[a], ix[c]
                hi, lo = (i, j) if (yld[i], -fid[i]) > (yld[j], -fid[j]) else (j, i)
                pr.append({'muniyear': g, 'hi': fid[hi], 'lo': fid[lo], 'gap': np.log(yld[hi] / yld[lo]),
                           'same_label': int(y[hi] == y[lo]),
                           'conc': 1.0 if s[hi] > s[lo] else (0.5 if s[hi] == s[lo] else 0.0)})
    pr = pd.DataFrame(pr)
    pr['gap_tertile'] = pd.qcut(pr.gap, 3, labels=['T1(小)', 'T2', 'T3(大)'])
    pr.to_csv(os.path.join(OUT, 'pairs_all.csv'), index=False, encoding='utf-8-sig')
    tab = pr.groupby('gap_tertile', observed=True).agg(n=('conc', 'size'), gap_min=('gap', 'min'), gap_max=('gap', 'max'),
                                                       conc=('conc', 'mean'), same_label=('same_label', 'mean'))
    tab2 = pr.groupby('same_label').agg(n=('conc', 'size'), conc=('conc', 'mean'), gap_med=('gap', 'median'))
    log('\n[参考 (b) 集団の中のすべてのペア: 収量の高い方のスコアが高い割合]\n' + tab.round(4).to_string())
    log(f'  全ペア {len(pr)} 組: {pr.conc.mean():.4f}')
    log('  元のラベルが同じペア(1)/違うペア(0)\n' + tab2.round(4).to_string())
    tab.to_csv(os.path.join(OUT, 'pairs_by_gap.csv'), encoding='utf-8-sig')

    summ = {'auc_fold_stage39': auc_fold, 'R0_pooled': R0, 'auc_105_ref': AUC_105, 'n_groups': len(groups),
            'S_pair_mean': m, 'S_pair_lo': dr.S_pair.quantile(.025), 'S_pair_hi': dr.S_pair.quantile(.975),
            'S_orig_pair_mean': dr.S_orig_pair.mean(), 'W_pair_mean': dr.W_pair.mean(),
            'agree_pair_mean': dr.agree_pair.mean(), 'd_label_mean': d_lab.mean(),
            'd_label_lo': d_lab.quantile(.025), 'd_label_hi': d_lab.quantile(.975),
            'frac_S_pair_le_0522': frac_le, 'S_tri_mean': dr.S_tri.mean(), 'S_orig_tri_mean': dr.S_orig_tri.mean(),
            'W_tri_mean': dr.W_tri.mean(), 'pairs_all_conc': pr.conc.mean(), 'reading': reading}
    pd.DataFrame([summ]).to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + pd.Series(summ).to_string())
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
