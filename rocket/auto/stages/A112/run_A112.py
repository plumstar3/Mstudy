"""
A112(AEXP-112): NP・MIL_GB・TDA_NP の予測の平均の見込み(Q-133、計算の前に plan_queue.md に記入)。

主: A103 と同じ二値の正規の潜在モデルの式で、3つ組 NP + MIL_GB + TDA_NP とその3つの組の等しい重みの見込み。
記述1: MIL_GB・TDA_NP を A103 の13候補に足した網羅(MIL_GB か TDA_NP を含む組・3つ組)。
記述2: 保存スコアを各テスト fold の中で手法ごとに z 化(ラベルを使わない)して等しい重みで平均した
       実現の AUC(fold の AUC の平均。NP は乱数ごとに組み、乱数の平均)。分割 0〜19 と 20〜39。置換なし・p なし。
新しい学習・新しい p は無い。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A112/run_A112.py
出力: rocket/auto/outputs/A112/
"""
import itertools
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A103'))
import run_A103 as a103  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
OUT = os.path.join(AO, 'A112')
NP_AUC = a103.NP_AUC
THR = NP_AUC + 0.02
MAIN = ['NP', 'MIL_GB', 'TDA_NP']
SAVED = {0: {'NP': 0.652229, 'MIL_GB': 0.646406, 'TDA_NP': 0.646309},
         20: {'NP': 0.653, 'MIL_GB': 0.649, 'TDA_NP': 0.637}}


def load_scores(seed0):
    if seed0 == 0:
        S = {'NP': a103.load_S(os.path.join(O39, 'partial_NP.pkl')),
             'MIL_GB': np.load(os.path.join(AO, 'A108', 'scores_MIL_GB.npy')),
             'TDA_NP': np.load(os.path.join(AO, 'A110', 'scores_TDA_NP.npy'))}
    else:
        with open(os.path.join(AO, 'A100', 'partial_NP_sp20.pkl'), 'rb') as fh:
            S = {'NP': np.asarray(pickle.load(fh)['out']['S'], float)}
        S['MIL_GB'] = np.load(os.path.join(AO, 'A109', 'scores_MIL_GB_sp20.npy'))
        S['TDA_NP'] = np.load(os.path.join(AO, 'A111', 'scores_TDA_NP_sp20.npy'))
    for k, v in S.items():
        assert v.ndim == 3 and v.shape[1:] == (20, 120) and not np.isnan(v).any(), (k, v.shape)
    return S


def fold_auc(Ssel, y, sp):
    """Ssel: 名前 → (20, 120) の1つの乱数のスコア。各 fold で z 化して平均した AUC の fold 平均。"""
    vals = []
    for r, f, tr, te in sp:
        zs = []
        for v in Ssel.values():
            s = v[r, te]
            zs.append((s - s.mean()) / s.std())
        vals.append(roc_auc_score(y[te], np.mean(zs, axis=0)))
    return float(np.mean(vals))


def realized(S, names, y, sp):
    nseed = max(S[n].shape[0] for n in names)
    aucs = []
    for k in range(nseed):
        Ssel = {n: S[n][k if S[n].shape[0] > 1 else 0] for n in names}
        aucs.append(fold_auc(Ssel, y, sp))
    return float(np.mean(aucs))


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n')
        logf.flush()

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok_a = len(meta) == 120 and int(meta.y.sum()) == 61
    log('A112  設定は plan_queue.md の Q-133(新しい学習・p なし)')
    log(f'  確認 (a) 件数 120・多収 61: {ok_a}')
    if not ok_a:
        raise SystemExit('件数・クラスの数が想定と違う。止めて報告する')
    y = meta.y.values.astype(int)

    # ---------------- 確認 (b) と記述2(実現値)
    real_rows = []
    S0 = None
    for seed0 in (0, 20):
        sp = make_splits(y, meta.muniCd.values, 5, 20, seed0)
        S = load_scores(seed0)
        if seed0 == 0:
            S0 = S
        for n in MAIN:
            a = realized(S, [n], y, sp)
            ok = abs(a - SAVED[seed0][n]) <= 0.001
            log(f'  確認 (b) 分割 {seed0}〜{seed0 + 19} {n:7s} 計算し直し {a:.4f} 保存値 {SAVED[seed0][n]:.4f}  {ok}')
            if not ok:
                raise SystemExit('保存値と合わない。止めて報告する')
            real_rows.append({'split_seed0': seed0, 'combo': n, 'k': 1, 'realized_auc': a})
        for k in (2, 3):
            for comb in itertools.combinations(MAIN, k):
                a = realized(S, list(comb), y, sp)
                real_rows.append({'split_seed0': seed0, 'combo': ' + '.join(comb), 'k': k, 'realized_auc': a})
    real = pd.DataFrame(real_rows)
    real['gain_vs_NP_same_split'] = real.realized_auc - real.split_seed0.map(
        {s: real[(real.split_seed0 == s) & (real.combo == 'NP')].realized_auc.iloc[0] for s in (0, 20)})

    # ---------------- 相関(A103 と同じ corr_pair)と主の見込み
    cands = {nm: (pk, cs, cfg, v) for nm, pk, cs, cfg, v in a103.CANDS}
    names = list(cands) + ['MIL_GB', 'TDA_NP']
    S = {nm: a103.load_S(cands[nm][0]) for nm in cands}
    S['MIL_GB'], S['TDA_NP'] = S0['MIL_GB'], S0['TDA_NP']
    auc, isvar = {}, {}
    for nm in cands:
        sm = pd.read_csv(cands[nm][1], encoding='utf-8-sig')
        auc[nm] = float(sm.loc[sm.config == cands[nm][2], 'auc'].iloc[0])
        isvar[nm] = cands[nm][3]
    auc['MIL_GB'], auc['TDA_NP'] = SAVED[0]['MIL_GB'], SAVED[0]['TDA_NP']
    isvar['MIL_GB'] = isvar['TDA_NP'] = False
    K = len(names)
    Rs = np.eye(K)
    Rw = np.eye(K)
    for a, b in itertools.combinations(range(K), 2):
        Rs[a, b] = Rs[b, a] = a103.corr_pair(S[names[a]], S[names[b]])
        Rw[a, b] = Rw[b, a] = a103.corr_pair(S[names[a]], S[names[b]], y)
    pd.DataFrame(Rs, index=names, columns=names).to_csv(os.path.join(OUT, 'corr_spearman.csv'), encoding='utf-8-sig')
    pd.DataFrame(Rw, index=names, columns=names).to_csv(os.path.join(OUT, 'corr_within_class.csv'), encoding='utf-8-sig')
    idx = [names.index(n) for n in MAIN]
    log('\n[主の3手法の OOF スコアの Spearman(A103 の方法)]\n'
        + pd.DataFrame(Rs[np.ix_(idx, idx)], index=MAIN, columns=MAIN).round(3).to_string())
    log('[クラスの中の相関(参考)]\n' + pd.DataFrame(Rw[np.ix_(idx, idx)], index=MAIN, columns=MAIN).round(3).to_string())

    rows = []
    for k in (2, 3):
        for comb in itertools.combinations(range(K), k):
            nms = [names[c] for c in comb]
            if 'MIL_GB' not in nms and 'TDA_NP' not in nms:
                continue
            a = [auc[n] for n in nms]
            es, os_ = a103.predict(a, Rs[np.ix_(comb, comb)])
            ew, ow = a103.predict(a, Rw[np.ix_(comb, comb)])
            rows.append({'k': k, 'combo': ' + '.join(nms), 'main': set(nms) <= set(MAIN), 'has_NP_S': 'NP_S' in nms,
                         'only_NP_variants': all(isvar[n] for n in nms),
                         'mean_corr_s': Rs[np.ix_(comb, comb)][np.triu_indices(k, 1)].mean(),
                         'pred_eq_s': es, 'pred_opt_s': os_, 'pred_eq_w': ew, 'pred_opt_w': ow,
                         'gain_eq_s': es - NP_AUC})
    res = pd.DataFrame(rows).sort_values('pred_eq_s', ascending=False)
    res.to_csv(os.path.join(OUT, 'ensemble_predictions.csv'), index=False, encoding='utf-8-sig')

    log('\n[主: NP・MIL_GB・TDA_NP の組と3つ組の見込み(等しい重み、Spearman)]')
    mres = res[res.main].copy()
    rk = real[real.split_seed0 == 0].set_index('combo').realized_auc
    rk20 = real[real.split_seed0 == 20].set_index('combo').realized_auc
    mres['realized_sp0'] = mres.combo.map(rk)
    mres['realized_sp20'] = mres.combo.map(rk20)
    mres['realized_minus_pred_sp0'] = mres.realized_sp0 - mres.pred_eq_s
    log(mres[['combo', 'mean_corr_s', 'pred_eq_s', 'pred_opt_s', 'pred_eq_w', 'realized_sp0', 'realized_sp20',
              'realized_minus_pred_sp0']].round(4).to_string(index=False))
    mres.to_csv(os.path.join(OUT, 'main_combos.csv'), index=False, encoding='utf-8-sig')

    log('\n[記述2: 実現した平均の AUC(fold の中で z 化、置換なし・p なし)]')
    log(real.round(4).to_string(index=False))
    real.to_csv(os.path.join(OUT, 'realized.csv'), index=False, encoding='utf-8-sig')

    tri = mres[mres.k == 3].iloc[0]
    e = tri.pred_eq_s
    r0, r20 = tri.realized_sp0, tri.realized_sp20
    if e >= THR and r0 >= THR and r20 >= THR:
        rd = 1
    elif e >= THR:
        rd = 2
    else:
        rd = 3
    log(f'\n  3つ組の見込み {e:.4f}(基準 {THR:.4f})、実現 分割0〜19 {r0:.4f}・20〜39 {r20:.4f} → 読み方 {rd}')

    log(f'\n[記述1: MIL_GB か TDA_NP を含む組 {int((res.k == 2).sum())}・3つ組 {int((res.k == 3).sum())}]')
    hit = res[res.pred_eq_s >= THR]
    log(f'  見込み ≥ {THR:.3f}: {len(hit)}(NP_S を含む {int(hit.has_NP_S.sum())}、含まない {int((~hit.has_NP_S).sum())})')
    log('  NP_S を含まない上位10:\n' + res[~res.has_NP_S].head(10)[
        ['combo', 'mean_corr_s', 'pred_eq_s', 'pred_opt_s', 'pred_eq_w']].round(4).to_string(index=False))
    log(f'  最適な重み(Spearman)の最大(NP_S を含まない): {res[~res.has_NP_S].pred_opt_s.max():.4f}'
        f'({res[~res.has_NP_S].sort_values("pred_opt_s").combo.iloc[-1]})')
    logf.close()


if __name__ == '__main__':
    main()
