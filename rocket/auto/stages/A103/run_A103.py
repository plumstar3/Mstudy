"""
A103(AEXP-103): 予測の平均(アンサンブル)の見込みの網羅(Q-124、計算の前に plan_queue.md に記入)。

主の評価(120件・分割 0〜19)で置換 p < 0.05 だった13表現の保存済み OOF スコアから、
  - 組ごとの Spearman(分割の繰り返し・カーネルの乱数ごとに計算して平均、ラベルを使わない)
  - 参考: クラスの中の相関(各クラスの中で順位を正規化した値の Pearson)
を求め、Q-116 と同じ二値の正規の潜在モデルで、組(78)・3つ組(286)の等しい重み・最適な重みの平均の
見込みの AUC を出す。新しい学習・新しい AUC・新しい p は無い。
式の当てはまりは、実現済みの LSsum(A066)・NP_ens(A053)の観測と比べる。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A103/run_A103.py
出力: rocket/auto/outputs/A103/
"""
import itertools
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
OUT = os.path.join(AO, 'A103')

# (名前, pkl, summary の CSV, CSV の config 名, NP の変形か)
CANDS = [
    ('NP', os.path.join(O39, 'partial_NP.pkl'), os.path.join(AO, 'A096', 'summary.csv'), 'NP', True),
    ('NP_L', os.path.join(AO, 'A063', 'partial_NP_L.pkl'), os.path.join(AO, 'A063', 'summary.csv'), 'NP_L', True),
    ('NP_S', os.path.join(AO, 'A063', 'partial_NP_S.pkl'), os.path.join(AO, 'A063', 'summary.csv'), 'NP_S', True),
    ('NP_aug', os.path.join(AO, 'A092', 'partial_NP_aug.pkl'), os.path.join(AO, 'A092', 'summary.csv'), 'NP_aug', True),
    ('NP_rk', os.path.join(AO, 'A044', 'partial_NP_rk.pkl'), os.path.join(AO, 'A044', 'summary.csv'), 'NP_rk', True),
    ('NP_reg', os.path.join(AO, 'A044', 'partial_NP_reg.pkl'), os.path.join(AO, 'A044', 'summary.csv'), 'NP_reg', True),
    ('GAK_NP', os.path.join(AO, 'A096', 'partial_GAK_NP.pkl'), os.path.join(AO, 'A096', 'summary.csv'), 'GAK_NP', False),
    ('GAK_N', os.path.join(AO, 'A096', 'partial_GAK_N.pkl'), os.path.join(AO, 'A096', 'summary.csv'), 'GAK_N', False),
    ('DIU3', os.path.join(AO, 'A101', 'partial_DIU3.pkl'), os.path.join(AO, 'A101', 'auc_summary.csv'), 'DIU3', False),
    ('AMP1', os.path.join(AO, 'A101', 'partial_AMP1.pkl'), os.path.join(AO, 'A101', 'auc_summary.csv'), 'AMP1', False),
    ('NC_N', os.path.join(AO, 'A027', 'partial_NC_N.pkl'), os.path.join(AO, 'A027', 'auc_summary.csv'), 'NC_N', False),
    ('NC_Npost', os.path.join(AO, 'A028', 'partial_NC_Npost.pkl'), os.path.join(AO, 'A028', 'auc_summary.csv'), 'NC_Npost', False),
    ('MT_NP', os.path.join(AO, 'A093', 'partial_MT_NP.pkl'), os.path.join(AO, 'A093', 'summary.csv'), 'MT_NP', False),
]
NP_AUC = 0.652229


def load_S(path):
    with open(path, 'rb') as fh:
        d = pickle.load(fh)
    S = np.asarray(d['out']['S'], float)
    assert S.ndim == 3 and S.shape[1:] == (20, 120), (path, S.shape)
    return S


def corr_pair(A, B, y=None):
    """乱数 × 繰り返しごとの相関の平均。乱数が1通りなら相手のすべての乱数と組にする。"""
    na, nb = A.shape[0], B.shape[0]
    pairs = [(i, i) for i in range(na)] if na == nb else [(i, j) for i in range(na) for j in range(nb)]
    vals = []
    for i, j in pairs:
        for r in range(20):
            a, b = A[i, r], B[j, r]
            if y is None:
                vals.append(spearmanr(a, b)[0])
            else:
                cs = []
                for c in (0, 1):
                    m = y == c
                    za = norm.ppf((rankdata(a[m]) - 0.5) / m.sum())
                    zb = norm.ppf((rankdata(b[m]) - 0.5) / m.sum())
                    cs.append(np.corrcoef(za, zb)[0, 1])
                vals.append(np.mean(cs))
    return float(np.nanmean(vals))


def dprime(auc):
    return np.sqrt(2) * norm.ppf(auc)


def auc_of(d):
    return float(norm.cdf(d / np.sqrt(2)))


def predict(aucs, R):
    d = dprime(np.asarray(aucs))
    eq = d.sum() / np.sqrt(R.sum())
    try:
        opt = np.sqrt(max(d @ np.linalg.solve(R, d), 0.0))
    except np.linalg.LinAlgError:
        opt = np.nan
    return auc_of(eq), auc_of(opt)


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n')
        logf.flush()

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定と違う。止めて報告する')
    y = meta.y.values
    log('A103  設定は plan_queue.md の Q-124(新しい学習・AUC・p なし)')

    names, S, auc, isvar = [], {}, {}, {}
    for nm, pk, cs, cfg, v in CANDS:
        S[nm] = load_S(pk)
        sm = pd.read_csv(cs, encoding='utf-8-sig')
        auc[nm] = float(sm.loc[sm.config == cfg, 'auc'].iloc[0])
        isvar[nm] = v
        names.append(nm)
        log(f'  {nm:9s} S {S[nm].shape}  AUC {auc[nm]:.4f}  NP の変形 {v}')
    assert abs(auc['NP'] - NP_AUC) < 1e-6

    K = len(names)
    Rs = np.eye(K)
    Rw = np.eye(K)
    for a, b in itertools.combinations(range(K), 2):
        Rs[a, b] = Rs[b, a] = corr_pair(S[names[a]], S[names[b]])
        Rw[a, b] = Rw[b, a] = corr_pair(S[names[a]], S[names[b]], y)
    pd.DataFrame(Rs, index=names, columns=names).to_csv(os.path.join(OUT, 'corr_spearman.csv'), encoding='utf-8-sig')
    pd.DataFrame(Rw, index=names, columns=names).to_csv(os.path.join(OUT, 'corr_within_class.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの Spearman(主)]\n' + pd.DataFrame(Rs, index=names, columns=names).round(2).to_string())
    log('\n[クラスの中の相関(参考)]\n' + pd.DataFrame(Rw, index=names, columns=names).round(2).to_string())
    for chk in (('DIU3', 'NP', 0.521), ('GAK_NP', 'NP', 0.552)):
        i, j = names.index(chk[0]), names.index(chk[1])
        log(f'  照合: {chk[0]}~{chk[1]} {Rs[i, j]:.3f}(report の値 {chk[2]})')

    # ---------------- 式の当てはまりの確認
    log('\n[式の当てはまり(実現済みの組み合わせ)]')
    cal = []
    i, j = names.index('NP_L'), names.index('NP_S')
    for lab, R in (('Spearman', Rs), ('クラスの中', Rw)):
        e, o = predict([auc['NP_L'], auc['NP_S']], R[np.ix_([i, j], [i, j])])
        cal.append({'combo': 'LSsum(NP_L + NP_S、A066)', 'corr': lab, 'obs': 0.691514, 'pred_eq': e, 'pred_opt': o,
                    'diff_eq': 0.691514 - e})
    Snp = S['NP']
    Rseed_s = np.eye(10)
    Rseed_w = np.eye(10)
    for a, b in itertools.combinations(range(10), 2):
        Rseed_s[a, b] = Rseed_s[b, a] = corr_pair(Snp[a:a + 1], Snp[b:b + 1])
        Rseed_w[a, b] = Rseed_w[b, a] = corr_pair(Snp[a:a + 1], Snp[b:b + 1], y)
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        sd = sorted(pickle.load(fh)['out']['seed'], key=lambda r: r['seed'])
    seed_aucs = np.array([float(r['all_auc']) for r in sd])
    assert len(seed_aucs) == 10 and abs(seed_aucs.mean() - auc['NP']) < 1e-6
    for lab, R in (('Spearman', Rseed_s), ('クラスの中', Rseed_w)):
        e, o = predict(seed_aucs, R)
        cal.append({'combo': 'NP_ens(NP の乱数0〜9 の和、A053)', 'corr': lab, 'obs': 0.651655, 'pred_eq': e,
                    'pred_opt': o, 'diff_eq': 0.651655 - e})
    log(f'  NP の乱数どうしの Spearman の平均 {Rseed_s[np.triu_indices(10, 1)].mean():.3f}')
    cal = pd.DataFrame(cal)
    cal.to_csv(os.path.join(OUT, 'calibration.csv'), index=False, encoding='utf-8-sig')
    log(cal.round(4).to_string(index=False))

    # ---------------- 網羅
    rows = []
    for k in (2, 3):
        for comb in itertools.combinations(range(K), k):
            nms = [names[c] for c in comb]
            a = [auc[n] for n in nms]
            es, os_ = predict(a, Rs[np.ix_(comb, comb)])
            ew, ow = predict(a, Rw[np.ix_(comb, comb)])
            rows.append({'k': k, 'combo': ' + '.join(nms), 'has_NP': 'NP' in nms,
                         'only_NP_variants': all(isvar[n] for n in nms),
                         'mean_corr_s': Rs[np.ix_(comb, comb)][np.triu_indices(k, 1)].mean(),
                         'pred_eq_s': es, 'pred_opt_s': os_, 'pred_eq_w': ew, 'pred_opt_w': ow,
                         'gain_eq_s': es - NP_AUC, 'gain_eq_w': ew - NP_AUC})
    res = pd.DataFrame(rows).sort_values('pred_eq_s', ascending=False)
    res.to_csv(os.path.join(OUT, 'ensemble_predictions.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[網羅] 組 {int((res.k == 2).sum())}・3つ組 {int((res.k == 3).sum())}')
    thr = NP_AUC + 0.02
    for lab, col in (('Spearman(主)', 'pred_eq_s'), ('クラスの中(参考)', 'pred_eq_w')):
        hit = res[res[col] >= thr]
        log(f'  {lab}: 等しい重みの見込み ≥ {thr:.3f} の組 {len(hit)}(NP の変形だけ {int(hit.only_NP_variants.sum())}、'
            f'それ以外 {int((~hit.only_NP_variants).sum())})')
    log('\n[等しい重みの見込みの上位15(Spearman)]')
    log(res.head(15)[['combo', 'only_NP_variants', 'mean_corr_s', 'pred_eq_s', 'pred_opt_s', 'pred_eq_w']].round(4)
        .to_string(index=False))
    nv = res[~res.only_NP_variants]
    log('\n[NP の変形だけでない組の上位10(Spearman)]')
    log(nv.head(10)[['combo', 'mean_corr_s', 'pred_eq_s', 'pred_opt_s', 'pred_eq_w', 'pred_opt_w']].round(4)
        .to_string(index=False))
    nv_w = nv.sort_values('pred_eq_w', ascending=False)
    log('\n[NP の変形だけでない組の上位5(クラスの中)]')
    log(nv_w.head(5)[['combo', 'pred_eq_s', 'pred_eq_w', 'pred_opt_w']].round(4).to_string(index=False))
    log(f'\n  最適な重み(Spearman)の最大: {res.pred_opt_s.max():.4f}({res.loc[res.pred_opt_s.idxmax(), "combo"]})、'
        f'NP の変形だけでない組の最大 {nv.pred_opt_s.max():.4f}({nv.loc[nv.pred_opt_s.idxmax(), "combo"]})')

    # ---------------- 必要な相関
    log('\n[NP と等しい重みで組んで +0.02・+0.06 を得るのに必要な相手の相関(記述)]')
    need = []
    dn = dprime(NP_AUC)
    for a2 in (0.60, 0.62, 0.65):
        d2 = dprime(a2)
        for g in (0.02, 0.06):
            target = dprime(NP_AUC + g)
            # (dn + d2) / sqrt(2 + 2ρ) = target → ρ = ((dn + d2)/target)^2 / 2 − 1
            rho = ((dn + d2) / target) ** 2 / 2 - 1
            need.append({'partner_auc': a2, 'gain': g, 'rho_needed': rho})
    need = pd.DataFrame(need)
    need.to_csv(os.path.join(OUT, 'rho_needed.csv'), index=False, encoding='utf-8-sig')
    log(need.round(3).to_string(index=False))
    logf.close()


if __name__ == '__main__':
    main()
