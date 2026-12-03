"""
A016(AEXP-016): NP の値の分布の要約 + LR(Q-025、レビュー 2026-12-03 §6-1)。

AEXP-014・015 で、NP の時間の並びを壊しても MiniRocket は 0.60〜0.63 を出した。一方、圃場の平均だけの LR
(AEXP-009・012)は 0.40 前後。順序に依らない固定の少数の要約で識別力が出るかを見る。
m = −NP を NP < 0 の日だけで使う(ラベルは使わない変換)。
  Q7     m の 10・25・50・75・90% 分位点、0でない日の数 n_nz、m の和 → StandardScaler → LR(C = 1)  (主)
  Q5     分位点5個だけ → 同じ LR  (参考)
  SortR  NP_sort(59個を小さい順)→ StandardScaler(with_mean=False) → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)  (参考)
評価: 120件、make_splits(y, muniCd, 5, 20, 0)、置換は市町村×年の中で1000回(AEXP-009・012 と同じ置換)。
差: Q7 − NP(段階39)、Q7 − NP_sort(AEXP-014)、SortR − NP_sort、Q7 − S_np(AEXP-009)を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A016/run_A016.py --part trial   (置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A016/run_A016.py --part main    (本番)
出力: rocket/auto/outputs/A016/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402
from src.evaluation import evaluate, make_splits  # noqa: E402

s38, s6, s13, s27, s12, s5 = a9.s38, a9.s6, a9.s13, a9.s27, a9.s12, a9.s5
D39 = a9.D39
A014_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A014')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A016')
QCOLS = ['q10', 'q25', 'q50', 'q75', 'q90']
LRFEATS = {'Q7': QCOLS + ['n_nz', 'sum_m'], 'Q5': QCOLS}
a9.FEATS.update(LRFEATS)
MAIN = ['Q7', 'Q5', 'SortR']


def build_features(meta, log):
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert (m39.field_id.values == meta.field_id.values).all() and (m39.year.values == meta.year.values).all()
    assert (NP <= 0).all()
    rows = []
    for v in NP:
        m = -v[v < 0]
        rows.append(dict(zip(QCOLS, np.quantile(m, [.1, .25, .5, .75, .9]))) | {'n_nz': len(m), 'sum_m': m.sum()})
    f = pd.DataFrame(rows)
    srt = np.sort(NP, axis=1)
    s14 = np.load(os.path.join(ROCKET_DIR, 'auto', 'data', 'A014', 'NP_sort_X.npy')).reshape(len(NP), -1)
    ok = np.array_equal(srt, s14)
    log(f'  特徴量: 0でない日 {f.n_nz.min()}〜{f.n_nz.max()} 日。NP_sort が AEXP-014 の入力と一致 {ok}')
    assert ok
    return f, srt


def run_ridge(name, F, meta, sp, P, log, out_dir):
    """標準化 → RidgeNTrain(MiniRocket を通さない)。置換は段階12 の一括 Ridge(観測は sklearn と照合)。"""
    y = meta.y.values
    ps = s13.perm_sets('median', meta, P)
    t0 = time.time()
    feats = []
    for r, f, tr, te in sp:
        sc = StandardScaler(with_mean=False).fit(F[tr])
        feats.append((sc.transform(F[tr]), sc.transform(F[te])))
    decs, n_redo = s12.m_decisions(feats, y, sp, ps[0])
    obs, null = s13.analyse(decs, meta, sp, ps)
    ref = evaluate(make_pipeline(StandardScaler(with_mean=False), s6.RidgeNTrain()), F, y, sp)
    s13.check_obs(name, obs, ref, log)
    np.save(os.path.join(out_dir, f'null_{name}.npy'), null['all'])
    S = np.full((s6.N_REPEATS, len(y)), np.nan)
    for (r, f, tr, te), d in zip(sp, decs):
        S[r, te] = d[0]
    alphas = np.array([s6.RidgeNTrain().fit(Ftr, y[tr]).alpha_ / len(tr) for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats)])
    row = {'config': name, 'features': 'NP_sort 59個', 'n': len(y), 'n_perm': P,
           'alpha_top_frac': float(np.mean(np.isclose(alphas, 1000)))}
    for met, j, v in [('auc', 1, ref.auc.mean()), ('bacc', 0, ref.bacc.mean())]:
        nl = null['all'][:, j]
        row.update({met: v, f'{met}_null_q95': np.nanquantile(nl, .95), f'p_{met}': (1 + np.sum(nl >= v)) / (1 + P)})
    for t in ('W', 'B'):
        v = np.nanmean(obs[t][0])
        nl = null[t]
        row.update({t: v, f'{t}_null_q95': np.nanquantile(nl, .95), f'p_{t}': (1 + np.sum(nl >= v)) / (1 + P)})
    log(f'  {name}: 全体 AUC {row["auc"]:.3f}(q95 {row["auc_null_q95"]:.3f}、p = {row["p_auc"]:.4f})  bacc {row["bacc"]:.3f}  '
        f'W {row["W"]:.3f} / B {row["B"]:.3f}  alpha 上限 {row["alpha_top_frac"]:.2f}  学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    return row, {'S': np.repeat(S[None], 10, axis=0)}


def low_side(null, v):
    return (1 + np.sum(null <= v)) / (1 + len(null))


def part_eval(log, out_dir, P, n_boot):
    log(f'\n==== 評価(置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s12.N_JOBS = s13.N_JOBS
    meta, fs = a9.load_data(log)
    f, srt = build_features(meta, log)
    f.assign(field_id=meta.field_id.values, year=meta.year.values, y=meta.y.values).to_csv(
        os.path.join(out_dir, 'field_features.csv'), index=False, encoding='utf-8-sig')
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    y = meta.y.values
    g = meta.muniyear.values
    log('  [記述] 特徴量と y(Spearman 120件 / 層内の正規化順位の Pearson / 多収・低収の平均)')
    desc = []
    uy = pd.Series(y.astype(float)).groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
    for c in QCOLS + ['n_nz', 'sum_m']:
        u = f[c].groupby(g).transform(lambda s: (s.rank() - 0.5) / len(s))
        d = {'feature': c, 'spearman': stats.spearmanr(f[c], y)[0], 'within_rank_r': np.corrcoef(u, uy)[0, 1],
             'mean_high': f[c][y == 1].mean(), 'mean_low': f[c][y == 0].mean()}
        desc.append(d)
        log(f'    {c}: {d["spearman"]:+.3f} / {d["within_rank_r"]:+.3f}  (多収 {d["mean_high"]:.5f}、低収 {d["mean_low"]:.5f})')
    pd.DataFrame(desc).to_csv(os.path.join(out_dir, 'feature_desc.csv'), index=False, encoding='utf-8-sig')
    cr = f.corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'feature_corr.csv'), encoding='utf-8-sig')
    log('  特徴量どうしの Spearman:\n' + cr.round(2).to_string())

    res = {'NP': a9.load_np(meta, sp, log)}
    with open(os.path.join(A014_OUT, 'partial_NP_sort.pkl'), 'rb') as fh:
        sv = pickle.load(fh)
    assert sv['tag']['n'] == len(meta) and sv['tag']['seeds'] == list(range(10))
    res['NP_sort'] = {'S': sv['out']['S']}
    rows = []
    for nm in ['Q7', 'Q5']:
        row, out = a9.run_lr(nm, f[LRFEATS[nm]].to_numpy(float), meta, sp, P, log, out_dir)
        rows.append(row)
        res[nm] = out
    row, out = run_ridge('SortR', srt, meta, sp, P, log, out_dir)
    rows.append(row)
    res['SortR'] = out
    for row in rows:
        nl = np.load(os.path.join(out_dir, f'null_{row["config"]}.npy'))[:, 1]
        row.update({'p_auc_low': low_side(nl, row['auc']), 'auc_null_mean': np.nanmean(nl), 'auc_null_q05': np.nanquantile(nl, .05)})
        log(f'    {row["config"]}: 下側 p {row["p_auc_low"]:.4f}、帰無の平均 {row["auc_null_mean"]:.3f}、5%点 {row["auc_null_q05"]:.3f}')
    # AEXP-009 の S_np を計算し直す(差の比較用)
    S = np.full((s6.N_REPEATS, len(y)), np.nan)
    Fnp = fs[['NP']].to_numpy(float)
    for r, fo, tr, te in sp:
        S[r, te] = s5.lr().fit(Fnp[tr], y[tr]).decision_function(Fnp[te])
    res['S_np'] = {'S': np.repeat(S[None], 10, axis=0)}
    s9 = pd.read_csv(os.path.join(a9.OUT_MAIN, 'auc_summary.csv'), encoding='utf-8-sig')
    from sklearn.metrics import roc_auc_score
    v2 = np.nanmean([roc_auc_score(y[te], S[r, te]) for r, fo, tr, te in sp])
    v9 = float(s9.loc[s9.config == 'S_np', 'auc'].iloc[0])
    log(f'  AEXP-009 の S_np を計算し直した AUC {v2:.6f}(保存値 {v9:.6f})')
    assert abs(v2 - v9) < 1e-9
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    # 差
    Cs, N0 = {}, None
    for nm in ['NP', 'NP_sort', 'S_np'] + MAIN:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn if N0 is None else N0
        assert np.array_equal(Nn, N0)
        Cs[nm] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    r = {x['metric']: x for x in res['NP']['summary']}
    sv_sum = {x['metric']: x for x in sv['out']['summary']}
    fm = {'NP': r['all_auc']['mean'], 'NP_sort': sv_sum['all_auc']['mean'], 'S_np': v9, **{rw['config']: rw['auc'] for rw in rows}}
    log(f'  参照: NP {fm["NP"]:.4f}、NP_sort {fm["NP_sort"]:.4f}、S_np {fm["S_np"]:.4f}')
    pairs = [('Q7', 'NP'), ('Q7', 'NP_sort'), ('SortR', 'NP_sort'), ('Q7', 'S_np'), ('Q5', 'NP_sort'), ('SortR', 'NP')]
    drows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        drows.append({'comparison': f'{a} − {b}', 'point_fold_mean': fm[a] - fm[b], 'point_pooled_pairs': pooled[a] - pooled[b],
                      'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(),
                      'n_boot': n_boot, 'note': '事前' if (a, b) in pairs[:4] else '記述'})
    dd = pd.DataFrame(drows)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ]')
    log(sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))


def part_coef(log, out_dir):
    """探索(事後、記述のみ・置換なし): SortR の係数を順位の位置ごとに。fold ごとの係数(標準化後、元の尺度に戻したもの)の平均。"""
    meta, fs = a9.load_data(log)
    f, srt = build_features(meta, log)
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    B, A = [], []
    for r, fo, tr, te in sp:
        m = make_pipeline(StandardScaler(with_mean=False), s6.RidgeNTrain()).fit(srt[tr], y[tr])
        sc, rd = m[0], m[-1]
        B.append(rd.clf_.coef_[0] / sc.scale_)
        A.append(rd.alpha_ / len(tr))
    B = np.array(B)
    k = np.arange(1, srt.shape[1] + 1)
    nzfrac = (srt != 0).mean(0)
    hi, lo = srt[y == 1].mean(0), srt[y == 0].mean(0)
    df = pd.DataFrame({'rank': k, 'coef_mean': B.mean(0), 'coef_frac_pos': (B > 0).mean(0), 'frac_nonzero': nzfrac,
                       'mean_high': hi, 'mean_low': lo})
    df.to_csv(os.path.join(out_dir, 'sortr_coef.csv'), index=False, encoding='utf-8-sig')
    log(f'  alpha/n の中央値 {np.median(A):.3g}')
    log('  順位(1 = 最も大きい減少)ごと: 係数の平均(元の尺度。負 = 大きく減るほど多収側)、正の fold の割合、0でない割合、多収・低収の平均')
    log(df.round(5).to_string(index=False))
    for a, b in [(1, 5), (6, 10), (11, 16), (17, 24), (25, 31), (32, 59)]:
        s = df[(df['rank'] >= a) & (df['rank'] <= b)]
        log(f'  順位 {a}〜{b}: 多収 − 低収 の平均 {np.mean(s.mean_high - s.mean_low):+.5f}、係数 × (多収 − 低収) の和 '
            f'{np.sum(s.coef_mean * (s.mean_high - s.mean_low)):+.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main', 'coef'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A016({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        part_eval(log, out_dir, 20, 100)
    elif args.part == 'coef':
        part_coef(log, out_dir)
    else:
        part_eval(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
