"""
A033(AEXP-033): NP と D_full の MiniRocket 特徴量を横に並べた入力 NPD(Q-049、計算の前に plan_queue.md に記入)。

各 fold で NP(段階39)と D_full(段階41)にそれぞれ MiniRocket(同じカーネルの乱数)を学習データで fit し、
変換した特徴量を横に並べて StandardScaler(with_mean=False) → RidgeNTrain に入れる。
段階27 の fold_features をこの実行の中だけ差し替え、評価は段階38 の run_mr(= 段階27 の run_input)をそのまま使う。
主: NPD の全体 AUC(置換1000回)と NPD − NP(段階39 の保存済み OOF スコア)の差。
参考(記述): NPD − D_full(段階41 の保存済み)、スコアの段階での結合 LF_rank(置換なし)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A033/run_A033.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A033/run_A033.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A033/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A033')
REF = {'NP': os.path.join(O39, 'partial_NP.pkl'), 'D_full': os.path.join(O41, 'partial_D_full.pkl')}
s38.NAMES['NPD'] = 'NP と D_full の MiniRocket 特徴量を横に並べたもの'

_orig_ff = s27.fold_features


def fold_features_npd(name, seed, X, sp):
    """name == 'NPD' のとき X は (n, 2, 59)(チャンネル0 = NP、1 = D_full)。各チャンネルの単変量 MiniRocket の特徴量を横に並べる。"""
    if name != 'NPD':
        return _orig_ff(name, seed, X, sp)
    fa = s6.fold_features('minirocket', seed, X[:, [0], :], sp)
    fb = s6.fold_features('minirocket', seed, X[:, [1], :], sp)
    return [(np.hstack([a[0], b[0]]), np.hstack([a[1], b[1]])) for a, b in zip(fa, fb)]


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def load_ref(path, seeds):
    saved = pickle.load(open(path, 'rb'))
    assert saved['tag']['n'] == 120 and saved['tag']['seeds'][:len(seeds)] == seeds
    out = saved['out']
    per = pd.DataFrame(out['seed'])
    return {'S': out['S'][:len(seeds)], 'seed': [r for r in out['seed'] if r['seed'] in seeds], 'per': per[per.seed.isin(seeds)]}


def lf_rank(S1, S2, y, sp):
    """fold のテストの件の中で2つのスコアを順位にして平均した値の fold の AUC(乱数ごと → 平均)。"""
    aucs = []
    for si in range(S1.shape[0]):
        a = []
        for r, f, tr, te in sp:
            s = rankdata(S1[si, r, te]) + rankdata(S2[si, r, te])
            a.append(roc_auc_score(y[te], s))
        aucs.append(np.mean(a))
    return np.array(aucs)


def run(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ('field_id', 'year', 'y'):
        assert np.array_equal(meta[c].values, m41[c].values)
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    Xnp = np.load(os.path.join(D39, 'NP_X.npy'))
    Xd = np.load(os.path.join(D41, 'D_full_X.npy'))
    X = np.concatenate([Xnp, Xd], axis=1)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')

    # ---- 確認1: NPD の左半分が NP 単独の特徴量と一致(乱数0・fold 0)
    s27.fold_features = fold_features_npd
    f_npd = fold_features_npd('NPD', 0, X, sp[:1])[0]
    f_np = s6.fold_features('minirocket', 0, Xnp, sp[:1])[0]
    k = f_np[0].shape[1]
    ok1 = np.array_equal(f_npd[0][:, :k], f_np[0]) and np.array_equal(f_npd[1][:, :k], f_np[1])
    log(f'  確認1 NPD の特徴量 {f_npd[0].shape[1]} 列のうち左 {k} 列が NP 単独と一致: {ok1}')
    if not ok1:
        raise SystemExit('特徴量の確認が合わない。止めて報告する')
    # ---- 確認2: 保存済みの NP・D_full の乱数0 の全体 AUC
    refs = {nm: load_ref(p, seeds) for nm, p in REF.items()}
    for nm, Xr in (('NP', Xnp), ('D_full', Xd)):
        chk = s6.eval_cached(s6.fold_features('minirocket', 0, Xr, sp), y, sp).auc.mean()
        sv = refs[nm]['per'].query('seed == 0').all_auc.iloc[0]
        ok = np.isclose(chk, sv, rtol=0, atol=1e-12)
        log(f'  確認2 {nm} の乱数0 の全体 AUC {chk:.6f} が保存値 {sv:.6f} と一致: {ok}')
        if not ok:
            raise SystemExit('保存値と一致しない。止めて報告する')

    # ---- 本体
    t0 = time.time()
    res = {'NPD': s38.run_mr('NPD', X, meta, sp, seeds, P, log, out_dir)}
    r = {x['metric']: x for x in res['NPD']['summary']}
    a = r['all_auc']
    null = np.load(os.path.join(out_dir, 'null_NPD.npy'))[:, 1]
    p = (int(np.sum(null >= a['mean'])) + 1) / (P + 1)
    assert np.isclose(p, a['p'])
    lo, hi = wilson(p, P)
    rows = [{'role': '主', 'config': 'NPD', 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
             'auc': a['mean'], 'seed_min': a['seed_min'], 'seed_max': a['seed_max'],
             'bacc': r['all_bacc']['mean'], 'p_bacc': r['all_bacc']['p'],
             'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
             'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
             'alpha_at_max': a.get('alpha_at_max'), 'W': r['W']['mean'], 'p_W': r['W'].get('p', np.nan),
             'B': r['B']['mean'], 'p_B': r['B'].get('p', np.nan)}]
    for nm in REF:
        per = refs[nm]['per']
        rows.append({'role': '参照(保存済み)', 'config': nm, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                     'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean(), 'W': per.W.mean(), 'B': per.B.mean()})
    lf = lf_rank(refs['NP']['S'], refs['D_full']['S'], y, sp)
    rows.append({'role': '参考(記述、置換なし)', 'config': 'LF_rank', 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                 'auc': lf.mean(), 'seed_min': lf.min(), 'seed_max': lf.max()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))
    log(f'  NPD: AUC {a["mean"]:.4f}、95%点 {rows[0]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')

    # ---- 差(市町村単位のクラスターブートストラップ)
    allres = {'NPD': res['NPD'], 'NP': refs['NP'], 'D_full': refs['D_full']}
    dd, boot = s39.diffs(allres, [('NPD', 'NP'), ('NPD', 'D_full'), ('NP', 'D_full')], meta, sp, n_boot, '主の評価・乱数0〜9')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))

    # ---- 記述: OOF スコアの相関(乱数・繰り返しで平均)
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~{b_}': np.nanmean([np.corrcoef(S[a_][si, rr], S[b_][si, rr])[0, 1]
                                      for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_, b_ in (('NPD', 'NP'), ('NPD', 'D_full'), ('NP', 'D_full'))}
    log('\n[OOF スコアの Pearson 相関(乱数・繰り返しの平均、記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    pd.DataFrame([cors]).to_csv(os.path.join(out_dir, 'score_corr.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(res['NPD']['seed']).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame({'seed': seeds, 'LF_rank_auc': lf}).to_csv(os.path.join(out_dir, 'lf_rank_per_seed.csv'), index=False,
                                                           encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A033({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-049')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
