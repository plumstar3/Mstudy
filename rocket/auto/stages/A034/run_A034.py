"""
A034(AEXP-034): NP の MiniRocket の特徴量の数を減らす(Q-050、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)のまま、sktime 1.2.0 の MiniRocket の num_kernels だけを変える:
  NP_k1008  1,008特徴量(約1/10、主)
  NP_k252   252特徴量(約1/40、参考)
ほかは段階39 と同じ(StandardScaler(with_mean=False) → RidgeNTrain)。段階27 の fold_features をこの実行の中だけ差し替え、
評価は段階38 の run_mr(= 段階27 の run_input)をそのまま使う。
主: NP_k1008 の全体 AUC(置換1000回)と NP_k1008 − NP(段階39 の保存済み OOF スコア)の差。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A034/run_A034.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A034/run_A034.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A034/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A034')
REF_NP = os.path.join(O39, 'partial_NP.pkl')
KCONF = {'NP_k1008': 1008, 'NP_k252': 252, 'NP_k9996chk': 9996}
ROLE = {'NP_k1008': '主', 'NP_k252': '参考'}
for nm, k in KCONF.items():
    s38.NAMES[nm] = f'NP に MiniRocket(num_kernels={k})'

_orig_ff = s27.fold_features


def _one_fold_k(k, seed, X, tr, te):
    tf = make_pipeline(s6.Panel('minirocket', num_kernels=k, random_state=seed), StandardScaler(with_mean=False)).fit(X[tr])
    return tf.transform(X[tr]), tf.transform(X[te])


def fold_features_k(name, seed, X, sp):
    """name が KCONF にあるとき、num_kernels だけを変えた単変量 MiniRocket の特徴量。"""
    if name not in KCONF:
        return _orig_ff(name, seed, X, sp)
    k = KCONF[name]
    return Parallel(n_jobs=s13.N_JOBS)(delayed(_one_fold_k)(k, seed, X, tr, te) for r, f, tr, te in sp)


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


def run(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    s27.fold_features = fold_features_k

    # ---- 確認1: 差し替えた経路で num_kernels = 9996 にすると段階39 の乱数0 の全体 AUC と一致
    refs = load_ref(REF_NP, seeds)
    chk = s6.eval_cached(fold_features_k('NP_k9996chk', 0, X, sp), y, sp).auc.mean()
    sv = refs['per'].query('seed == 0').all_auc.iloc[0]
    ok = np.isclose(chk, sv, rtol=0, atol=1e-12)
    log(f'  確認1 差し替えた経路(num_kernels=9996)の乱数0 の全体 AUC {chk:.6f} が段階39 の保存値 {sv:.6f} と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')
    # ---- 確認2: 列数
    for nm in ROLE:
        f0 = fold_features_k(nm, 0, X, sp[:1])[0]
        log(f'  確認2 {nm}: 変換後の列数 {f0[0].shape[1]}(想定 {KCONF[nm]})')
        if f0[0].shape[1] != KCONF[nm]:
            raise SystemExit('列数が想定と違う。止めて報告する')

    # ---- 本体
    t0 = time.time()
    res, rows = {}, []
    for nm in ROLE:
        res[nm] = s38.run_mr(nm, X, meta, sp, seeds, P, log, out_dir)
        r = {x['metric']: x for x in res[nm]['summary']}
        a = r['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        p = (int(np.sum(null >= a['mean'])) + 1) / (P + 1)
        assert np.isclose(p, a['p'])
        lo, hi = wilson(p, P)
        rows.append({'role': ROLE[nm], 'config': nm, 'n_features': KCONF[nm], 'n': 120,
                     'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a['mean'], 'seed_min': a['seed_min'], 'seed_max': a['seed_max'],
                     'bacc': r['all_bacc']['mean'], 'p_bacc': r['all_bacc']['p'],
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': a.get('alpha_at_max'), 'W': r['W']['mean'], 'p_W': r['W'].get('p', np.nan),
                     'B': r['B']['mean'], 'p_B': r['B'].get('p', np.nan)})
        log(f'  {nm}: AUC {a["mean"]:.4f}、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
    per = refs['per']
    rows.append({'role': '参照(段階39 の保存済み)', 'config': 'NP', 'n_features': 9996, 'n': 120,
                 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(),
                 'seed_max': per.all_auc.max(), 'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean(),
                 'W': per.W.mean(), 'B': per.B.mean()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    # ---- 差(市町村単位のクラスターブートストラップ)
    allres = {**res, 'NP': refs}
    dd, boot = s39.diffs(allres, [('NP_k1008', 'NP'), ('NP_k252', 'NP'), ('NP_k1008', 'NP_k252')], meta, sp, n_boot,
                         '主の評価・乱数0〜9')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))

    # ---- 記述: OOF スコアの相関、乱数ごとの値
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~{b_}': np.nanmean([np.corrcoef(S[a_][si, rr], S[b_][si, rr])[0, 1]
                                      for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_, b_ in (('NP_k1008', 'NP'), ('NP_k252', 'NP'), ('NP_k1008', 'NP_k252'))}
    log('\n[OOF スコアの Pearson 相関(乱数・繰り返しの平均、記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    pd.DataFrame([cors]).to_csv(os.path.join(out_dir, 'score_corr.csv'), index=False, encoding='utf-8-sig')
    ps = pd.concat([pd.DataFrame(res[nm]['seed']) for nm in ROLE] + [per.assign(config='NP')])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC と alpha 上限の割合]\n'
        + ps.pivot_table(index='seed', columns='config', values=['all_auc', 'alpha_at_max']).round(3).to_string())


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
    log(f'A034({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-050')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
