"""
A131(AEXP-131): スペクトルの区間の分類器 RISE(sktime 1.2.0 の RandomIntervalSpectralEnsemble、既定値)を NP で
(Q-152、事前に決定。設定と読み方は計算の前に plan_queue.md の Q-152 に記入)。

  RISE_NP  NP(120, 1, 59)→ RandomIntervalSpectralEnsemble(n_estimators 500 ほか既定、random_state 0)→ P(多収)
  判定     make_splits(y, muniCd, 5, 20, 0) の最初の5回の繰り返し(25 fold)で観測と帰無を同じ手順。
           置換200回(市町村×年の中、default_rng([152, i]))。p = (帰無 ≥ 観測 + 1) / 201
  拡張     225件(A092)、make_splits(y225, muniCd225, 5, 20, 0) の最初の25 fold・置換200回(default_rng([1152, i]))
  記述     100 fold の観測(主・拡張)、RISE − NP(市町村単位のクラスターブートストラップ2000回、ペア合算)、
           random_state 1 の観測、NP とのスコアの相関、拡張の120件側・105件側
ProximityForest は試運転で1 fold に1581秒(10本)かかり行わない(time_trial.py)。
実行(rocket/ から、venv_rocket):
  venv_rocket/Scripts/python auto/stages/A131/run_A131.py --part trial   (観測 25 fold・置換2回)
  venv_rocket/Scripts/python auto/stages/A131/run_A131.py --part main
出力: rocket/auto/outputs/A131/(試運転は trial/)。置換は20回ごとに途中結果を保存し、再開できる
"""
import os
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6 = a39.s39, a39.s38, a39.s6
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A131')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
R_JUDGE = 5          # 判定に使う繰り返しの数(最初の 5 × 5 = 25 fold)
N_JOBS = 24
CHUNK = 20


def _fit_score(X, y, tr, te, rs=0):
    import warnings as w
    w.filterwarnings('ignore')
    from sktime.classification.interval_based import RandomIntervalSpectralEnsemble
    clf = RandomIntervalSpectralEnsemble(random_state=rs, n_jobs=1).fit(X[tr], y[tr])
    return clf.predict_proba(X[te])[:, list(clf.classes_).index(1)]


def observed(X, y, sp, n, rs=0):
    out = Parallel(n_jobs=N_JOBS)(delayed(_fit_score)(X, y, tr, te, rs) for r, f, tr, te in sp)
    S = np.full((s6.N_REPEATS, n), np.nan)
    for (r, f, tr, te), s in zip(sp, out):
        S[r, te] = s
    return S


def auc_from_S(S, y, sp):
    return float(np.nanmean([a39.auc_or_nan(y[te], S[r, te]) for r, f, tr, te in sp]))


def null_runs(X, y, spj, PI, part_path, log, tag):
    done = {}
    if os.path.exists(part_path):
        done = pickle.load(open(part_path, 'rb'))
        log(f'  {tag} 途中結果 {len(done)} 回分を読み込んだ')
    t0 = time.time()
    todo = [i for i in range(len(PI)) if i not in done]
    for c in range(0, len(todo), CHUNK):
        ids = todo[c:c + CHUNK]
        jobs = [(i, k) for i in ids for k in range(len(spj))]
        out = Parallel(n_jobs=N_JOBS)(delayed(_fit_score)(X, y[PI[i]], spj[k][2], spj[k][3]) for i, k in jobs)
        res = {}
        for (i, k), s in zip(jobs, out):
            te = spj[k][3]
            res.setdefault(i, []).append(a39.auc_or_nan(y[PI[i]][te], s))
        for i in ids:
            done[i] = float(np.nanmean(res[i]))
        pickle.dump(done, open(part_path, 'wb'))
        log(f'    {tag} 置換 {len(done)}/{len(PI)}  直近の平均 {np.mean([done[i] for i in ids]):.3f}  [{time.time() - t0:.0f}s]')
    return np.array([done[i] for i in range(len(PI))])


def perms(g, n, P, base, log, tag):
    PI = np.array([permute_within(np.arange(n), g, np.random.default_rng([base, i])) for i in range(P)]).reshape(P, n)
    ok = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    log(f'  確認 {tag} の置換は市町村×年の中だけ(全 {P} 回): {ok}')
    if not ok:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')
    return PI


def overlap_check(muni, sp, log, tag):
    ok = all(len(set(muni[tr]) & set(muni[te])) == 0 for r, f, tr, te in sp)
    log(f'  確認 {tag} の学習とテストの市町村の重なり0(全 {len(sp)} fold): {ok}')
    if not ok:
        raise SystemExit('学習とテストで市町村が重なる。止めて報告する')


def judge(obs, null, P):
    p = (int(np.sum(null >= obs)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    return {'null_mean': null.mean(), 'null_q95': np.quantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
            'p_lt_005': p < 0.05, 'n_perm': P}


def run(log, out_dir, P, n_boot, obs_folds, do_rs1):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values.astype(int)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    overlap_check(meta.muniCd.values, sp, log, '主')
    spj = [s for s in sp if s[0] < R_JUDGE]
    assert len(spj) == 25 and all(a is b for a, b in zip(spj, sp[:25]))
    sp = sp[:obs_folds]

    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    if len(m) != 225 or int(m.y.sum()) != 114 or not np.array_equal(X3[:120], X):
        raise SystemExit('拡張の225件が想定と違う。止めて報告する')
    y3 = m.y.values.astype(int)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    overlap_check(m.muniCd.values, sp3, log, '拡張')
    spj3 = sp3[:25]
    sp3 = sp3[:obs_folds]

    t0 = time.time()
    S = observed(X, y, sp, 120)
    np.save(os.path.join(out_dir, 'scores_RISE_NP.npy'), S)
    a_all, a_j = auc_from_S(S, y, sp), auc_from_S(S, y, spj)
    log(f'  主の観測: {len(sp)} fold {a_all:.4f}・判定の25 fold {a_j:.4f}  [{time.time() - t0:.0f}s]')
    t0 = time.time()
    S3 = observed(X3, y3, sp3, 225)
    np.save(os.path.join(out_dir, 'scores_RISE_NP_ext.npy'), S3)
    x_all, x_j = auc_from_S(S3, y3, sp3), auc_from_S(S3, y3, spj3)
    log(f'  拡張の観測: {len(sp3)} fold {x_all:.4f}・判定の25 fold {x_j:.4f}  [{time.time() - t0:.0f}s]')
    if do_rs1:
        t0 = time.time()
        S1 = observed(X, y, sp, 120, rs=1)
        np.save(os.path.join(out_dir, 'scores_RISE_NP_rs1.npy'), S1)
        log(f'  主の観測(random_state 1、記述): {auc_from_S(S1, y, sp):.4f}・判定の25 fold {auc_from_S(S1, y, spj):.4f}'
            f'  [{time.time() - t0:.0f}s]')

    g = meta.muniyear.to_numpy(dtype=str)
    PI = perms(g, 120, P, 152, log, '主')
    NL = null_runs(X, y, spj, PI, os.path.join(out_dir, 'partial_null_main.pkl'), log, '主')
    np.save(os.path.join(out_dir, 'null_RISE_NP.npy'), NL)
    g3 = m.muniyear.to_numpy(dtype=str)
    PI3 = perms(g3, 225, P, 1152, log, '拡張')
    NL3 = null_runs(X3, y3, spj3, PI3, os.path.join(out_dir, 'partial_null_ext.pkl'), log, '拡張')
    np.save(os.path.join(out_dir, 'null_RISE_NP_ext.npy'), NL3)

    rows = [dict(eval='主 120件', config='RISE_NP', auc_judge_25fold=a_j, auc_all=a_all, **judge(a_j, NL, P)),
            dict(eval='拡張 225件', config='RISE_NP_x', auc_judge_25fold=x_j, auc_all=x_all, **judge(x_j, NL3, P))]
    src = m.src.values
    Snp3 = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[0]
    for sub in ('main120', 'hold105'):
        for nm, SS in (('RISE', S3), ('NPx', Snp3)):
            rows[1][f'{nm}_{sub}_side'] = float(np.nanmean(
                [a39.auc_or_nan(y3[te[src[te] == sub]], SS[r, te[src[te] == sub]]) for r, f, tr, te in sp3]))
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(判定は最初の25 fold・置換200回の p。auc_all は記述)]\n' + sm.round(4).T.to_string())

    ref = a39.load_ref([0])
    log(f'  NP(段階39、乱数0)の保存済み AUC {ref["seed"][0]["all_auc"]:.4f}、拡張の NP_x(A128 乱数0) '
        f'{auc_from_S(Snp3, y3, sp3):.4f}')
    pairs = [('RISE_NP', 'NP')]
    dd, _ = s39.diffs({'RISE_NP': {'S': S[None], 'seed': [{'all_auc': a_all}]}, 'NP': ref}, pairs, meta, sp, n_boot,
                      '主 120件')
    if obs_folds == 100:
        ddx, _ = s39.diffs({'RISE_NP': {'S': S3[None], 'seed': [{'all_auc': x_all}]},
                            'NP': {'S': Snp3[None], 'seed': [{'all_auc': auc_from_S(Snp3, y3, sp3)}]}},
                           pairs, m, sp3, n_boot, '拡張 225件')
        dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    rho = pd.Series(np.nanmean(S, 0)).corr(pd.Series(np.nanmean(ref['S'][0], 0)), method='spearman')
    log(f'\n[OOF スコアの相関(Spearman、記述)] RISE と NP {rho:.3f}')

    r0 = rows[0]
    d0 = dd[dd.set == '主 120件'].iloc[0]
    if r0['p'] < 0.05 and d0.boot_q025 > 0:
        msg = '読み方1: スペクトルの区間で NP より良い'
    elif r0['p'] < 0.05:
        msg = '読み方2: 信号はあるが NP との順位は決まらない'
    else:
        msg = '読み方3: 既定値の RISE では偶然以上と言えない'
    log(f'\n[判定] {msg}(RISE_NP p {r0["p"]:.4f}、RISE − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}])')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    import sktime
    t0 = time.time()
    log(f'A131({args.part})  sktime {sktime.__version__}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-152')
    if args.part == 'trial':
        run(log, out_dir, 2, 100, 25, False)
    else:
        run(log, out_dir, 200, 2000, 100, True)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
