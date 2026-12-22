"""
A129(AEXP-129): RocketPFN の小さな版。NP の MiniRocket(504カーネル)の特徴を TabPFN v2 に文脈内学習で入れる
(Q-150、事前に決定。設定と読み方は計算の前に plan_queue.md の Q-150 に記入)。

  RPFN_NP    NP(120, 1, 59)→ sktime MiniRocket(num_kernels=504、乱数0、学習 fold で fit)→ TabPFN v2
             (create_default_for_version(V2)、n_estimators=4、random_state=0、ignore_pretraining_limits)→ P(多収)
  RDG504_NP  同じ504特徴 → StandardScaler(with_mean=False)→ RidgeNTrain(段階6 と同じ器)
  判定       make_splits(y, muniCd, 5, 20, 0) の最初の2回の繰り返し(10 fold)で観測と帰無を同じ手順で。
             置換100回(市町村×年の中、default_rng([150, i]))。p = (帰無 ≥ 観測 + 1) / 101
  記述       20回の繰り返し(100 fold)の観測、NP(段階39 の乱数0 の保存済みスコア)・RDG504 との差
             (市町村単位のクラスターブートストラップ、ペア合算)。拡張の評価(225件、A128 と同じ分割)は観測だけ

TabPFN の重みは v2(認証なしで取れるもの)。既定の v3.5 はライセンスの受諾が要るので使わない。
実行(rocket/ から、venv_auto):
  auto/venv_auto/Scripts/python auto/stages/A129/run_A129.py --part trial   (置換2・拡張2 fold)
  auto/venv_auto/Scripts/python auto/stages/A129/run_A129.py --part main    (置換100・拡張100 fold・ブートストラップ2000)
出力: rocket/auto/outputs/A129/(試運転は trial/)。置換は1回ごとに途中結果を保存し、再開できる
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
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s27 = a39.s39, a39.s38, a39.s6, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A129')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
N_KER = 504
R_JUDGE = 2          # 判定に使う繰り返しの数(最初の 2 × 5 = 10 fold)


def _feat(X, tr, te):
    t = s6.Panel('minirocket', num_kernels=N_KER, random_state=0).fit(X[tr])
    return t.transform(X[tr]), t.transform(X[te])


def features(X, sp):
    return Parallel(n_jobs=s6.N_JOBS)(delayed(_feat)(X, tr, te) for r, f, tr, te in sp)


def make_pfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device='cpu', n_estimators=4, random_state=0,
                                                       ignore_pretraining_limits=True)


def pfn_score(Ftr, ytr, Fte):
    clf = make_pfn().fit(Ftr, ytr)
    return clf.predict_proba(Fte)[:, list(clf.classes_).index(1)]


def ridge_score(Ftr, ytr, Fte):
    sc = StandardScaler(with_mean=False).fit(Ftr)
    clf = s6.RidgeNTrain().fit(sc.transform(Ftr), ytr)
    return clf.decision_function(sc.transform(Fte)), clf.alpha_ / len(Ftr)


def fold_auc_mean(S_row, y, sp):
    return float(np.nanmean([a39.auc_or_nan(y[te], S_row[te]) for r, f, tr, te in sp]))


def observed(feats, y, sp, n, log, tag):
    """全 fold の観測のスコア(繰り返し × 件)。"""
    S_p = np.full((s6.N_REPEATS, n), np.nan)
    S_r = np.full((s6.N_REPEATS, n), np.nan)
    al = []
    t0 = time.time()
    for k, ((r, f, tr, te), (Ftr, Fte)) in enumerate(zip(sp, feats)):
        S_p[r, te] = pfn_score(Ftr, y[tr], Fte)
        S_r[r, te], a = ridge_score(Ftr, y[tr], Fte)
        al.append(a)
        if k in (0, 9) or (k + 1) % 25 == 0:
            log(f'    {tag} 観測 fold {k + 1}/{len(sp)}  [{time.time() - t0:.0f}s]')
    return S_p, S_r, np.array(al)


def auc_from_S(S, y, sp):
    return float(np.nanmean([a39.auc_or_nan(y[te], S[r, te]) for r, f, tr, te in sp]))


def null_runs(feats10, y, sp10, PI, part_path, log):
    """置換ごとに10 fold の AUC(TabPFN と Ridge)。1回ごとに保存。"""
    done = {}
    if os.path.exists(part_path):
        done = pickle.load(open(part_path, 'rb'))
        log(f'  途中結果 {len(done)} 回分を読み込んだ')
    t0 = time.time()
    for i in range(len(PI)):
        if i in done:
            continue
        yp = y[PI[i]]
        a_p, a_r = [], []
        for (r, f, tr, te), (Ftr, Fte) in zip(sp10, feats10):
            sp_ = pfn_score(Ftr, yp[tr], Fte)
            sr_, _ = ridge_score(Ftr, yp[tr], Fte)
            a_p.append(a39.auc_or_nan(yp[te], sp_))
            a_r.append(a39.auc_or_nan(yp[te], sr_))
        done[i] = (float(np.nanmean(a_p)), float(np.nanmean(a_r)))
        pickle.dump(done, open(part_path, 'wb'))
        if (i + 1) % 10 == 0 or i < 2:
            log(f'    置換 {i + 1}/{len(PI)}  RPFN {done[i][0]:.3f}  RDG504 {done[i][1]:.3f}  [{time.time() - t0:.0f}s]')
    return np.array([done[i] for i in range(len(PI))])


def run(log, out_dir, P, n_boot, ext_folds, obs_folds=100):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values.astype(int)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    sp10 = [s for s in sp if s[0] < R_JUDGE]
    assert len(sp10) == 10 and all(a is b for a, b in zip(sp10, sp[:10]))

    t0 = time.time()
    sp = sp[:obs_folds]
    feats = features(X, sp)
    nf = feats[0][0].shape[1]
    log(f'  MiniRocket({N_KER}カーネル)の特徴量 {nf} 個  [{time.time() - t0:.0f}s]')

    # 観測(100 fold)
    S_p, S_r, al = observed(feats, y, sp, 120, log, '主')
    auc_p20, auc_r20 = auc_from_S(S_p, y, sp), auc_from_S(S_r, y, sp)
    auc_p2, auc_r2 = auc_from_S(S_p, y, sp10), auc_from_S(S_r, y, sp10)
    np.save(os.path.join(out_dir, 'scores_RPFN_NP.npy'), S_p)
    np.save(os.path.join(out_dir, 'scores_RDG504_NP.npy'), S_r)
    log(f'  観測: RPFN_NP 20回 {auc_p20:.4f}・判定の2回 {auc_p2:.4f} / RDG504_NP 20回 {auc_r20:.4f}・2回 {auc_r2:.4f}'
        f'  RDG504 の alpha 上限の割合 {np.isclose(al, s6.BASE_ALPHAS[-1]).mean():.2f}')

    # 置換(判定用の10 fold)
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([150, i])) for i in range(P)]).reshape(P, 120)
    ok_d = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけ(全 {P} 回): {ok_d}')
    if not ok_d:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')
    NL = null_runs(feats[:10], y, sp10, PI, os.path.join(out_dir, 'partial_null.pkl'), log)
    rows = []
    for j, (nm, obs2, obs20) in enumerate([('RPFN_NP', auc_p2, auc_p20), ('RDG504_NP', auc_r2, auc_r20)]):
        null = NL[:, j]
        p = (int(np.sum(null >= obs2)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'config': nm, 'auc_judge_2rep': obs2, 'null_mean': null.mean(), 'null_q95': np.quantile(null, .95),
                     'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'n_perm': P,
                     'auc_all_20rep': obs20})
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)

    # 差(20回、ペア合算)
    ref = a39.load_ref([0])
    log(f'  NP(段階39、乱数0)の保存済み AUC {ref["seed"][0]["all_auc"]:.4f}')
    res_b = {'RPFN_NP': {'S': S_p[None], 'seed': [{'all_auc': auc_p20}]},
             'RDG504_NP': {'S': S_r[None], 'seed': [{'all_auc': auc_r20}]},
             'NP': ref}
    pairs = [('RPFN_NP', 'NP'), ('RPFN_NP', 'RDG504_NP'), ('RDG504_NP', 'NP')]
    dd, _ = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')

    # 拡張の評価(観測だけ)
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    assert len(m) == 225 and int(m.y.sum()) == 114 and np.array_equal(X3[:120], X)
    y3 = m.y.values.astype(int)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)[:ext_folds]
    feats3 = features(X3, sp3)
    Sx_p, Sx_r, _ = observed(feats3, y3, sp3, 225, log, '拡張')
    ext = {'RPFN_NP': auc_from_S(Sx_p, y3, sp3), 'RDG504_NP': auc_from_S(Sx_r, y3, sp3)}
    np.save(os.path.join(out_dir, 'scores_RPFN_NP_ext.npy'), Sx_p)
    np.save(os.path.join(out_dir, 'scores_RDG504_NP_ext.npy'), Sx_r)
    src = m.src.values
    Snp = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[0]
    ext['NP_x(A128 乱数0)'] = auc_from_S(Snp, y3, sp3)
    side = {}
    for nm, S in [('RPFN_NP', Sx_p), ('RDG504_NP', Sx_r), ('NP_x(A128 乱数0)', Snp)]:
        for sub in ('main120', 'hold105'):
            a = [a39.auc_or_nan(y3[te[src[te] == sub]], S[r, te[src[te] == sub]]) for r, f, tr, te in sp3]
            side[(nm, sub)] = float(np.nanmean(a))
    for row in rows:
        row['ext_auc_obs'] = ext[row['config']]
        row['ext_main120_side'] = side[(row['config'], 'main120')]
        row['ext_hold105_side'] = side[(row['config'], 'hold105')]
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(判定は最初の2回の繰り返し・置換の p、20回と拡張は記述)]\n' + sm.round(4).to_string(index=False))
    log('\n[拡張の評価(観測のみ)] ' + '、'.join(f'{k} {v:.4f}(120件側 {side[(k, "main120")]:.3f}・105件側 '
                                         f'{side[(k, "hold105")]:.3f})' for k, v in ext.items()))
    if ext_folds == 100:
        res_x = {'RPFN_NP': {'S': Sx_p[None], 'seed': [{'all_auc': ext['RPFN_NP']}]},
                 'RDG504_NP': {'S': Sx_r[None], 'seed': [{'all_auc': ext['RDG504_NP']}]},
                 'NP': {'S': Snp[None], 'seed': [{'all_auc': ext['NP_x(A128 乱数0)']}]}}
        ddx, _ = s39.diffs(res_x, pairs, m, sp3, n_boot, '拡張 225件')
        dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    rho = pd.Series(S_p.mean(0)).corr(pd.Series(ref['S'][0].mean(0)), method='spearman')
    rho_r = pd.Series(S_p.mean(0)).corr(pd.Series(S_r.mean(0)), method='spearman')
    log(f'\n[OOF スコアの相関(Spearman、記述)] RPFN と NP {rho:.3f}、RPFN と RDG504 {rho_r:.3f}')

    r0 = sm.set_index('config').loc['RPFN_NP']
    d0 = dd[(dd.set == '主 120件') & (dd.comparison == 'RPFN_NP − NP')].iloc[0]
    if r0.p < 0.05 and d0.boot_q025 > 0:
        msg = '読み方1: TabPFN の器で NP より良い'
    elif r0.p < 0.05:
        msg = '読み方2: 信号はあるが NP との順位は決まらない'
    else:
        msg = '読み方3: この規模の RocketPFN では偶然以上と言えない'
    log(f'\n[判定] {msg}(RPFN_NP p {r0.p:.4f}、RPFN − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}])')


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

    import tabpfn
    import torch
    t0 = time.time()
    log(f'A129({args.part})  tabpfn {tabpfn.__version__}・torch {torch.__version__}・スレッド {torch.get_num_threads()}  '
        f'{time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-150')
    if args.part == 'trial':
        run(log, out_dir, 2, 100, 10, obs_folds=10)
    else:
        run(log, out_dir, 100, 2000, 100)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
