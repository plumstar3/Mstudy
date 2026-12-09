"""
段階45: 当たった手法の中身を見る — Catch22 の特徴、DTW の窓の幅、TSF の時間方向の重要度(EXP-054、D-025、探索)。

  A. Catch22・NP の24特徴: 1特徴ずつの LR(置換あり)、1つ抜きのランダムフォレスト、重要度、ほかの量との相関
  B. 1-NN の DTW の窓の幅(0〜1.0)を N・NP(主)と R・D(参考)で、置換1000回。参考で実測の開花日の件だけ
  C. TSF(aeon の TimeSeriesForestClassifier)の評価(D・N・NP、置換あり)と時間方向の重要度

入力・分割・置換は段階43の data/processed/stage43/ をそのまま使い、段階43・44の関数を import する。

実行(リポジトリのルートから):
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage45\\run_stage45.py --part trial   (確認・所要時間・計画)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage45\\run_stage45.py --part main    (本番。途中から再開できる)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage45\\run_stage45.py --part post    (TSF と参照との差)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage45\\run_stage45.py --part summary (まとめと図だけ作り直す)
出力: rocket/outputs/stage45/
"""
import os
import sys

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage44'))
import run_stage43 as s43  # noqa: E402  (OMP などのスレッド数1の設定もここで入る)
import run_stage44 as s44  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
RUNS = os.path.join(OUT, 'runs')
O43 = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
O44 = os.path.join(ROCKET_DIR, 'outputs', 'stage44')
N_JOBS = s43.N_JOBS
BUDGET_H = 8.0
WIN = s43.WIN
T = 59

# A
A_P_DEFAULT = 200
A_SEEDS = [0, 1, 2]
# B
WINDOWS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1.0]
B_INPUTS = ['N', 'NP', 'R', 'D']
B_MAIN = ['N', 'NP']
B_P = 1000
# C
TSF_INPUTS = ['D', 'N', 'NP']
TSF_SEEDS = [0, 1, 2]
TSF_P_DEFAULT = 200
TSF_CHUNK = 50
IMP_SEEDS = [0, 1, 2, 3, 4]
IMP_PERMS = 50

C22_DESC = {
    'DN_HistogramMode_5': '値のヒストグラム(5区分)で最も多い区分の中心',
    'DN_HistogramMode_10': '値のヒストグラム(10区分)で最も多い区分の中心',
    'CO_f1ecac': '自己相関が 1/e を下回る最初のずれ(自己相関の時間スケール)',
    'CO_FirstMin_ac': '自己相関の最初の極小のずれ',
    'CO_HistogramAMI_even_2_5': 'ずれ2の自己相互情報量(5区分)',
    'CO_trev_1_num': '時間反転の非対称性(一階差分の3乗の平均)',
    'MD_hrv_classic_pnn40': '隣り合う値の差の絶対値が 0.04 を超える割合',
    'SB_BinaryStats_mean_longstretch1': '平均より上の値が続く最長の日数',
    'SB_TransitionMatrix_3ac_sumdiagcov': '3つに記号化した系列の遷移行列の共分散の対角和',
    'PD_PeriodicityWang_th0_01': '周期性(Wang の方法)の最初の周期',
    'CO_Embed2_Dist_tau_d_expfit_meandiff': '2次元埋め込みの点の間の距離の分布と指数分布のずれ',
    'IN_AutoMutualInfoStats_40_gaussian_fmmi': '自己相互情報量(ガウス近似)の最初の極小のずれ',
    'FC_LocalSimple_mean1_tauresrat': '1つ前の値で予測した残差と元の系列の自己相関の時間スケールの比',
    'DN_OutlierInclude_p_001_mdrmd': '正の外れ値を順に含めたときの、外れ値の時刻の中央値の変化(正の大きな値の時期)',
    'DN_OutlierInclude_n_001_mdrmd': '負の外れ値を順に含めたときの、外れ値の時刻の中央値の変化(負の大きな値の時期)',
    'SP_Summaries_welch_rect_area_5_1': 'パワースペクトルの低い周波数側1/5の面積',
    'SB_BinaryStats_diff_longstretch0': '一階差分が負(減る)の日が続く最長の日数',
    'SB_MotifThree_quantile_hh': '3つに記号化した系列の2文字の並びのエントロピー',
    'SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1': '揺らぎ解析(rescaled range)の2直線当てはめの折れ点の位置',
    'SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1': '揺らぎ解析(DFA)の2直線当てはめの折れ点の位置',
    'SP_Summaries_welch_rect_centroid': 'パワースペクトルの重心の周波数',
    'FC_LocalSimple_mean3_stderr': '直前3つの平均で予測した誤差の標準偏差',
    'Mean': '系列の平均',
    'StandardDeviation': '系列の標準偏差',
}
Z_BEFORE = {'DN_OutlierInclude_p_001_mdrmd', 'DN_OutlierInclude_n_001_mdrmd'}   # outlier_norm=True(aeon 1.6.0)


def c22_names():
    from aeon.transformations.collection.feature_based._catch22 import feature_names
    return list(feature_names) + ['Mean', 'StandardDeviation']


def c22_transform(X, y):
    """段階43の Catch22Classifier と同じ設定の変換(ラベルは使わない)。"""
    from aeon.classification.feature_based import Catch22Classifier
    c = Catch22Classifier(random_state=0, n_jobs=1).fit(X, y)
    return c._transformer.transform(X)


def wtag(w):
    return f'w{int(round(w * 100)):03d}'


def days_of(w):
    return int(w * T) if w < 1.0 else T - 1


# ====================================================================== A: 1特徴ずつ
def a_single_task(f, tr, te, Ylab):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    L = Ylab.shape[0]
    S = np.zeros((L, len(te)))
    Pd = np.zeros((L, len(te)), bool)
    coef0 = np.nan
    F = f[:, None]
    for i in range(L):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(F[tr], Ylab[i, tr])
        S[i], Pd[i] = c.decision_function(F[te]), c.predict(F[te]) == 1
        if i == 0:
            coef0 = float(c[-1].coef_.ravel()[0])
    a, b = s43.fold_metrics(S, Pd, Ylab[:, te])
    return a, b, coef0


def a_single(F, j, y, sp, Yp, P):
    from joblib import Parallel, delayed
    Ylab = np.vstack([y[None, :], Yp[:P]])
    res = Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(a_single_task)(F[:, j], tr, te, Ylab) for r, f_, tr, te in sp)
    auc = np.array([r[0] for r in res])
    bacc = np.array([r[1] for r in res])
    coefs = np.array([r[2] for r in res])
    return auc, bacc, coefs


# ====================================================================== A: 1つ抜き・重要度
def a_drop_task(seed, X, F, tr, te, y):
    from sklearn.base import clone
    from aeon.classification.feature_based import Catch22Classifier
    clf = Catch22Classifier(random_state=seed, n_jobs=1).fit(X[tr], y[tr])
    ok_tf = bool(np.allclose(clf._transformer.transform(X[te]), F[te], equal_nan=True))
    est0 = clf.estimator_
    nf = F.shape[1]
    S = np.zeros((nf + 1, len(te)))
    c = clone(est0).fit(F[tr], y[tr])
    S[0] = c.predict_proba(F[te])[:, 1]
    ok_s = bool(np.allclose(S[0], clf.predict_proba(X[te])[:, 1], atol=1e-9))
    imp = c.feature_importances_
    for j in range(nf):
        keep = np.r_[0:j, j + 1:nf]
        S[j + 1] = clone(est0).fit(F[tr][:, keep], y[tr]).predict_proba(F[te][:, keep])[:, 1]
    return S, imp, ok_tf and ok_s


def a_dropone(X, F, y, sp, seeds):
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score
    tasks = [(s, j) for s in seeds for j in range(len(sp))]
    res = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(a_drop_task)(s, X, F, sp[j][2], sp[j][3], y) for s, j in tasks)
    nf = F.shape[1]
    auc = np.full((len(seeds), len(sp), nf + 1), np.nan)
    imp = np.zeros((len(seeds), len(sp), nf))
    ok = True
    for (s, j), (S, im, o) in zip(tasks, res):
        te = sp[j][3]
        auc[seeds.index(s), j] = [roc_auc_score(y[te], S[q]) for q in range(nf + 1)]
        imp[seeds.index(s), j] = im
        ok = ok and o
    return auc, imp, ok


# ====================================================================== B: 1-NN
def b_fold_task(Dm, tr, te, Ylab):
    S, Pd, _ = s43.fold_task('knn_dtw', 0, None, tr, te, Ylab, pre=Dm)
    a, b = s43.fold_metrics(S, Pd, Ylab[:, te])
    return a, b, S[0], Pd[0]


def b_eval(Dm, y, sp, Yp, P):
    from joblib import Parallel, delayed
    Ylab = np.vstack([y[None, :], Yp[:P]]) if P else y[None, :]
    res = Parallel(n_jobs=N_JOBS, batch_size=5)(delayed(b_fold_task)(Dm, tr, te, Ylab) for r, f, tr, te in sp)
    auc = np.array([r[0] for r in res])          # (100, 1 + P)
    bacc = np.array([r[1] for r in res])
    S = np.full((1, 20, len(y)), np.nan)
    Pd0 = np.zeros((20, len(y)), bool)
    for (r, f, tr, te), q in zip(sp, res):
        S[0, r, te] = q[2]
        Pd0[r, te] = q[3]
    return auc, bacc, S, Pd0


def b_dist(X, w):
    from aeon.distances import pairwise_distance
    if w == 'euc':
        return s43.pairwise(X, 'knn_euc')
    return pairwise_distance(X, method='dtw', window=float(w))


def b_obs_only(Dm, y, sp, obs):
    """学習とテストを実測の件に絞った1-NN(置換なし)。"""
    from sklearn.metrics import roc_auc_score
    aucs = []
    for r, f, tr, te in sp:
        tr2, te2 = tr[obs[tr]], te[obs[te]]
        yt = y[te2]
        if not (0 < yt.sum() < len(yt)):
            aucs.append(np.nan)
            continue
        D = Dm[np.ix_(te2, tr2)]
        yl = y[tr2]
        s = D[:, yl == 0].min(1) - D[:, yl == 1].min(1)
        aucs.append(roc_auc_score(yt, s))
    return np.array(aucs)


# ====================================================================== C: TSF
def tsf_task(seed, X, tr, te, Ylab):
    from aeon.classification.interval_based import TimeSeriesForestClassifier
    L = Ylab.shape[0]
    S = np.zeros((L, len(te)))
    Pd = np.zeros((L, len(te)), bool)
    ok = True
    t0 = time.perf_counter()
    for i in range(L):
        c = TimeSeriesForestClassifier(random_state=seed, n_jobs=1).fit(X[tr], Ylab[i, tr])
        pr = c.predict_proba(X[te])
        S[i] = pr[:, 1]
        Pd[i] = c.predict(X[te]) == 1
        if i == 0:
            u = pr[:, 0] != pr[:, 1]          # 確率が同点(0.5)の件は predict が乱数で決めるので比べない
            ok = bool(np.array_equal(c.classes_, [0, 1])) and bool(np.array_equal(Pd[i][u], (c.classes_[pr.argmax(1)] == 1)[u]))
    a, b = s43.fold_metrics(S, Pd, Ylab[:, te])
    return a, b, S[0], ok, time.perf_counter() - t0


def tsf_eval(X, y, sp, Yrows, seeds, n_folds=None):
    """Yrows: 置換ラベルの行(0行でもよい)。観測ラベルを先頭に足して計算する。"""
    from joblib import Parallel, delayed
    spx = sp if n_folds is None else sp[:n_folds]
    Ylab = np.vstack([y[None, :], Yrows])
    tasks = [(s, j) for s in seeds for j in range(len(spx))]
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(tsf_task)(s, X, spx[j][2], spx[j][3], Ylab) for s, j in tasks)
    wall = time.time() - t0
    nS, L = len(seeds), Ylab.shape[0]
    auc = np.full((nS, len(spx), L), np.nan)
    bacc = np.full((nS, len(spx), L), np.nan)
    S = np.full((nS, 20, len(y)), np.nan)
    ok = True
    for (s, j), (a, b, s0, o, _) in zip(tasks, res):
        si = seeds.index(s)
        r, f, tr, te = spx[j]
        auc[si, j], bacc[si, j] = a, b
        S[si, r, te] = s0
        ok = ok and o
    seed_auc = np.nanmean(auc[:, :, 0], axis=1)
    seed_bacc = np.nanmean(bacc[:, :, 0], axis=1)
    null = None
    if L > 1:
        null = np.c_[np.nanmean(np.nanmean(bacc[:, :, 1:], axis=1), axis=0), np.nanmean(np.nanmean(auc[:, :, 1:], axis=1), axis=0)]
    return {'S': S, 'fold_auc': auc[:, :, 0], 'seed_auc': seed_auc, 'seed_bacc': seed_bacc, 'null': null, 'wall': wall,
            'check_all': ok, 'cpu': float(sum(r[4] for r in res))}


def tsf_imp_task(X, yl, seed):
    from aeon.classification.interval_based import TimeSeriesForestClassifier
    c = TimeSeriesForestClassifier(random_state=seed, n_jobs=1).fit(X, yl)
    d = c.temporal_importance_curves(return_dict=True)
    out = {}
    for (rep, dim, name), cv in d.items():
        nm = str(name)
        key = 'mean' if 'mean' in nm else ('std' if 'std' in nm else ('slope' if 'slope' in nm else nm))
        out[key] = out.get(key, 0) + np.asarray(cv, float)
    return out


def tsf_importance(X, y, Yp, seeds, n_perm):
    from joblib import Parallel, delayed
    labs = [y] + [Yp[i] for i in range(n_perm)]
    jobs = [(li, s) for li in range(len(labs)) for s in seeds]
    res = Parallel(n_jobs=N_JOBS, batch_size=2)(delayed(tsf_imp_task)(X, labs[li], s) for li, s in jobs)
    stats = ['mean', 'std', 'slope']
    extra = sorted({k for r in res for k in r} - set(stats))
    assert not extra, f'想定外の区間特徴量の名前: {extra}'
    cur = np.zeros((len(labs), len(seeds), 3, T))
    for (li, s), r in zip(jobs, res):
        for q, st in enumerate(stats):
            if st in r:
                cur[li, seeds.index(s), q] = r[st]
    cur = cur.mean(1)                                 # (1 + n_perm, 3, T): 乱数の平均
    return cur[0], cur[1:]


# ====================================================================== 試運転と計画
def part_trial(log):
    meta, y, X, sp, Yp = s43.load_data()
    tdir = os.path.join(OUT, 'trial')
    os.makedirs(tdir, exist_ok=True)
    log('\n==== 試運転(venv_aeon): コードの確認と所要時間の見積もり ====')
    rows = []
    # --- A
    t0 = time.time()
    F = c22_transform(X['NP'], y)
    names = c22_names()
    assert F.shape == (120, 24), F.shape
    t_tf = time.time() - t0
    t0 = time.time()
    auc, bacc, coefs = a_single(F, 0, y, sp[:20], Yp, 5)
    w = time.time() - t0
    rows.append({'item': 'A_single', 'trial_wall_s': w, 'units': 20 * 6, 'note': '1特徴・20 fold・ラベル6(観測 + 置換5)'})
    log(f'  A 1特徴ずつ: Catch22 の変換 {t_tf:.1f} 秒(24特徴、名前 {len(names)} 個)。1特徴・20 fold・ラベル6で {w:.1f} 秒')
    t0 = time.time()
    dauc, dimp, ok = a_dropone(X['NP'], F, y, sp[:20], [0])
    w = time.time() - t0
    z43 = np.load(os.path.join(O43, 'runs', 'catch22_NP.npz'), allow_pickle=True)
    ref = z43['fold_auc'][list(z43['seeds']).index(0), :20]
    same = bool(np.allclose(dauc[0, :, 0], ref, atol=1e-12))
    rows.append({'item': 'A_drop', 'trial_wall_s': w, 'units': 20, 'note': '乱数0・20 fold(各25回の学習)'})
    log(f'  A 1つ抜き: 乱数0・20 fold で {w:.1f} 秒。全特徴の fold の AUC が段階43と一致 {same}、変換とスコアが Catch22Classifier と一致 {ok}')
    # --- B
    t0 = time.time()
    Dm = b_dist(X['N'], 0.1)
    auc_b, _, _, _ = b_eval(Dm, y, sp, Yp, 20)
    w = time.time() - t0
    z43 = np.load(os.path.join(O43, 'runs', 'knn_dtw_N.npz'), allow_pickle=True)
    same_b = bool(np.isclose(np.nanmean(auc_b[:, 0]), float(np.mean(z43['seed_auc'])), atol=1e-12))
    rows.append({'item': 'B', 'trial_wall_s': w, 'units': 100 * 21, 'note': 'N・窓0.1・100 fold・ラベル21'})
    log(f'  B: N・窓0.1 の距離と 100 fold・ラベル21で {w:.1f} 秒。観測の全体 AUC が段階43と一致 {same_b}')
    # --- C
    t0 = time.time()
    o = tsf_eval(X['N'], y, sp, Yp[:2], [0], n_folds=20)
    w = time.time() - t0
    rows.append({'item': 'C_tsf', 'trial_wall_s': w, 'units': 20 * 3, 'note': 'N・乱数0・20 fold・ラベル3(1回の学習 = 1単位)'})
    log(f'  C TSF: N・乱数0・20 fold・ラベル3で {w:.1f} 秒(学習1回あたり CPU {o["cpu"] / 60:.2f} 秒)、確認 {o["check_all"]}')
    t0 = time.time()
    ob, nl = tsf_importance(X['N'], y, Yp, IMP_SEEDS, 3)
    w = time.time() - t0
    rows.append({'item': 'C_imp', 'trial_wall_s': w, 'units': 20, 'note': 'N・全120件・ラベル4 × 乱数5'})
    log(f'  C 時間方向の重要度: 全120件・ラベル4 × 乱数5で {w:.1f} 秒。統計量別の和 {np.round(ob.sum(1), 4).tolist()}(平均・標準偏差・傾き)')
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(tdir, 'trial_timing.csv'), index=False, encoding='utf-8-sig')
    make_plan(tr, log)


def est_plan(tr, a_P, tsf_P):
    R = {r['item']: r for _, r in tr.iterrows()}

    def per(item):
        return R[item]['trial_wall_s'] / R[item]['units']
    h = {}
    # A: 1特徴ずつは 24特徴 × 100 fold × (1 + P) ラベル(並列は fold の中で)
    h['A_single'] = per('A_single') * 24 * 100 * (1 + a_P) / 3600
    h['A_drop'] = per('A_drop') * 100 * len(A_SEEDS) / 3600
    # B: 4入力 × (窓8 + ユークリッド) × 100 fold × 1001 ラベル
    h['B'] = per('B') * len(B_INPUTS) * (len(WINDOWS) + 1) * 100 * (1 + B_P) / 3600
    # C: 3入力 × 乱数3 × 100 fold × (P + まとまりの数)、R は置換なし
    nch = math.ceil(tsf_P / TSF_CHUNK)
    h['C_tsf'] = per('C_tsf') * (len(TSF_INPUTS) * len(TSF_SEEDS) * 100 * (tsf_P + nch) + len(TSF_SEEDS) * 100) / 3600
    h['C_imp'] = per('C_imp') * len(TSF_INPUTS) * (1 + IMP_PERMS) * len(IMP_SEEDS) / 3600
    return h


def make_plan(tr, log):
    steps = []
    a_P, tsf_P = A_P_DEFAULT, TSF_P_DEFAULT
    h = est_plan(tr, a_P, tsf_P)
    if sum(h.values()) > BUDGET_H:
        tsf_P = 100
        steps.append('TSF の置換を100回に')
        h = est_plan(tr, a_P, tsf_P)
        if sum(h.values()) > BUDGET_H:
            a_P = 100
            steps.append('A の1特徴ずつの置換を100回に')
            h = est_plan(tr, a_P, tsf_P)
    plan = {'A_single_P': a_P, 'A_seeds': A_SEEDS, 'B_P': B_P, 'B_windows': WINDOWS, 'B_inputs': B_INPUTS,
            'TSF_P': tsf_P, 'TSF_seeds': TSF_SEEDS, 'TSF_inputs': TSF_INPUTS, 'TSF_chunk': TSF_CHUNK,
            'IMP_seeds': IMP_SEEDS, 'IMP_perms': IMP_PERMS,
            'est_hours': {k: round(v, 3) for k, v in h.items()}, '_total_est_hours': round(sum(h.values()), 3),
            '_budget_hours': BUDGET_H, '_steps': steps}
    log(f'\n  決定(所要時間の規則、D-025): 合計の見積もり {sum(h.values()):.2f} 時間(予算 {BUDGET_H} 時間)。手順 {steps if steps else "減らさず"}')
    for k, v in h.items():
        log(f'    {k:9s} 見積もり {v:.2f} 時間')
    log(f'    A の1特徴ずつ 置換 {a_P} 回、B 置換 {B_P} 回、TSF 置換 {tsf_P} 回(乱数 {TSF_SEEDS})')
    with open(os.path.join(OUT, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    log('  計画を outputs/stage45/plan.json に保存')
    return plan


# ====================================================================== 本番
def add_time(item, wall):
    f = os.path.join(OUT, 'timing.csv')
    tim = pd.read_csv(f, encoding='utf-8-sig').to_dict('records') if os.path.exists(f) else []
    tim = [t for t in tim if t['item'] != item]
    tim.append({'item': item, 'wall_s': wall})
    pd.DataFrame(tim).to_csv(f, index=False, encoding='utf-8-sig')


def part_main(log):
    meta, y, X, sp, Yp = s43.load_data()
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    os.makedirs(RUNS, exist_ok=True)
    log(f'\n==== 本番(venv_aeon) 計画 outputs/stage45/plan.json(見積もり合計 {plan["_total_est_hours"]} 時間) ====')
    t_all = time.time()
    main_A(log, meta, y, X, sp, Yp, plan)
    log(f'  [A まで 累計 {(time.time() - t_all) / 3600:.2f} 時間]')
    main_B(log, meta, y, X, sp, Yp, plan)
    log(f'  [B まで 累計 {(time.time() - t_all) / 3600:.2f} 時間]')
    main_C(log, meta, y, X, sp, Yp, plan)
    log(f'\n本番の合計 {(time.time() - t_all) / 3600:.2f} 時間(このプロセスで計算した分)')
    summarize(log)


def main_A(log, meta, y, X, sp, Yp, plan):
    log('\n[A. Catch22・NP]')
    names = c22_names()
    f = os.path.join(RUNS, 'a_features.npz')
    if os.path.exists(f):
        F = np.load(f)['F']
    else:
        F = c22_transform(X['NP'], y)
        F2 = c22_transform(X['NP'] * 2.0, y)
        Fh = c22_transform(X['NP'] * 0.5, y)
        np.savez(f, F=F, F2=F2, Fh=Fh)
    P = plan['A_single_P']
    t0 = time.time()
    for j in range(24):
        fj = os.path.join(RUNS, f'a_single_{j:02d}.npz')
        if os.path.exists(fj) and int(np.load(fj)['P']) == P:
            continue
        auc, bacc, coefs = a_single(F, j, y, sp, Yp, P)
        np.savez(fj, auc=auc, bacc=bacc, coefs=coefs, P=P)
        log(f'  1特徴ずつ {j:2d} {names[j]}: 全体 AUC {np.nanmean(auc[:, 0]):.4f}  [{time.time() - t0:.0f} 秒]')
    add_time('A_single', time.time() - t0)
    t0 = time.time()
    fd = os.path.join(RUNS, 'a_dropone.npz')
    if not os.path.exists(fd):
        dauc, dimp, ok = a_dropone(X['NP'], F, y, sp, A_SEEDS)
        np.savez(fd, auc=dauc, imp=dimp, ok=ok)
        log(f'  1つ抜き・重要度: 乱数 {A_SEEDS} で計算、変換とスコアが Catch22Classifier と一致 {ok}  [{time.time() - t0:.0f} 秒]')
        add_time('A_drop', time.time() - t0)


def main_B(log, meta, y, X, sp, Yp, plan):
    log('\n[B. 1-NN の DTW の窓]')
    P = plan['B_P']
    t0 = time.time()
    for k in plan['B_inputs']:
        for w in list(plan['B_windows']) + ['euc']:
            tg = 'euc' if w == 'euc' else wtag(w)
            f = os.path.join(RUNS, f'b_{k}_{tg}.npz')
            if os.path.exists(f) and int(np.load(f)['P']) == P:
                continue
            Dm = b_dist(X[k], w)
            auc, bacc, S, Pd0 = b_eval(Dm, y, sp, Yp, P)
            np.savez(f, auc=auc, bacc=bacc, S=S, Pd0=Pd0, P=P, Dm=Dm)
            log(f'  {k:2s} {tg}: 全体 AUC {np.nanmean(auc[:, 0]):.4f}、95%点 {np.quantile(np.nanmean(auc[:, 1:], 0), .95):.4f}  '
                f'[{time.time() - t0:.0f} 秒]')
    add_time('B', time.time() - t0)


def main_C(log, meta, y, X, sp, Yp, plan):
    log('\n[C. TSF]')
    P, cs, seeds = plan['TSF_P'], plan['TSF_chunk'], plan['TSF_seeds']
    tag = json.dumps({'seeds': seeds})
    t0 = time.time()
    for k in plan['TSF_inputs']:
        for a in range(0, P, cs):
            b = min(a + cs, P)
            f = os.path.join(RUNS, f'tsf_{k}_p{a:04d}-{b:04d}.npz')
            if os.path.exists(f) and str(np.load(f, allow_pickle=True)['tag']) == tag:
                continue
            o = tsf_eval(X[k], y, sp, Yp[a:b], seeds)
            np.savez(f, tag=tag, S=o['S'], fold_auc=o['fold_auc'], seed_auc=o['seed_auc'], seed_bacc=o['seed_bacc'],
                     null=o['null'], seeds=np.array(seeds), wall=o['wall'], check_all=o['check_all'])
            add_time(f'C_tsf_{k}_p{a:04d}', o['wall'])
            log(f'  TSF {k:2s} 置換 {a}〜{b - 1}: 観測 AUC {o["seed_auc"].mean():.4f}(乱数別 {np.round(o["seed_auc"], 4).tolist()})、'
                f'確認 {o["check_all"]}  [{o["wall"]:.0f} 秒、累計 {(time.time() - t0) / 3600:.2f} 時間]')
        combine_tsf(k, P, cs, seeds, log)
    f = os.path.join(RUNS, 'tsf_R_noperm.npz')
    if not os.path.exists(f):
        o = tsf_eval(X['R'], y, sp, Yp[:0], seeds)
        np.savez(f, S=o['S'], fold_auc=o['fold_auc'], seed_auc=o['seed_auc'], seed_bacc=o['seed_bacc'], seeds=np.array(seeds),
                 wall=o['wall'], check_all=o['check_all'])
        add_time('C_tsf_R', o['wall'])
        log(f'  TSF R(参考、置換なし): 全体 AUC {o["seed_auc"].mean():.4f}  [{o["wall"]:.0f} 秒]')
    log('  時間方向の重要度(全120件、乱数0〜4、帰無は置換0〜49)')
    for k in plan['TSF_inputs']:
        f = os.path.join(RUNS, f'tsf_imp_{k}.npz')
        if os.path.exists(f):
            continue
        t1 = time.time()
        ob, nl = tsf_importance(X[k], y, Yp, plan['IMP_seeds'], plan['IMP_perms'])
        np.savez(f, obs=ob, null=nl)
        add_time(f'C_imp_{k}', time.time() - t1)
        log(f'    {k}: 完了 [{time.time() - t1:.0f} 秒]')


def combine_tsf(k, P, cs, seeds, log):
    zs = [np.load(os.path.join(RUNS, f'tsf_{k}_p{a:04d}-{min(a + cs, P):04d}.npz'), allow_pickle=True) for a in range(0, P, cs)]
    sa = np.array([z['seed_auc'] for z in zs])
    same = bool(np.allclose(sa, sa[0], atol=1e-12, rtol=0))
    null = np.vstack([z['null'] for z in zs])
    np.savez(os.path.join(RUNS, f'tsf_{k}_final.npz'), S=zs[0]['S'], fold_auc=zs[0]['fold_auc'], seed_auc=zs[0]['seed_auc'],
             seed_bacc=zs[0]['seed_bacc'], null=null, seeds=np.array(seeds), chunks_same_obs=same,
             check_all=bool(all(bool(z['check_all']) for z in zs)))
    log(f'  TSF {k}: まとまり {len(zs)} 個の観測の全体 AUC が一致 {same}、帰無分布 {null.shape[0]} 回')


# ====================================================================== まとめ
def pval(null, a):
    return (1 + np.sum(null >= a)) / (1 + len(null))


def summarize(log):
    meta, y, X, sp, Yp = s43.load_data()
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    log('\n==== まとめ ====')
    nperm_rows = []
    A = summarize_A(log, meta, y, X, sp, nperm_rows)
    B = summarize_B(log, meta, y, X, sp, plan, nperm_rows)
    C = summarize_C(log, meta, y, plan, nperm_rows)
    cmp_ = pd.DataFrame(nperm_rows)
    cmp_.to_csv(os.path.join(OUT, 'comparisons.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[置換ありの比較の数] {len(cmp_)} 個、そのうち補正前の p < 0.05 は {int((cmp_.p < 0.05).sum())} 個 '
        f'(A {int((cmp_[cmp_.part == "A"].p < 0.05).sum())}/{int((cmp_.part == "A").sum())}、'
        f'B {int((cmp_[cmp_.part == "B"].p < 0.05).sum())}/{int((cmp_.part == "B").sum())}、'
        f'C {int((cmp_[cmp_.part == "C"].p < 0.05).sum())}/{int((cmp_.part == "C").sum())})')
    plot_A(A)
    plot_B(B)
    plot_C(C)


def summarize_A(log, meta, y, X, sp, nperm_rows):
    from scipy.stats import spearmanr
    names = c22_names()
    z = np.load(os.path.join(RUNS, 'a_features.npz'))
    F, F2, Fh = z['F'], z['F2'], z['Fh']
    feat = []
    for j, nm in enumerate(names):
        inv = bool(np.allclose(F[:, j], F2[:, j], rtol=1e-6, atol=1e-10) and np.allclose(F[:, j], Fh[:, j], rtol=1e-6, atol=1e-10))
        feat.append({'j': j, 'name': nm, 'desc': C22_DESC[nm], 'z_normalised_before': nm in Z_BEFORE, 'scale_invariant': inv,
                     'n_unique': int(len(np.unique(F[:, j]))), 'n_zero': int(np.sum(F[:, j] == 0)),
                     'mean_hi': float(F[y == 1, j].mean()), 'mean_lo': float(F[y == 0, j].mean())})
    feat = pd.DataFrame(feat)
    feat.to_csv(os.path.join(OUT, 'catch22_features.csv'), index=False, encoding='utf-8-sig')
    log('\n[A-0 特徴量の表(z 正規化の有無と、×2・×0.5 で値が変わらないか)]')
    log(feat[['j', 'name', 'z_normalised_before', 'scale_invariant', 'n_unique', 'n_zero']].to_string(index=False))
    # ---- 1特徴ずつ
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = []
    for j, nm in enumerate(names):
        q = np.load(os.path.join(RUNS, f'a_single_{j:02d}.npz'))
        auc, bacc, coefs = q['auc'], q['bacc'], q['coefs']
        a = float(np.nanmean(auc[:, 0]))
        null = np.nanmean(auc[:, 1:], axis=0)
        b = float(np.nanmean(bacc[:, 0]))
        nb = np.nanmean(bacc[:, 1:], axis=0)
        zf = StandardScaler().fit_transform(F[:, [j]])
        cf = float(LogisticRegression(C=1.0, max_iter=1000).fit(zf, y).coef_.ravel()[0])
        p = pval(null, a)
        lo, hi = s44.wilson(p, len(null))
        rows.append({'j': j, 'name': nm, 'auc': a, 'auc_null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': len(null),
                     'wilson_lo': lo, 'wilson_hi': hi, 'bacc': b, 'p_bacc': pval(nb, b),
                     'coef_full': cf, 'direction': '多収で大きい' if cf > 0 else ('多収で小さい' if cf < 0 else '0'),
                     'frac_folds_same_sign': float(np.mean(np.sign(coefs) == np.sign(cf))) if cf != 0 else np.nan,
                     'scale_invariant': feat.scale_invariant[j]})
        nperm_rows.append({'part': 'A', 'config': f'catch22_single_{nm}', 'auc': a, 'p': p, 'n_perm': len(null)})
    single = pd.DataFrame(rows)
    single.to_csv(os.path.join(OUT, 'catch22_single.csv'), index=False, encoding='utf-8-sig')
    log('\n[A-1 1特徴ずつの LR(置換あり)]')
    log(single.sort_values('auc', ascending=False)[['j', 'name', 'auc', 'auc_null_q95', 'p', 'direction', 'frac_folds_same_sign',
                                                    'scale_invariant']].round(4).to_string(index=False))
    # ---- 1つ抜き
    q = np.load(os.path.join(RUNS, 'a_dropone.npz'))
    dauc, imp = q['auc'], q['imp']
    full_seed = np.nanmean(dauc[:, :, 0], axis=1)
    z43 = np.load(os.path.join(O43, 'runs', 'catch22_NP.npz'), allow_pickle=True)
    same43 = bool(np.allclose(full_seed, z43['seed_auc'], atol=1e-12))
    drop = []
    for j, nm in enumerate(names):
        ds = np.nanmean(dauc[:, :, j + 1], axis=1)
        drop.append({'j': j, 'name': nm, 'auc_full': float(full_seed.mean()), 'auc_drop': float(ds.mean()),
                     'decrease': float(full_seed.mean() - ds.mean()), 'decrease_by_seed': ' '.join(f'{x:.4f}' for x in full_seed - ds),
                     'n_seeds_decrease_pos': int(np.sum(full_seed - ds > 0))})
    drop = pd.DataFrame(drop).sort_values('decrease', ascending=False)
    drop['rank'] = np.arange(1, len(drop) + 1)
    drop.to_csv(os.path.join(OUT, 'catch22_dropone.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[A-2 1つ抜き(ランダムフォレスト、乱数 {A_SEEDS})] 全特徴の全体 AUC {full_seed.mean():.4f}(乱数別 {np.round(full_seed, 4).tolist()}、'
        f'段階43の保存値と一致 {same43}、変換とスコアの確認 {bool(q["ok"])})')
    log(drop[['rank', 'j', 'name', 'auc_drop', 'decrease', 'n_seeds_decrease_pos']].round(4).to_string(index=False))
    # ---- 重要度
    im = imp.mean(axis=(0, 1))
    rfi = pd.DataFrame({'j': range(24), 'name': names, 'importance': im,
                        'importance_sd_over_seeds': imp.mean(axis=1).std(axis=0)}).sort_values('importance', ascending=False)
    rfi['rank'] = np.arange(1, 25)
    rfi.to_csv(os.path.join(OUT, 'catch22_rf_importance.csv'), index=False, encoding='utf-8-sig')
    log('\n[A-3 ランダムフォレストの重要度(fold と乱数の平均)]')
    log(rfi[['rank', 'j', 'name', 'importance']].round(4).to_string(index=False))
    # ---- 相関
    fs = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39', 'field_summaries.csv'), encoding='utf-8-sig')
    ev = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38', 'rain_events.csv'), encoding='utf-8-sig')
    assert np.array_equal(fs.field_id.values, meta.field_id.values) and np.array_equal(fs.year.values, meta.year.values)
    nev = meta[['field_id', 'year']].merge(ev.groupby(['field_id', 'year']).size().rename('n').reset_index(), how='left').n
    assert nev.notna().all()
    xnp = X['NP'][:, 0, :]
    V = {'NP_mean': xnp.mean(1), 'RISE_mean': fs.RISE.values, 'n_events': nev.values.astype(float),
         'NP_late_mean': xnp[:, WIN['W3'][0] - 1:WIN['W3'][1]].mean(1)}
    grp = meta.muniyear.values

    def cen(v):
        return v - pd.Series(v).groupby(grp).transform('mean').values

    def rho(a, b):
        if np.nanstd(a) == 0 or np.nanstd(b) == 0:
            return np.nan
        return float(spearmanr(a, b).statistic)
    crow = []
    for j, nm in enumerate(names):
        r = {'j': j, 'name': nm}
        for vn, v in V.items():
            r[f'rho_{vn}'] = rho(F[:, j], v)
            r[f'rho_{vn}_within'] = rho(cen(F[:, j]), cen(v))
        known = [r[f'rho_{v}{s}'] for v in ['NP_mean', 'RISE_mean', 'n_events'] for s in ['', '_within']]
        r['max_abs_rho_known'] = float(np.nanmax(np.abs(known))) if np.isfinite(known).any() else np.nan
        crow.append(r)
    corr = pd.DataFrame(crow)
    corr.to_csv(os.path.join(OUT, 'catch22_corr.csv'), index=False, encoding='utf-8-sig')
    vv = pd.DataFrame({f'{a}~{b}': [rho(V[a], V[b]), rho(cen(V[a]), cen(V[b]))] for a in V for b in V if a < b}, index=['all', 'within']).T
    log('\n[A-4 ほかの量どうしの Spearman(参考)]\n' + vv.round(3).to_string())
    log('\n[A-4 24特徴とほかの量の Spearman(全体 / 市町村×年の中で中心化)]')
    log(corr.round(3).to_string(index=False))
    Rm = pd.DataFrame([[rho(F[:, a], F[:, b]) for b in range(24)] for a in range(24)], index=names, columns=names)
    Rm.to_csv(os.path.join(OUT, 'catch22_corr_matrix.csv'), encoding='utf-8-sig')
    strong = [(names[a], names[b], Rm.iloc[a, b]) for a in range(24) for b in range(a + 1, 24) if abs(Rm.iloc[a, b]) >= 0.9]
    log(f'\n[A-5 24特徴どうしの |ρ| ≥ 0.9 の組] {len(strong)} 組')
    for a_, b_, r_ in strong:
        log(f'    {a_} ~ {b_}: {r_:+.3f}')
    # ---- 読み方
    sig = set(single.name[single.p < 0.05])
    top5 = drop[(drop['rank'] <= 5) & (drop.decrease > 0)]
    top5set = set(top5.name)
    cand = [n for n in names if n in sig and n in top5set]
    log('\n[A の読み方(D-025)]')
    log(f'  1特徴ずつで p < 0.05: {sorted(sig, key=names.index) if sig else "なし"}')
    log(f'  抜いたときの低下の上位5個(低下 > 0): {list(top5.name)}')
    verdict = []
    if not sig:
        verdict.append('単独で効く特徴は無く、複数の特徴の組み合わせで識別している')
    for n in cand:
        r = corr[corr.name == n].iloc[0]
        if r.max_abs_rho_known >= 0.7:
            verdict.append(f'{n}: 候補。すでに分かっている量の言い換え(最大 |ρ| {r.max_abs_rho_known:.2f})')
        else:
            verdict.append(f'{n}: 候補。減少の大きさ以外の性質が効いている可能性(既知の量との最大 |ρ| {r.max_abs_rho_known:.2f})')
    if sig and not cand:
        verdict.append('両方に入る特徴量(候補)は無かった')
    for v in verdict:
        log(f'  → {v}')
    return {'feat': feat, 'single': single, 'drop': drop, 'rfi': rfi, 'corr': corr, 'cand': cand, 'verdict': verdict}


def summarize_B(log, meta, y, X, sp, plan, nperm_rows):
    rows = []
    obs = (meta.flower_source.values == 'obs')
    orow = []
    z44 = np.load(os.path.join(O44, 'runs', 'knn_dtw_N_final.npz'), allow_pickle=True)
    checks = []
    for k in plan['B_inputs']:
        for w in list(plan['B_windows']) + ['euc']:
            tg = 'euc' if w == 'euc' else wtag(w)
            q = np.load(os.path.join(RUNS, f'b_{k}_{tg}.npz'))
            auc, bacc = q['auc'], q['bacc']
            a = float(np.nanmean(auc[:, 0]))
            null = np.nanmean(auc[:, 1:], axis=0)
            nb = np.nanmean(bacc[:, 1:], axis=0)
            b = float(np.nanmean(bacc[:, 0]))
            p = pval(null, a)
            lo, hi = s44.wilson(p, len(null))
            nullpair = np.c_[nb, null]
            rec = {'input': k, 'distance': 'ユークリッド(段階43と同じ、平方根あり)' if w == 'euc' else 'DTW(aeon、二乗誤差の累積)',
                   'window': np.nan if w == 'euc' else w, 'days': 0 if w == 'euc' else days_of(w), 'auc': a,
                   'auc_null_q95': float(np.quantile(null, .95)), 'p': p, 'n_perm': len(null), 'wilson_lo': lo, 'wilson_hi': hi,
                   'bacc': b, 'p_bacc': pval(nb, b), 'main': k in B_MAIN}
            # 確認
            if w == 0.1 or w == 'euc':
                m = 'knn_dtw' if w == 0.1 else 'knn_euc'
                z43 = np.load(os.path.join(O43, 'runs', f'{m}_{k}.npz'), allow_pickle=True)
                rec['same_as_s43_obs'] = bool(np.isclose(a, float(np.mean(z43['seed_auc'])), atol=1e-12))
                rec['same_as_s43_null200'] = bool(np.allclose(nullpair[:len(z43['null'])], z43['null'], atol=1e-12))
                if w == 0.1 and k == 'N':
                    rec['same_as_s44_null1000'] = bool(np.allclose(nullpair, z44['null'], atol=1e-12))
                checks.append(rec)
            rows.append(rec)
            nperm_rows.append({'part': 'B', 'config': f'knn_{k}_{tg}', 'auc': a, 'p': p, 'n_perm': len(null)})
        # 窓0 の DTW とユークリッドの最近傍の予測
        p0 = np.load(os.path.join(RUNS, f'b_{k}_{wtag(0.0)}.npz'))['Pd0']
        pe = np.load(os.path.join(RUNS, f'b_{k}_euc.npz'))['Pd0']
        checks.append({'input': k, 'same_pred_w0_euc': bool(np.array_equal(p0, pe))})
        # 実測の件だけ
        if k in B_MAIN:
            for w in [0.0, 0.1]:
                Dm = np.load(os.path.join(RUNS, f'b_{k}_{wtag(w)}.npz'))['Dm']
                fa = b_obs_only(Dm, y, sp, obs)
                full = float(np.nanmean(np.load(os.path.join(RUNS, f'b_{k}_{wtag(w)}.npz'))['auc'][:, 0]))
                orow.append({'input': k, 'window': w, 'days': days_of(w), 'auc_obs92': float(np.nanmean(fa)),
                             'n_folds_used': int(np.isfinite(fa).sum()), 'auc_all120': full})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'dtw_window.csv'), index=False, encoding='utf-8-sig')
    o = pd.DataFrame(orow)
    o.to_csv(os.path.join(OUT, 'dtw_window_obs.csv'), index=False, encoding='utf-8-sig')
    log('\n[B. 1-NN の窓の幅(置換1000回)]')
    log(d[['input', 'window', 'days', 'auc', 'auc_null_q95', 'p', 'wilson_lo', 'wilson_hi', 'p_bacc']].round(4).to_string(index=False))
    log('\n[B の確認]')
    for c in checks:
        log('  ' + ', '.join(f'{kk} {vv}' for kk, vv in c.items() if kk in ('input', 'window', 'distance') or kk.startswith('same')))
    log('\n[B 参考: 実測の開花日の92件だけ(学習・テストとも、置換なし)]')
    log(o.round(4).to_string(index=False))
    # 読み方
    log('\n[B の読み方(D-025)]')
    verdict = {}
    for k in B_MAIN:
        g = d[(d.input == k) & d.window.notna()].set_index('window')
        small = [0.02, 0.05, 0.1]
        large = [0.2, 0.3, 1.0]
        cond = (g.loc[0.0, 'p'] >= 0.05) and any(g.loc[w, 'p'] < 0.05 for w in small) and \
            all(g.loc[w, 'p'] >= 0.05 for w in large) and all(g.loc[w, 'auc'] < max(g.loc[s, 'auc'] for s in small) for w in large)
        shape = '、'.join(f'{w:g}({days_of(w)}日) {g.loc[w, "auc"]:.3f}{"*" if g.loc[w, "p"] < 0.05 else ""}' for w in WINDOWS)
        ob = o[o.input == k].set_index('window')
        d_obs = ob.loc[0.1, 'auc_obs92'] - ob.loc[0.0, 'auc_obs92']
        d_all = ob.loc[0.1, 'auc_all120'] - ob.loc[0.0, 'auc_all120']
        v = '数日程度の時間のずれを許すことが効いている' if cond else '「数日程度のずれを許すことが効く」の形には当てはまらない(形を記述する)'
        v2 = ('実測の件だけでは窓0と0.1の差が小さくなり、開花日の予測のずれを吸収している可能性がある(置換なしの記述)' if d_obs < d_all
              else '実測の件だけでも窓0と0.1の差は小さくならず、開花日の予測のずれの吸収では説明しにくい(置換なしの記述)')
        verdict[k] = (v, v2, d_obs, d_all)
        log(f'  {k}: {shape}(* = p < 0.05)')
        log(f'    → {v}')
        log(f'    → 窓0.1 − 窓0: 全120件 {d_all:+.4f}、実測92件 {d_obs:+.4f} → {v2}')
    return {'d': d, 'o': o, 'verdict': verdict}


def summarize_C(log, meta, y, plan, nperm_rows):
    s43s = pd.read_csv(os.path.join(s43.DATA, 'ref_summary.csv'), encoding='utf-8-sig').set_index('input')
    rows = []
    for k in plan['TSF_inputs']:
        z = np.load(os.path.join(RUNS, f'tsf_{k}_final.npz'), allow_pickle=True)
        null = z['null']
        a, b = float(np.mean(z['seed_auc'])), float(np.mean(z['seed_bacc']))
        p = pval(null[:, 1], a)
        lo, hi = s44.wilson(p, len(null))
        rows.append({'input': k, 'seeds': ' '.join(map(str, z['seeds'])), 'n_perm': len(null), 'auc': a,
                     'seed_auc': ' '.join(f'{x:.4f}' for x in z['seed_auc']), 'seed_range': float(np.ptp(z['seed_auc'])),
                     'bacc': b, 'null_mean': float(null[:, 1].mean()), 'auc_null_q95': float(np.quantile(null[:, 1], .95)), 'p': p,
                     'wilson_lo': lo, 'wilson_hi': hi, 'p_bacc': pval(null[:, 0], b), 'chunks_same_obs': bool(z['chunks_same_obs']),
                     'check': bool(z['check_all']), 'ref_auc': float(s43s.loc[k, 'auc']), 'ref_p': float(s43s.loc[k, 'p'])})
        nperm_rows.append({'part': 'C', 'config': f'tsf_{k}', 'auc': a, 'p': p, 'n_perm': len(null)})
    zr = np.load(os.path.join(RUNS, 'tsf_R_noperm.npz'), allow_pickle=True)
    rows.append({'input': 'R', 'seeds': ' '.join(map(str, zr['seeds'])), 'n_perm': 0, 'auc': float(np.mean(zr['seed_auc'])),
                 'seed_auc': ' '.join(f'{x:.4f}' for x in zr['seed_auc']), 'seed_range': float(np.ptp(zr['seed_auc'])),
                 'bacc': float(np.mean(zr['seed_bacc'])), 'check': bool(zr['check_all']), 'ref_auc': float(s43s.loc['R', 'auc']),
                 'ref_p': float(s43s.loc['R', 'p'])})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(OUT, 'tsf_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[C. TSF の評価(置換は市町村×年の中)]')
    log(sm[['input', 'n_perm', 'auc', 'seed_auc', 'auc_null_q95', 'p', 'wilson_lo', 'wilson_hi', 'p_bacc', 'ref_auc', 'ref_p']]
        .round(4).to_string(index=False))
    # 時間方向の重要度
    irows, nrows, wrows, curves = [], [], [], {}
    stats = ['mean', 'std', 'slope']
    for k in plan['TSF_inputs']:
        q = np.load(os.path.join(RUNS, f'tsf_imp_{k}.npz'))
        ob, nl = q['obs'], q['null']                    # (3, T), (n_perm, 3, T)
        tot, ntot = ob.sum(0), nl.sum(1)
        curves[k] = (ob, nl)
        for t in range(T):
            r = {'input': k, 't': t + 1, 'total': tot[t], 'null_mean': ntot[:, t].mean(), 'null_q025': np.quantile(ntot[:, t], .025),
                 'null_q975': np.quantile(ntot[:, t], .975)}
            for qi, st in enumerate(stats):
                r[st] = ob[qi, t]
            r['above_null_q975'] = tot[t] > r['null_q975']
            irows.append(r)
            for i in range(len(nl)):
                nrows.append({'input': k, 'perm': i, 't': t + 1, 'total': ntot[i, t], 'mean': nl[i, 0, t], 'std': nl[i, 1, t],
                              'slope': nl[i, 2, t]})
        for part, (o_, n_) in [('合計', (tot, ntot))] + [(st, (ob[qi], nl[:, qi])) for qi, st in enumerate(stats)]:
            for w, (a, b) in WIN.items():
                sh = o_[a - 1:b].sum() / o_.sum()
                nsh = n_[:, a - 1:b].sum(1) / n_.sum(1)
                wrows.append({'input': k, 'statistic': part, 'window': w, 't_from': a, 't_to': b, 'day_share': (b - a + 1) / T,
                              'share_obs': sh, 'share_null_mean': nsh.mean(), 'share_null_q025': np.quantile(nsh, .025),
                              'share_null_q975': np.quantile(nsh, .975), 'frac_null_ge_obs': float(np.mean(nsh >= sh)),
                              'above_null_q975': bool(sh > np.quantile(nsh, .975)), 'below_null_q025': bool(sh < np.quantile(nsh, .025))})
    pd.DataFrame(irows).to_csv(os.path.join(OUT, 'tsf_temporal_importance.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(nrows).to_csv(os.path.join(OUT, 'tsf_temporal_importance_null.csv'), index=False, encoding='utf-8-sig')
    ws = pd.DataFrame(wrows)
    ws.to_csv(os.path.join(OUT, 'tsf_window_share.csv'), index=False, encoding='utf-8-sig')
    log('\n[C 時間方向の重要度の窓ごとの割合(合計)]')
    log(ws[ws.statistic == '合計'][['input', 'window', 'day_share', 'share_obs', 'share_null_mean', 'share_null_q025', 'share_null_q975',
                                   'frac_null_ge_obs']].round(4).to_string(index=False))
    log('\n[C 統計量別の割合(記述)]')
    log(ws[ws.statistic != '合計'][['input', 'statistic', 'window', 'share_obs', 'share_null_q025', 'share_null_q975']]
        .round(4).to_string(index=False))
    # 読み方
    log('\n[C の読み方(D-025)]')
    sig = [r['input'] for r in rows if r['n_perm'] and r['p'] < 0.05]
    verdict = {}
    if not sig:
        verdict['_'] = 'TSF はどの入力でも当たらず、TSF では時期の結論を確かめられなかった(重要度は記述にとどめる)'
        log(f'  → {verdict["_"]}')
    for k in sig:
        g = ws[(ws.input == k) & (ws.statistic == '合計')].set_index('window')
        if g.loc['W3', 'above_null_q975']:
            verdict[k] = 'MiniRocket 以外の手法でも後半が効くと出た(段階40〜42の時期の結論を支える)'
        else:
            verdict[k] = 'W3 に集中しない(段階40〜42の結論とは別の形。形を記述する)'
        log(f'  {k}(p < 0.05): W1 {g.loc["W1", "share_obs"]:.3f}・W2 {g.loc["W2", "share_obs"]:.3f}・W3 {g.loc["W3", "share_obs"]:.3f}'
            f'(W3 の帰無 [{g.loc["W3", "share_null_q025"]:.3f}, {g.loc["W3", "share_null_q975"]:.3f}]) → {verdict[k]}')
    for k in plan['TSF_inputs']:
        if k not in sig:
            log(f'  {k}: p ≥ 0.05 なので重要度は解釈しない(記述のみ)')
    return {'sm': sm, 'ws': ws, 'curves': curves, 'sig': sig, 'verdict': verdict}


# ====================================================================== 図
def plot_A(A):
    plt = s43._mpl()
    single = A['single'].sort_values('auc')
    drop = A['drop'].set_index('name').loc[single.name]
    fig, axs = plt.subplots(1, 2, figsize=(14, 8.5), sharey=True)
    yy = np.arange(len(single))
    ax = axs[0]
    col = [s43.C_RED if p < 0.05 else s43.MUTED for p in single.p]
    ax.barh(yy, single.auc - 0.5, left=0.5, color=col, height=0.7)
    ax.plot(single.auc_null_q95, yy, '|', color=s43.INK, ms=10, mew=1.5, label='置換の95%点')
    ax.axvline(0.5, color=s43.MUTED, lw=0.8)
    for i, (_, r) in enumerate(single.iterrows()):
        ax.text(max(r.auc, r.auc_null_q95) + 0.005, i, f'p={r.p:.3f}{" ↑" if r.coef_full > 0 else " ↓"}', va='center', fontsize=7.5,
                color=s43.INK)
    ax.set_yticks(yy, [f'{n}{"" if s else " ※"}' for n, s in zip(single.name, single.scale_invariant)], fontsize=7.5)
    ax.set_xlabel('全体 AUC(1特徴だけの LR)')
    ax.set_title('1特徴ずつの LR(赤 = p < 0.05、↑ = 多収で大きい、※ = 値の大きさに依存)', loc='left', fontsize=10, color=s43.INK)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    s43.style(ax)
    ax = axs[1]
    ax.barh(yy, drop.decrease.values, color=[s43.C_HI if v > 0 else s43.GRID for v in drop.decrease.values], height=0.7)
    ax.axvline(0, color=s43.MUTED, lw=0.8)
    ax.set_xlabel('その特徴を抜いたときの全体 AUC の低下(ランダムフォレスト、乱数0〜2の平均)')
    ax.set_title('1つ抜き(記述、置換なし)', loc='left', fontsize=10, color=s43.INK)
    s43.style(ax)
    fig.suptitle('段階45 A: Catch22・NP の24特徴', fontsize=12, color=s43.INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, 'fig_catch22.png'), dpi=150)
    plt.close(fig)


def plot_B(B):
    plt = s43._mpl()
    d = B['d']
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, k in zip(axs, B_INPUTS):
        g = d[(d.input == k) & d.window.notna()].sort_values('window')
        x = np.arange(len(g))
        ax.plot(x, g.auc, 'o-', color=s43.C_HI, lw=2, label='全体 AUC(DTW)')
        ax.plot(x, g.auc_null_q95, '--', color=s43.MUTED, lw=1, label='置換1000回の95%点')
        for xi, (_, r) in zip(x, g.iterrows()):
            if r.p < 0.05:
                ax.plot(xi, r.auc, 'o', color=s43.C_RED, ms=8, mfc='none', mew=1.5)
        e = d[(d.input == k) & d.window.isna()].iloc[0]
        ax.plot([0], [e.auc], 's', color=s43.C_LO, ms=6, label=f'ユークリッド(段階43) {e.auc:.3f}')
        ax.axhline(0.5, color=s43.MUTED, lw=0.6)
        ax.set_xticks(x, [f'{w:g}\n{days_of(w)}日' for w in g.window], fontsize=7.5)
        ax.set_xlabel('DTW の窓の幅(上)と許すずれの日数(下)', fontsize=8.5)
        ax.set_title(f'{s43.INAME[k]}{"(主)" if k in B_MAIN else "(参考)"}', loc='left', fontsize=9.5, color=s43.INK)
        s43.style(ax)
    axs[0].set_ylabel('全体 AUC')
    axs[0].legend(frameon=False, fontsize=7.5, loc='lower left')
    fig.suptitle('段階45 B: 1-NN の DTW の窓の幅と全体 AUC(赤い丸 = p < 0.05)', fontsize=12, color=s43.INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, 'fig_dtw_window.png'), dpi=150)
    plt.close(fig)


def plot_C(C):
    plt = s43._mpl()
    O40 = os.path.join(ROCKET_DIR, 'outputs', 'stage40')
    O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
    s41 = pd.read_csv(os.path.join(O41, 'sliding_curve.csv'), encoding='utf-8-sig')
    s40 = pd.read_csv(os.path.join(O40, 'sliding_curve.csv'), encoding='utf-8-sig')
    sm = C['sm'].set_index('input')
    ks = list(C['curves'])
    fig, axs = plt.subplots(len(ks), 2, figsize=(14, 3.6 * len(ks)), sharex=True, squeeze=False)
    t = np.arange(1, T + 1)
    cols = {'mean': '#1f9e74', 'std': '#9b59b6', 'slope': s43.C_LO}
    lab = {'mean': '平均', 'std': '標準偏差', 'slope': '傾き'}
    for i, k in enumerate(ks):
        ob, nl = C['curves'][k]
        tot, ntot = ob.sum(0), nl.sum(1)
        ax = axs[i, 0]
        ax.fill_between(t, np.quantile(ntot, .025, axis=0), np.quantile(ntot, .975, axis=0), color='#d8d6cf', alpha=0.8, lw=0,
                        label='置換50回の95%の帯')
        ax.plot(t, ntot.mean(0), color=s43.MUTED, lw=1, ls='--', label='置換の平均')
        ax.plot(t, tot, color=s43.C_HI, lw=2, label='実データ(合計、乱数0〜4の平均)')
        for qi, st in enumerate(['mean', 'std', 'slope']):
            ax.plot(t, ob[qi], color=cols[st], lw=0.9, alpha=0.8, label=lab[st])
        for w, (a, b) in WIN.items():
            ax.axvline(b + 0.5, color=s43.MUTED, lw=0.6, ls=':')
        r = sm.loc[k]
        ax.set_title(f'{s43.INAME[k]}: TSF の時間方向の重要度(全体 AUC {r.auc:.3f}、p = {r.p:.3f}'
                     f'{"" if r.p < 0.05 else "、当たっていないので解釈しない"})', loc='left', fontsize=9.5, color=s43.INK)
        ax.set_ylabel('不純度の減少の和')
        s43.style(ax)
        ax = axs[i, 1]
        if k == 'NP':
            g = s40[s40.config.str.startswith('SB_')].copy()
            src = '段階40'
        else:
            g = s41[(s41.input == k) & s41.config.str.contains('_SB_')].copy()
            src = '段階41'
        g = g.sort_values('t_center')
        ax.plot(g.t_center, -g.diff_vs_full, 'o-', color=s43.C_LO, ms=4)
        ax.fill_between(g.t_center, -g.diff_q975, -g.diff_q025, color=s43.C_LO, alpha=0.12, lw=0)
        ax.axhline(0, color=s43.MUTED, lw=0.8)
        for w, (a, b) in WIN.items():
            ax.axvline(b + 0.5, color=s43.MUTED, lw=0.6, ls=':')
        ax.set_title(f'{src}: その15日を消したときの AUC の低下(MiniRocket、帯 = 95%区間)', loc='left', fontsize=9.5, color=s43.INK)
        ax.set_ylabel('AUC の低下')
        s43.style(ax)
    axs[0, 0].legend(frameon=False, fontsize=7.5, ncol=2)
    axs[-1, 0].set_xlabel('開花後の日数 t')
    axs[-1, 1].set_xlabel('窓の中心(開花後の日数)')
    fig.suptitle('段階45 C: TSF の時間方向の重要度(左)と段階40・41の MiniRocket のスライディング窓(右)。点線 = W1・W2・W3 の境目',
                 fontsize=11.5, color=s43.INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, 'fig_tsf_importance.png'), dpi=150)
    plt.close(fig)


# ====================================================================== venv_rocket: 参照との差
def part_post(log):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
    import run_stage41 as s41
    s43.s27 = s41.s38.s27
    meta, y, X, sp, Yp = s43.load_data()
    log('\n==== post(venv_rocket): TSF − 参照(sktime の MiniRocket)、市町村単位のクラスターブートストラップ2000回(diffs_seed_norm) ====')
    res, pairs = {}, []
    for k in TSF_INPUTS:
        z = np.load(os.path.join(RUNS, f'tsf_{k}_final.npz'), allow_pickle=True)
        res[f'tsf_{k}'] = {'S': z['S'], 'seed': [{'all_auc': a} for a in z['seed_auc']]}
        rz = np.load(os.path.join(s43.DATA, f'ref_{k}.npz'))
        res[f'ref_{k}'] = {'S': rz['S'], 'seed': [{'all_auc': a} for a in rz['all_auc']]}
        pairs.append((f'tsf_{k}', f'ref_{k}'))
    dd, _ = s43.diffs_seed_norm(res, pairs, meta, sp, 2000, '120件')
    dd['input'] = [p[0].split('_', 1)[1] for p in pairs]
    dd['ci_contains_0'] = (dd.boot_q025 <= 0) & (dd.boot_q975 >= 0)
    dd.to_csv(os.path.join(OUT, 'tsf_diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(dd[['input', 'point_fold_mean', 'point_pooled_pairs', 'boot_q025', 'boot_q975', 'ci_contains_0']].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['trial', 'plan', 'main', 'summary', 'post'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log, fh = s43.open_log(os.path.join(OUT, 'run_log.txt'), append=True)
    t0 = time.time()
    log(f'\n######## 段階45 --part {args.part}  {time.strftime("%Y-%m-%d %H:%M:%S")}  Python {sys.version.split()[0]}  '
        f'({sys.executable})  並列数 {N_JOBS}')
    if args.part == 'trial':
        part_trial(log)
    elif args.part == 'plan':
        make_plan(pd.read_csv(os.path.join(OUT, 'trial', 'trial_timing.csv'), encoding='utf-8-sig'), log)
    elif args.part == 'main':
        part_main(log)
    elif args.part == 'summary':
        summarize(log)
    elif args.part == 'post':
        part_post(log)
    log(f'--part {args.part} の時間 {time.time() - t0:.0f} 秒')
    fh.close()


if __name__ == '__main__':
    main()
