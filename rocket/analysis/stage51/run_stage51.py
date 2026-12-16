"""段階51: 圃場ごとの当たり・外れの分析(手法どうしの比較と、外れる圃場の特徴、探索。EXP-060、D-031)

モデルは作らない・圃場を除いて評価し直さない。p は補正前(D-021)。

部分(--part)と環境
  trial_aeon (venv_aeon)   C22・RDST の1ラベルあたりの時間を測る → outputs/stage51/trial_aeon.json
  trial_mr   (venv_rocket) MR の乱数1つ分の時間を測り、plan.json を作る(予算6時間を超えるなら RDST の帰無を省く)
  aeon       (venv_aeon)   C22_NP・DTW_N・LS1_NP・RDST_NP の観測 + 置換200回のスコア(手法・乱数ごとに保存、再開可)
  mr         (venv_rocket) MR_NP・MR_N・MR_D の観測 + 置換200回のスコア(入力・乱数ごとに保存、再開可)
  analyze    (venv_rocket) pair rate・問い1〜3・図・CSV

  リポジトリのルートから:
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage51\\run_stage51.py --part trial_aeon
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage51\\run_stage51.py --part trial_mr
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage51\\run_stage51.py --part aeon
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage51\\run_stage51.py --part mr
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage51\\run_stage51.py --part analyze
"""
import argparse
import datetime
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
ROOT_DIR = os.path.dirname(ROCKET_DIR)
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
O43 = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
O45 = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
D38 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38')
DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage51')
SC = os.path.join(DATA, 'scores')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage51')
P = 200
BUDGET_H = 6.0
N_JOBS = 20
J_LS = 7                     # 段階45の F の列7 = longstretch1

# 名前: (環境, 段階43の手法名, 入力, 乱数)
METHODS = {
    'MR_NP': ('rocket', 'ref', 'NP', list(range(10))),
    'MR_N': ('rocket', 'ref', 'N', list(range(10))),
    'MR_D': ('rocket', 'ref', 'D', list(range(10))),
    'C22_NP': ('aeon', 'catch22', 'NP', [0, 1, 2]),
    'DTW_N': ('aeon', 'knn_dtw', 'N', [0]),
    'RDST_NP': ('aeon', 'rdst', 'NP', [0, 1, 2]),
    'LS1_NP': ('aeon', 'ls1', 'NP', [0]),
}
ORDER = list(METHODS)


def open_log(append=True):
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, 'run_log.txt'), 'a' if append else 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()
    return log, fh


def load_common():
    import pandas as pd
    meta = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    y = meta.y.values.astype(int)
    z = np.load(os.path.join(D43, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in zip(z['repeat'], z['fold'], z['test_mask'])]
    Yp = np.load(os.path.join(D43, 'perms.npy')).astype(int)
    X = {k: np.ascontiguousarray(np.load(os.path.join(D43, f'X_{k}.npy'))[:, None, :]) for k in ['NP', 'N', 'D', 'R']}
    return meta, y, sp, Yp, X


def score_path(name, seed):
    return os.path.join(SC, f'{name}_s{seed}.npz')


def fold_auc_rows(S, Y):
    """S, Y: (L, n)。行ごとの AUC(同点0.5)。"""
    pos, neg = Y == 1, Y == 0
    d = S[:, :, None] - S[:, None, :]
    m = pos[:, :, None] & neg[:, None, :]
    v = (d > 0) + 0.5 * (d == 0)
    return (v * m).sum((1, 2)) / m.sum((1, 2))


def assemble(res, sp, L, n):
    S = np.full((L, 20, n), np.nan)
    for (r, f, tr, te), s in zip(sp, res):
        S[:, r, te] = s
    return S


# ====================================================================== venv_aeon
def aeon_imports():
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
    import run_stage43 as s43
    return s43


def ls1_task(f, tr, te, Ylab):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = f[:, None]
    S = np.zeros((Ylab.shape[0], len(te)))
    for i in range(Ylab.shape[0]):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(F[tr], Ylab[i, tr])
        S[i] = c.decision_function(F[te])
    return S


def aeon_task(s43, method, seed, X, tr, te, Ylab, pre, f_ls):
    if method == 'ls1':
        return ls1_task(f_ls, tr, te, Ylab)
    S, Pd, info = s43.fold_task(method, seed, X, tr, te, Ylab, pre)
    return S


def inventory(log):
    log('\n==== 保存済みのスコアの一覧(圃場ごとのテストのスコアがあるか) ====')
    items = [
        ('MR_NP・N・D', 'data/processed/stage43/ref_{NP,N,D}.npz', 'S (乱数10, 分割20, 120)。観測ラベルのみ。null は全体 AUC・bacc (200, 2) だけ'),
        ('C22_NP', 'outputs/stage43/runs/catch22_NP.npz', 'S (乱数0・1・2, 20, 120)。null は (100, 2) だけ'),
        ('RDST_NP', 'outputs/stage43/runs/rdst_NP.npz', 'S (乱数0・1・2, 20, 120)。null は (100, 2) だけ'),
        ('DTW_N', 'outputs/stage43/runs/knn_dtw_N.npz', 'S (1, 20, 120)(窓0.1)。null は (200, 2) だけ'),
        ('LS1_NP', 'outputs/stage45/runs/a_single_07.npz', 'fold の AUC (100, 観測 + 置換200) だけ。スコアは無い'),
        ('参考', 'outputs/stage44/runs/*、outputs/stage48/runs/*', '乱数3・4・5 や詰めた系列の S。この段階の乱数・入力とは違うので使わない'),
        ('参考', 'outputs/stage39〜42', 'MR の partial_*.pkl(ref_*.npz の元)。ref_*.npz と同じなので ref を使う')]
    for a, b, c in items:
        log(f'  {a:12s} {b}: {c}')
    log('  → 観測ラベルのスコアは保存値を使い(計算し直したものと一致を確かめる)、置換ラベルのスコアと LS1_NP は計算し直す')


def part_trial_aeon(log):
    from joblib import Parallel, delayed
    s43 = aeon_imports()
    meta, y, sp, Yp, X = load_common()
    inventory(log)
    log('\n==== trial_aeon(venv_aeon): 1ラベルあたりの時間 ====')
    out = {}
    for method, L in [('catch22', 11), ('rdst', 3)]:
        Ylab = np.vstack([y[None, :], Yp[:L - 1]])
        t0 = time.time()
        res = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(aeon_task)(s43, method, 0, X['NP'], sp[j][2], sp[j][3], Ylab, None, None)
                                                    for j in range(N_JOBS))
        wall = time.time() - t0
        per = wall / L                      # 20 fold を20並列で、1ラベルあたりの壁時計
        # 本番: 乱数3 × 100 fold × 201 ラベル を N_JOBS 並列 → 5 回分の「20 fold」× 201 ラベル × 3 乱数
        est = per * (1 + P) * 5 * 3 / 3600
        out[method] = {'wall_20folds_s': wall, 'labels': L, 'per_label_20folds_s': per, 'est_hours': est}
        log(f'  {method}: 20 fold × {L} ラベル(20並列)で {wall:.1f} 秒 → 本番(乱数3 × 100 fold × 201 ラベル)の見積もり {est:.2f} 時間')
    with open(os.path.join(OUT, 'trial_aeon.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)


def part_aeon(log):
    from joblib import Parallel, delayed
    s43 = aeon_imports()
    meta, y, sp, Yp, X = load_common()
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    os.makedirs(SC, exist_ok=True)
    Ylab = np.vstack([y[None, :], Yp[:P]])
    f_ls = np.load(os.path.join(O45, 'runs', 'a_features.npz'))['F'][:, J_LS]
    log(f'\n==== aeon(venv_aeon): C22_NP・DTW_N・LS1_NP・RDST_NP の観測 + 置換 {P} 回のスコア  {datetime.datetime.now():%Y-%m-%d %H:%M} ====')
    for name in ['DTW_N', 'LS1_NP', 'C22_NP', 'RDST_NP']:
        env, method, k, seeds = METHODS[name]
        L = 1 + P
        if name == 'RDST_NP' and not plan['rdst_null']:
            L = 1
            log('  RDST_NP: plan.json で帰無を省くことにしたので、観測ラベルだけを計算する')
        pre = s43.precompute(method, X[k]) if method == 'knn_dtw' else None
        for seed in seeds:
            pth = score_path(name, seed)
            if os.path.exists(pth):
                log(f'  {name} 乱数{seed}: 保存済み({os.path.relpath(pth, ROCKET_DIR)})を使う')
                continue
            t0 = time.time()
            res = Parallel(n_jobs=N_JOBS, batch_size=1)(
                delayed(aeon_task)(s43, method, seed, X[k], tr, te, Ylab[:L], pre, f_ls) for r, f, tr, te in sp)
            S = assemble(res, sp, L, len(y))
            np.savez(pth, S=S, seed=seed, wall=time.time() - t0)
            log(f'  {name} 乱数{seed}: {time.time() - t0:.0f} 秒、S {S.shape} を保存')
    check_aeon(log, y, sp, Ylab)


def check_aeon(log, y, sp, Ylab):
    log('\n  [確認: 段階43・45の保存値との一致]')
    for name in ['C22_NP', 'DTW_N', 'RDST_NP', 'LS1_NP']:
        env, method, k, seeds = METHODS[name]
        S = np.stack([np.load(score_path(name, s))['S'] for s in seeds])      # (nS, L, 20, n)
        L = S.shape[1]
        fa = np.array([[fold_auc_rows(S[si][:, r, te], Ylab[:L][:, te]) for r, f, tr, te in sp] for si in range(len(seeds))])  # (nS, 100, L)
        if name == 'LS1_NP':
            ref = np.load(os.path.join(O45, 'runs', 'a_single_07.npz'))['auc']        # (100, 201)
            ok = np.allclose(fa[0], ref[:, :L], atol=1e-12)
            log(f'    LS1_NP: fold の AUC(観測 + 置換 {L - 1} 回)が段階45の a_single_07.npz と一致 {ok}')
        else:
            z = np.load(os.path.join(O43, 'runs', f'{method}_{k}.npz'), allow_pickle=True)
            ok0 = np.allclose(S[:, 0], z['S'], atol=1e-9, equal_nan=True)
            ok1 = np.allclose(fa[:, :, 0], z['fold_auc'], atol=1e-12)
            nP = min(z['null'].shape[0], L - 1)
            okn = np.allclose(fa[:, :, 1:1 + nP].mean(axis=1).mean(axis=0), z['null'][:nP, 1], atol=1e-12) if nP else None
            log(f'    {name}: 観測のスコアが段階43の保存値と一致 {ok0}、fold の AUC 一致 {ok1}、'
                f'帰無の全体 AUC(最初の {nP} 回、乱数平均)が段階43と一致 {okn}')


# ====================================================================== venv_rocket: MR
def mr_imports():
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage13'))
    import run_stage13 as s13
    s6, s12 = s13.s6, s13.s12
    s6.N_JOBS = N_JOBS
    s12.N_JOBS = N_JOBS
    return s6, s12


def mr_one(s6, s12, k, seed, X, y, sp, Yp):
    feats = s6.fold_features('minirocket', seed, X[k], sp)
    decs, n_redo = s12.m_decisions(feats, y, sp, Yp)
    del feats
    return assemble(decs, sp, Yp.shape[0] + 1, len(y)), n_redo


def part_trial_mr(log):
    s6, s12 = mr_imports()
    meta, y, sp, Yp, X = load_common()
    log('\n==== trial_mr(venv_rocket): MR の乱数1つ分 ====')
    t0 = time.time()
    feats = s6.fold_features('minirocket', 0, X['NP'], sp)
    t_feat = time.time() - t0
    t1 = time.time()
    decs, n_redo = s12.m_decisions(feats[:20], y, sp[:20], Yp[:P])
    t_dec = (time.time() - t1) * 5
    per_seed = t_feat + t_dec
    est_mr = per_seed * 10 * 3 / 3600
    ref = np.load(os.path.join(D43, 'ref_NP.npz'))['S'][0]
    ok = all(np.allclose(d[0], ref[r, te], atol=1e-9) for (r, f, tr, te), d in zip(sp[:20], decs))
    log(f'  変換100 fold {t_feat:.0f} 秒、Ridge(観測 + 置換 {P})20 fold {t_dec / 5:.0f} 秒 → 乱数1つ {per_seed:.0f} 秒、'
        f'MR 3入力 × 乱数10 で {est_mr:.2f} 時間。最初の20 fold の観測スコアが ref_NP.npz と一致 {ok}')
    with open(os.path.join(OUT, 'trial_aeon.json'), encoding='utf-8') as fh:
        ta = json.load(fh)
    est_c22, est_rdst = ta['catch22']['est_hours'], ta['rdst']['est_hours']
    other = 0.1                           # DTW・LS1・analyze
    total = est_mr + est_c22 + est_rdst + other
    rdst_null = total <= BUDGET_H
    plan = {'P': P, 'budget_h': BUDGET_H, 'est_hours': {'MR': est_mr, 'C22_NP': est_c22, 'RDST_NP': est_rdst, 'other': other,
                                                         'total': total}, 'rdst_null': rdst_null,
            'note': 'trial_aeon の見積もりは20 fold を20並列で回した壁時計から。MR は乱数1つの変換 + 20 fold の Ridge から'}
    with open(os.path.join(OUT, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    log(f'  見積もり合計 {total:.2f} 時間(MR {est_mr:.2f}、C22 {est_c22:.2f}、RDST {est_rdst:.2f}、ほか {other})、予算 {BUDGET_H} 時間 → '
        f'RDST の帰無を{"計算する" if rdst_null else "省く"}。plan.json に保存')


def part_mr(log):
    s6, s12 = mr_imports()
    meta, y, sp, Yp, X = load_common()
    os.makedirs(SC, exist_ok=True)
    log(f'\n==== mr(venv_rocket): MR_NP・MR_N・MR_D の観測 + 置換 {P} 回のスコア  {datetime.datetime.now():%Y-%m-%d %H:%M} ====')
    for name in ['MR_NP', 'MR_N', 'MR_D']:
        env, method, k, seeds = METHODS[name]
        ref = np.load(os.path.join(D43, f'ref_{k}.npz'))
        for seed in seeds:
            pth = score_path(name, seed)
            if os.path.exists(pth):
                log(f'  {name} 乱数{seed}: 保存済みを使う')
                continue
            t0 = time.time()
            S, n_redo = mr_one(s6, s12, k, seed, X, y, sp, Yp[:P])
            ok = np.allclose(S[0], ref['S'][list(ref['seed']).index(seed)], atol=1e-9)
            np.savez(pth, S=S, seed=seed, wall=time.time() - t0, n_redo=n_redo)
            log(f'  {name} 乱数{seed}: {time.time() - t0:.0f} 秒、観測のスコアが ref_{k}.npz と一致 {ok}、学習し直した組 {n_redo}')
            assert ok
        Ylab = np.vstack([y[None, :], Yp[:P]])
        S = np.stack([np.load(score_path(name, s))['S'] for s in seeds])
        fa = np.array([[fold_auc_rows(S[si][:, r, te], Ylab[:, te]) for r, f, tr, te in sp] for si in range(len(seeds))])
        okn = np.allclose(fa[:, :, 1:].mean(axis=1).mean(axis=0), ref['null'][:P, 1], atol=1e-10)
        log(f'  {name}: 帰無の全体 AUC({P} 回、乱数10の平均)が ref_{k}.npz の null と一致 {okn}、'
            f'観測の全体 AUC {fa[:, :, 0].mean():.4f}(保存値 {ref["all_auc"].mean():.4f})')


# ====================================================================== venv_rocket: 集計
def pair_rates(S, Y, sp, groups):
    """S: (nS, L, 20, n)、Y: (L, n)。圃場ごとの pair rate・within・中央値一致率 (L, n)。"""
    nS, L, _, n = S.shape
    pr = np.zeros((L, n))
    wr_sum, wr_cnt = np.zeros((L, n)), np.zeros((L, n))
    ag = np.zeros((L, n))
    for r, f, tr, te in sp:
        s = S[:, :, r, te]                                   # (nS, L, m)
        yy = Y[:, te]                                        # (L, m)
        d = s[..., :, None] - s[..., None, :]                # (nS, L, m, m)
        sg = np.where(yy == 1, 1.0, -1.0)[None, :, :, None]
        v = (sg * d > 0) + 0.5 * (d == 0)
        opp = (yy[:, :, None] != yy[:, None, :])[None]
        same = (groups[te][:, None] == groups[te][None, :])[None, None]
        a = (v * opp).sum(-1) / opp.sum(-1)                  # (nS, L, m)
        pr[:, te] += a.mean(0)
        wm = opp & same
        cnt = wm.sum(-1)
        with np.errstate(invalid='ignore'):
            w = (v * wm).sum(-1) / cnt
        ok = cnt[0] > 0                                       # (L, m)
        wr_sum[:, te] += np.where(ok, w.mean(0), 0)
        wr_cnt[:, te] += ok
        med = np.median(s, axis=-1, keepdims=True)
        ag[:, te] += ((s > med) == (yy[None] == 1)).mean(0)
    with np.errstate(invalid='ignore'):
        wr = wr_sum / wr_cnt
    return pr / 20, wr, ag / 20


def spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])[0]


def center(v, groups):
    import pandas as pd
    s = pd.Series(v)
    return (s - s.groupby(groups).transform('mean')).values


def build_attrs(meta, X, log):
    import pandas as pd
    import sqlite3
    lab = pd.read_csv(os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv'), encoding='utf-8-sig',
                      dtype={'muniCd': str})
    lab['muniyear'] = lab.muniCd + '_' + lab.year.astype(str)
    pop = lab[lab['yield'].notna()].copy()
    pop['grp_mean'] = pop.groupby('muniyear')['yield'].transform('mean')
    pop['y_rel'] = np.log(pop['yield'] / pop.grp_mean)
    pop['grp_med'] = pop.groupby('muniyear').y_rel.transform('median')
    pop['dist_med'] = (pop.y_rel - pop.grp_med).abs()
    pop['n_pop'] = pop.groupby('muniyear').field_id.transform('size')
    a = meta.merge(pop[['field_id', 'year', 'yield', 'y_rel', 'grp_med', 'dist_med', 'n_pop', 'breed', 'irrigation']],
                   on=['field_id', 'year'], how='left')
    assert a['yield'].notna().all()
    above = (a.y_rel > a.grp_med).astype(int)
    n_mis = int((above != a.y).sum())
    log(f'  y_rel の母集団: field_year_labeled.csv で同じ市町村×年に収量がある全圃場(120件の集団は {a.n_pop.min()}〜{a.n_pop.max()} 圃場)。'
        f'「y_rel > 集団の中央値」とラベルの一致: 不一致 {n_mis} 件')
    q = pd.read_csv(os.path.join(ROCKET_DIR, 'outputs', 'quality_check.csv'), encoding='utf-8-sig')
    a = a.merge(q[['field_id', 'year', 'cover_ratio']], on=['field_id', 'year'], how='left')
    con = sqlite3.connect('file:' + os.path.join(ROCKET_DIR, 'data', 'raw', 'FieldData_fieldid.db').replace('\\', '/') + '?mode=ro', uri=True)
    dq = pd.read_sql('select field_id, year, date_flag from Questionaire', con)
    con.close()
    dq = dq.dropna(subset=['field_id']).astype({'field_id': int, 'year': int}).drop_duplicates(['field_id', 'year'])
    a = a.merge(dq, on=['field_id', 'year'], how='left')
    ev = pd.read_csv(os.path.join(D38, 'rain_events.csv'), encoding='utf-8-sig')
    ne = ev.groupby(['field_id', 'year']).size().rename('n_events').reset_index()
    a = a.merge(ne, on=['field_id', 'year'], how='left').fillna({'n_events': 0})
    a['R_mean'] = X['R'][:, 0, :].mean(1)
    a['n_group'] = a.groupby('muniyear').field_id.transform('size')
    a['flag_cover50'] = (a.cover_ratio < 0.5).astype(int)
    a['flag_472_473'] = a.field_id.isin([472, 473]).astype(int)
    a['flag_yield_outlier'] = a.field_id.isin([525, 248, 566]).astype(int)
    a['flag_date'] = a.date_flag.notna().astype(int)
    a['irrigation'] = a.irrigation.fillna('(空欄)')
    a['breed'] = a.breed.fillna('(空欄)')
    log(f'  属性: カバー率50%未満 {int(a.flag_cover50.sum())}、472・473 {int(a.flag_472_473.sum())}、収量の外れ値 {int(a.flag_yield_outlier.sum())}、'
        f'date_flag {int(a.flag_date.sum())}、品種 {a.breed.nunique()} 種、灌水 {a.irrigation.nunique()} 区分、cover_ratio の欠測 {int(a.cover_ratio.isna().sum())}')
    return a


def part_analyze(log):
    import pandas as pd
    meta, y, sp, Yp, X = load_common()
    groups = meta.muniyear.to_numpy(dtype=str)
    log(f'\n==== analyze(venv_rocket)  {datetime.datetime.now():%Y-%m-%d %H:%M} ====')
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    Ylab = np.vstack([y[None, :], Yp[:P]])
    PR, WR, AG, HASN = {}, {}, {}, {}
    for name in ORDER:
        seeds = METHODS[name][3]
        S = np.stack([np.load(score_path(name, s))['S'] for s in seeds])
        L = S.shape[1]
        PR[name], WR[name], AG[name] = pair_rates(S, Ylab[:L], sp, groups)
        HASN[name] = L > 1
        auc_chk = np.mean([fold_auc_rows(S[0, :1, r][:, te], Ylab[:1, te])[0] for r, f, tr, te in sp])
        assert np.isfinite(PR[name]).all(), f'{name}: pair rate に欠測'
        log(f'  {name}: 乱数 {len(seeds)}、ラベルの行 {L}。120件の pair rate の平均 {PR[name][0].mean():.4f}'
            f'(fold の AUC の平均の目安。乱数0 の fold の AUC の平均 {auc_chk:.4f})')
    attrs = build_attrs(meta, X, log)
    dist = attrs.dist_med.values

    # ---------------- 問い1
    log('\n==== 問い1: 偶然を超える偏りがあるか(pair rate の分散) ====')
    rows, ext = [], {}
    for name in ORDER:
        pr = PR[name]
        v_obs = pr[0].var()
        rec = {'method': name, 'n_perm': pr.shape[0] - 1, 'mean_pair_rate': pr[0].mean(), 'var_obs': v_obs, 'sd_obs': np.sqrt(v_obs)}
        if HASN[name]:
            vn = pr[1:].var(axis=1)
            lo, hi = np.quantile(pr[1:], 0.025, axis=0), np.quantile(pr[1:], 0.975, axis=0)
            hit, miss = pr[0] > hi, pr[0] < lo
            nh = ((pr[1:] > hi) | (pr[1:] < lo)).sum(1)
            ext[name] = (hit, miss)
            rec.update({'var_null_mean': vn.mean(), 'var_null_q95': np.quantile(vn, 0.95), 'p_var': (1 + (vn >= v_obs).sum()) / (1 + len(vn)),
                        'n_always_hit': int(hit.sum()), 'n_always_miss': int(miss.sum()), 'n_extreme': int(hit.sum() + miss.sum()),
                        'n_extreme_expected': len(y) * 0.05, 'n_extreme_null_mean': nh.mean(), 'n_extreme_null_q95': np.quantile(nh, 0.95),
                        'p_extreme_count': (1 + (nh >= hit.sum() + miss.sum()).sum()) / (1 + len(nh))})
            log(f'  {name}: 分散 {v_obs:.5f}(SD {np.sqrt(v_obs):.3f})、帰無の平均 {vn.mean():.5f}・95%点 {rec["var_null_q95"]:.5f}、'
                f'p {rec["p_var"]:.3f}。いつも当たる {rec["n_always_hit"]}・いつも外れる {rec["n_always_miss"]}'
                f'(計 {rec["n_extreme"]}、期待 6、帰無の数の平均 {nh.mean():.1f}・95%点 {rec["n_extreme_null_q95"]:.0f}、p {rec["p_extreme_count"]:.3f})')
        else:
            log(f'  {name}: 分散 {v_obs:.5f}(帰無なし、記述のみ)')
        rows.append(rec)
    disp = pd.DataFrame(rows)
    disp.to_csv(os.path.join(OUT, 'dispersion_test.csv'), index=False, encoding='utf-8-sig')

    # ---------------- 問い2
    log('\n==== 問い2: 手法どうしの一致 ====')
    rows = []
    Smean = {}
    for name in ORDER:
        S = np.stack([np.load(score_path(name, s))['S'][0] for s in METHODS[name][3]])
        Smean[name] = S.mean(0)                                    # (20, n)
    from scipy.stats import spearmanr
    for i, a in enumerate(ORDER):
        for b in ORDER[i + 1:]:
            ro = spearman(PR[a][0], PR[b][0])
            rw = spearman(center(PR[a][0], groups), center(PR[b][0], groups))
            rec = {'method_a': a, 'method_b': b, 'rho': ro, 'rho_within': rw}
            if HASN[a] and HASN[b]:
                rn = np.array([spearman(PR[a][k], PR[b][k]) for k in range(1, P + 1)])
                rnw = np.array([spearman(center(PR[a][k], groups), center(PR[b][k], groups)) for k in range(1, P + 1)])
                rec.update({'rho_null_mean': rn.mean(), 'rho_null_q95': np.quantile(rn, 0.95), 'p_rho': (1 + (rn >= ro).sum()) / (1 + P),
                            'rho_within_null_mean': rnw.mean(), 'rho_within_null_q95': np.quantile(rnw, 0.95),
                            'p_rho_within': (1 + (rnw >= rw).sum()) / (1 + P)})
            sc = np.mean([spearmanr(Smean[a][r, te], Smean[b][r, te])[0] for r, f, tr, te in sp])
            rec['score_rho_fold_mean'] = sc
            for kind, j in [('hit', 0), ('miss', 1)]:
                if a in ext and b in ext:
                    A, B = ext[a][j], ext[b][j]
                    u = (A | B).sum()
                    rec[f'jaccard_{kind}'] = (A & B).sum() / u if u else np.nan
                    rec[f'n_both_{kind}'] = int((A & B).sum())
            rows.append(rec)
            log(f'  {a} × {b}: ρ {ro:+.3f}' + (f'(帰無 {rec["rho_null_mean"]:+.3f}・95%点 {rec["rho_null_q95"]:+.3f}、p {rec["p_rho"]:.3f})' if 'p_rho' in rec else '(記述)')
                + f'、層の中 {rw:+.3f}' + (f'(帰無 {rec["rho_within_null_mean"]:+.3f}、p {rec["p_rho_within"]:.3f})' if 'p_rho' in rec else '')
                + f'、スコアの ρ {sc:+.3f}')
    agree = pd.DataFrame(rows)
    agree.to_csv(os.path.join(OUT, 'method_agreement.csv'), index=False, encoding='utf-8-sig')
    erows = []
    for a in ext:
        for b in ext:
            for kind, j in [('hit', 0), ('miss', 1)]:
                A, B = ext[a][j], ext[b][j]
                u = (A | B).sum()
                erows.append({'method_a': a, 'method_b': b, 'kind': kind, 'n_a': int(A.sum()), 'n_b': int(B.sum()),
                              'n_both': int((A & B).sum()), 'jaccard': (A & B).sum() / u if u else np.nan})
    pd.DataFrame(erows).to_csv(os.path.join(OUT, 'extreme_overlap.csv'), index=False, encoding='utf-8-sig')

    # ---------------- 問い3
    log('\n==== 問い3: 外れる圃場の性質 ====')
    log('  [主] pair rate と相対収量の集団の中央値からの距離の Spearman(予想: 正、片側)')
    rows = []
    for name in ORDER:
        ro = spearman(PR[name][0], dist)
        rec = {'method': name, 'covariate': 'dist_med(主)', 'kind': 'spearman', 'level': '', 'n': len(y), 'value': ro}
        if HASN[name]:
            rn = np.array([spearman(PR[name][k], dist) for k in range(1, P + 1)])
            rec.update({'null_mean': rn.mean(), 'null_q95': np.quantile(rn, 0.95), 'p_one_sided': (1 + (rn >= ro).sum()) / (1 + P)})
        rec['value_within_pair_rate'] = spearman(WR[name][0], dist)
        rows.append(rec)
        log(f'    {name}: ρ {ro:+.3f}' + (f'(帰無 {rec["null_mean"]:+.3f}・95%点 {rec["null_q95"]:+.3f}、片側 p {rec["p_one_sided"]:.3f})' if HASN[name] else '(記述)')
            + f'、within pair rate との ρ {rec["value_within_pair_rate"]:+.3f}')
    cont = {'R_mean': 'センサーの水準(R の平均)', 'n_events': '雨のイベント数', 'n_group': '集団の件数'}
    cat = {'flower_source': '開花日の出どころ', 'year': '年', 'breed': '品種', 'irrigation': '灌水', 'flag_cover50': 'カバー率50%未満',
           'flag_472_473': '472・473', 'flag_yield_outlier': '収量の外れ値', 'flag_date': 'date_flag'}
    log(f'  [副、記述のみ] 連続量 {len(cont)} 個(Spearman)・カテゴリ {len(cat)} 個(カテゴリごとの平均)')
    for name in ORDER:
        for c in cont:
            rows.append({'method': name, 'covariate': c, 'kind': 'spearman', 'level': '', 'n': len(y), 'value': spearman(PR[name][0], attrs[c].values.astype(float))})
        for c in cat:
            for lv, g in attrs.groupby(c):
                idx = g.index.values
                rows.append({'method': name, 'covariate': c, 'kind': 'mean_pair_rate', 'level': str(lv), 'n': len(idx),
                             'value': PR[name][0][idx].mean()})
    cov = pd.DataFrame(rows)
    cov.to_csv(os.path.join(OUT, 'covariates.csv'), index=False, encoding='utf-8-sig')
    for c in cont:
        log(f'    {cont[c]}: ' + '、'.join(f'{m} {cov[(cov.method == m) & (cov.covariate == c)].value.iloc[0]:+.2f}' for m in ORDER))
    for c in cat:
        sub = cov[(cov.covariate == c)]
        lv = sub[sub.method == ORDER[0]][['level', 'n']].values
        log(f'    {cat[c]}: ' + ' / '.join(f'{l}(n={n}): ' + ' '.join(f'{sub[(sub.method == m) & (sub.level == l)].value.iloc[0]:.2f}' for m in ORDER)
                                           for l, n in lv) + f'  ← 手法の順 {ORDER}')

    # ---------------- 圃場ごとの表
    tab = attrs[['field_id', 'year', 'muniCd', 'muniyear', 'n_group', 'y', 'yield', 'y_rel', 'grp_med', 'dist_med', 'flower_source',
                 'breed', 'irrigation', 'R_mean', 'n_events', 'cover_ratio', 'flag_cover50', 'flag_472_473', 'flag_yield_outlier',
                 'date_flag', 'flag_date']].copy()
    for name in ORDER:
        tab[f'pr_{name}'] = PR[name][0]
    for name in ORDER:
        tab[f'within_{name}'] = WR[name][0]
    for name in ORDER:
        tab[f'agree_{name}'] = AG[name][0]
    for name in ext:
        tab[f'extreme_{name}'] = np.where(ext[name][0], 'いつも当たる', np.where(ext[name][1], 'いつも外れる', ''))
    tab['pr_mean_all'] = np.mean([PR[n][0] for n in ORDER], axis=0)
    tab.to_csv(os.path.join(OUT, 'field_pair_rate.csv'), index=False, encoding='utf-8-sig')
    np.savez(os.path.join(DATA, 'pair_rates.npz'), **{f'PR_{n}': PR[n] for n in ORDER}, **{f'WR_{n}': WR[n] for n in ORDER})
    log(f'\n  field_pair_rate.csv({len(tab)} 行 × {tab.shape[1]} 列)を保存')
    n_tests = (int(disp.p_var.notna().sum()) + int(agree.p_rho.notna().sum()) * 2 + int(cov.p_one_sided.notna().sum()))
    n_sig = (int((disp.p_var < 0.05).sum()) + int((agree.p_rho < 0.05).sum()) + int((agree.p_rho_within < 0.05).sum())
             + int((cov.p_one_sided < 0.05).sum()))
    log(f'  置換で p を出した比較: 問い1 {int(disp.p_var.notna().sum())}、問い2 {int(agree.p_rho.notna().sum()) * 2}、'
        f'問い3(主) {int(cov.p_one_sided.notna().sum())}、計 {n_tests}。うち p < 0.05 は {n_sig}。'
        f'ほかに「いつも当たる・外れる」の数の p(記述) {int(disp.p_extreme_count.notna().sum())}')
    plots(PR, tab, ext, dist, y)


# ---------------------------------------------------------------- 図
def plots(PR, tab, ext, dist, y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
    C_HI, C_LO = '#2a78d6', '#eb6834'
    col = np.where(y == 1, C_HI, C_LO)
    n = len(ORDER)
    # 散布図の行列
    fig, axs = plt.subplots(n, n, figsize=(15, 15))
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            ax = axs[i, j]
            if i == j:
                ax.hist(PR[a][0], bins=np.linspace(0, 1, 21), color=MUTED)
                ax.axvline(0.5, color=INK, lw=0.6, ls=':')
            elif i > j:
                ax.scatter(PR[b][0], PR[a][0], s=9, c=col, lw=0, alpha=0.75)
                ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            else:
                ax.axis('off')
                ax.text(0.5, 0.5, f'ρ {spearman(PR[a][0], PR[b][0]):+.2f}', ha='center', va='center', fontsize=12, color=INK)
            if j == 0:
                ax.set_ylabel(a, fontsize=9)
            if i == n - 1:
                ax.set_xlabel(b, fontsize=9)
            ax.tick_params(labelsize=7)
    fig.suptitle('段階51: 手法 × 手法の圃場ごとの pair rate(青 = 多収、橙 = 低収。対角はヒストグラム、右上は Spearman)',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, 'fig_pair_rate_matrix.png'), dpi=130)
    plt.close(fig)
    # 距離との散布図
    fig, axs = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    for ax, name in zip(axs.ravel(), ORDER):
        ax.scatter(dist, PR[name][0], s=14, c=col, lw=0, alpha=0.8)
        ax.axhline(0.5, color=MUTED, lw=0.6, ls=':')
        ax.set_title(f'{name}  ρ {spearman(PR[name][0], dist):+.2f}', loc='left', fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.5)
        ax.set_xlabel('相対収量の集団の中央値からの距離', fontsize=8.5)
    axs[0, 0].set_ylabel('pair rate', fontsize=9)
    axs[1, 0].set_ylabel('pair rate', fontsize=9)
    axs[1, 3].axis('off')
    axs[1, 3].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=C_HI, label='多収'),
                              plt.Line2D([], [], marker='o', ls='', color=C_LO, label='低収')], loc='center', frameon=False)
    fig.suptitle('段階51: pair rate と収量の集団の中央値からの距離(主の候補)', x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, 'fig_pair_rate_vs_dist.png'), dpi=140)
    plt.close(fig)
    # ヒートマップ
    order = np.argsort(-PR['MR_NP'][0], kind='stable')
    M = np.array([PR[nm][0][order] for nm in ORDER]).T
    cmap = LinearSegmentedColormap.from_list('div', ['#b4441b', '#f2f1ee', '#1f6fb2'])
    fig = plt.figure(figsize=(9, 16))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.25, 0.35, 7], wspace=0.04)
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow((y[order] == 1)[:, None], aspect='auto', cmap=LinearSegmentedColormap.from_list('c', [C_LO, C_HI]), interpolation='nearest')
    ax0.set_xticks([0], ['クラス'], fontsize=8, rotation=90)
    ax0.set_yticks([])
    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(dist[order][:, None], aspect='auto', cmap='Greys', interpolation='nearest')
    ax1.set_xticks([0], ['中央値からの距離'], fontsize=8, rotation=90)
    ax1.set_yticks([])
    ax = fig.add_subplot(gs[2])
    im = ax.imshow(M, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    for jj, nm in enumerate(ORDER):
        if nm in ext:
            h, m = ext[nm][0][order], ext[nm][1][order]
            ax.scatter(np.full(h.sum(), jj), np.flatnonzero(h), marker='^', s=14, color=INK)
            ax.scatter(np.full(m.sum(), jj), np.flatnonzero(m), marker='v', s=14, color=INK)
    ax.set_xticks(range(len(ORDER)), ORDER, fontsize=9, rotation=30, ha='right')
    ax.set_yticks(range(0, len(y), 10), [str(f) for f in tab.field_id.values[order][::10]], fontsize=7)
    ax.set_ylabel('圃場(MR_NP の pair rate の高い順、目盛りは field_id)', fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label('pair rate(0.5 = 偶然、▲ いつも当たる・▼ いつも外れる)', fontsize=8.5)
    fig.suptitle('段階51: 圃場 × 手法の pair rate(左の帯: 青 = 多収・橙 = 低収、灰 = 中央値からの距離)', x=0.01, ha='left', fontsize=11, color=INK)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.96, bottom=0.06)
    fig.savefig(os.path.join(OUT, 'fig_pair_rate_heatmap.png'), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['trial_aeon', 'trial_mr', 'aeon', 'mr', 'analyze'])
    a = ap.parse_args()
    first = a.part == 'trial_aeon' and not os.path.exists(os.path.join(OUT, 'run_log.txt'))
    log, fh = open_log(append=True)
    if first:
        log('段階51: 圃場ごとの当たり・外れの分析(探索、EXP-060、D-031)')
    log(f'\n######## --part {a.part}  {datetime.datetime.now():%Y-%m-%d %H:%M}  python {sys.version.split()[0]}  numpy {np.__version__}')
    {'trial_aeon': part_trial_aeon, 'trial_mr': part_trial_mr, 'aeon': part_aeon, 'mr': part_mr, 'analyze': part_analyze}[a.part](log)
    fh.close()


if __name__ == '__main__':
    main()
