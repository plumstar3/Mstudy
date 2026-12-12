"""
段階48: N・NP の0を除いて詰めた入力 — 情報は減少の値か、時期・間隔か(EXP-057、D-028、探索)。

入力(段階43の data/processed/stage43/ の X_N・X_NP、120 × 59 から作る):
  full(比較の基準): 今の系列(減少しなかった日 = 0 を入れた59日)
  cmp(主)          : 値が負の日だけを日の順番を保って詰めた系列(長さは圃場ごとに違う。10未満は末尾に0を足して10)
  bin(参考)        : 値が負の日を1、それ以外を0にした59日の系列

手法(既定値): MiniRocketMultivariateVariable(sktime 1.2.0、venv_rocket)、通常の MiniRocket(0/1の系列だけ、venv_rocket)、
Catch22・RDST・1-NN(DTW)・要約 + LR(aeon 1.6.0、venv_aeon)。分割・置換ラベルは段階43の書き出し、
aeon の手法の計算は段階43の run_config / fold_task、DTW の評価は段階45の b_dist / b_eval、差は段階43の diffs_seed_norm を使う。
ここで書くのは、入力の変換、長さがばらばらの入力の扱い(系列のリスト、MiniRocketMultivariateVariable の fold の計算)、
所要時間の規則、保存と再開、まとめ、図だけ。

実行(リポジトリのルートから。PYTHONIOENCODING=utf-8 を付ける):
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage48\\run_stage48.py --part prep          (入力・長さ)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage48\\run_stage48.py --part trial_rocket  (確認・所要時間)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage48\\run_stage48.py --part trial_aeon    (確認・所要時間)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage48\\run_stage48.py --part plan          (所要時間の規則)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage48\\run_stage48.py --part main_aeon     (本番、再開できる)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage48\\run_stage48.py --part main_rocket   (本番、再開できる)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage48\\run_stage48.py --part post          (まとめ・差・図)
出力: rocket/outputs/stage48/、受け渡し: rocket/data/processed/stage48/
"""
import os
import sys

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
for _d in ['stage43', 'stage44', 'stage45']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', _d))
import run_stage43 as s43  # noqa: E402  (OMP などのスレッド数1の設定もここで入る)
import run_stage44 as s44  # noqa: E402
import run_stage45 as s45  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage48')
RUNS = os.path.join(OUT, 'runs')
TRIAL = os.path.join(OUT, 'trial')
DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage48')
D43 = s43.DATA
O43 = os.path.join(ROCKET_DIR, 'outputs', 'stage43')
O44 = os.path.join(ROCKET_DIR, 'outputs', 'stage44')
O45 = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
O46 = os.path.join(ROCKET_DIR, 'outputs', 'stage46')
N_JOBS = s43.N_JOBS
INPUTS = ['N', 'NP']
FORMS = {'full': '今の系列', 'cmp': '詰めた系列', 'bin': '0/1の系列'}
MIN_LEN = 10
BUDGET_H = 8.0
P_MAIN, P_KNN = 200, 1000
MR_SEEDS, AE_SEEDS = list(range(10)), [0, 1, 2]
CHUNK = {'catch22': 100, 'rdst': 50, 'sumlr': 200}
MNAME = {'mrv': 'MiniRocket(長さがばらばらの版、sktime の MiniRocketMultivariateVariable)',
         'mr': 'MiniRocket(通常、sktime 1.2.0)', 'catch22': 'Catch22Classifier', 'rdst': 'RDSTClassifier',
         'sumlr': '要約7個 + LR', 'dtw010': '1-NN(DTW、窓 0.1)', 'dtw100': '1-NN(DTW、窓 1.0)'}


class VL(list):
    """長さの違う系列((1, L) の配列)のリスト。numpy の添字の配列で部分集合を取れるようにしたもの
    (段階43の fold_task が X[tr] と書いているため)。aeon には list としてそのまま渡る。"""

    def __getitem__(self, i):
        if isinstance(i, (np.ndarray, list)):
            return VL([list.__getitem__(self, int(j)) for j in i])
        return list.__getitem__(self, i)


def configs():
    C = {}
    for k in INPUTS:
        for form in ['full', 'cmp']:
            C[f'mrv_{k}_{form}'] = {'env': 'rocket', 'method': 'mrv', 'input': k, 'form': form, 'P': P_MAIN, 'seeds': MR_SEEDS}
        C[f'mr_{k}_bin'] = {'env': 'rocket', 'method': 'mr', 'input': k, 'form': 'bin', 'P': P_MAIN, 'seeds': MR_SEEDS}
        for form in ['cmp', 'bin']:
            C[f'catch22_{k}_{form}'] = {'env': 'aeon', 'method': 'catch22', 'input': k, 'form': form, 'P': P_MAIN, 'seeds': AE_SEEDS}
        C[f'rdst_{k}_cmp'] = {'env': 'aeon', 'method': 'rdst', 'input': k, 'form': 'cmp', 'P': P_MAIN, 'seeds': AE_SEEDS}
        C[f'sumlr_{k}_cmp'] = {'env': 'aeon', 'method': 'sumlr', 'input': k, 'form': 'cmp', 'P': P_MAIN, 'seeds': [0]}
        for w in ['010', '100']:
            C[f'dtw{w}_{k}_cmp'] = {'env': 'aeon', 'method': f'dtw{w}', 'input': k, 'form': 'cmp', 'P': P_KNN, 'seeds': [0]}
    return C


# ====================================================================== データ
def load_base():
    meta = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    y = meta.y.values.astype(int)
    z = np.load(os.path.join(D43, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~m), np.flatnonzero(m)) for r, f, m in zip(z['repeat'], z['fold'], z['test_mask'])]
    Yp = np.load(os.path.join(D43, 'perms.npy')).astype(int)
    return meta, y, sp, Yp


def pack(x):
    """値が負の日だけを、日の順番を保って詰める。"""
    return x[x < 0]


def pad_short(v, m=MIN_LEN):
    return np.r_[v, np.zeros(m - len(v))] if len(v) < m else v


def load_inputs():
    """戻り値: X[(k, form)] = full・bin は (120, 59)、cmp は1次元の配列のリスト(短いものは0を足した後)。L[k] = 詰める前の長さ。"""
    X, L = {}, {}
    for k in INPUTS:
        x = np.load(os.path.join(D43, f'X_{k}.npy'))
        z = np.load(os.path.join(DATA, f'cmp_{k}.npz'))
        cmp = [z['V'][i, :z['Lpad'][i]].copy() for i in range(len(x))]
        assert all(np.array_equal(pad_short(pack(x[i])), cmp[i]) for i in range(len(x)))
        X[(k, 'full')], X[(k, 'cmp')], X[(k, 'bin')] = x, cmp, np.load(os.path.join(DATA, f'bin_{k}.npy'))
        L[k] = z['L']
    return X, L


def aeon_input(X, k, form):
    if form == 'cmp':
        return VL([v[None, :].astype(float) for v in X[(k, 'cmp')]])
    return np.ascontiguousarray(X[(k, form)][:, None, :].astype(float))


def cmp_summary(Xv, lengths):
    """要約 + LR の詰めた系列版: 平均・SD・最小・最大・中央値・負の値の和 + 系列の長さ(詰める前の負の日の数)。"""
    rows = []
    for x, n in zip(Xv, lengths):
        v = np.asarray(x)[0]
        rows.append([v.mean(), v.std(), v.min(), v.max(), np.median(v), np.where(v < 0, v, 0).sum(), float(n)])
    return np.array(rows)


# ====================================================================== prep(venv_rocket)
def part_prep(log):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    meta, y, sp, Yp = load_base()
    os.makedirs(DATA, exist_ok=True)
    log('  import する関数: 段階43の run_config・fold_task・fold_metrics・precompute・summary_features・diffs_seed_norm・open_log・_mpl・style'
        '(段階43の data/processed/stage43/ の X_N・X_NP・meta・splits・perms・ref_N・ref_NP をそのまま読む)、段階44の est_h(所要時間の見積もり)、'
        '段階45の b_dist・b_eval(DTW の距離と1-NN の評価)、段階6の Panel・RidgeNTrain・N_KERNELS・BASE_ALPHAS(MiniRocket の構成)、'
        '段階41経由の段階27の pair_sums・boot_diff(diffs_seed_norm の中)。新しく書いたのは、入力の変換(詰める・0/1)、系列のリスト VL、'
        'MiniRocketMultivariateVariable の fold の計算、詰めた系列の要約 + LR の特徴量、所要時間の規則、保存と再開、まとめと図')
    log('\n==== prep: 入力の作り方と詰めた系列の長さ ====')
    f46 = pd.read_csv(os.path.join(O46, 'features.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert (f46.field_id.values == meta.field_id.values).all() and (f46.year.values == meta.year.values).all()
    rows = {'field_id': meta.field_id.values, 'year': meta.year.values, 'muniyear': meta.muniyear.values, 'y': y,
            'n_events': f46.raw_n_events.values, 'NP_mag': f46.raw_NP_mag.values}
    summ = []
    for k in INPUTS:
        x = np.load(os.path.join(D43, f'X_{k}.npy'))
        assert x.shape == (120, 59)
        n_pos, n_zero = int((x > 0).sum()), int((x == 0).sum())
        L = (x < 0).sum(1)
        Lpad = np.maximum(L, MIN_LEN)
        V = np.full((len(x), 59), np.nan)
        for i in range(len(x)):
            v = pad_short(pack(x[i]))
            V[i, :len(v)] = v
        B = (x < 0).astype(float)
        np.savez(os.path.join(DATA, f'cmp_{k}.npz'), V=V, L=L, Lpad=Lpad)
        np.save(os.path.join(DATA, f'bin_{k}.npy'), B)
        log(f'  {k}: 59日の中の値 > 0 は {n_pos} 個、= 0 は {n_zero} 個、< 0 は {int((x < 0).sum())} 個 → 詰めた系列 = 値 < 0 の日だけ'
            f'(N では Δθ ≥ 0 の日、NP では雨の直後でない日と雨の直後でも増えた日を除く)')
        rows[f'L_{k}'] = L
        rows[f'Lpad_{k}'] = Lpad
        cen = pd.Series(L.astype(float)).groupby(meta.muniyear.values).transform(lambda s: s - s.mean()).values
        r = {'input': k, 'mean': L.mean(), 'sd': L.std(ddof=1), 'min': int(L.min()), 'max': int(L.max()), 'median': float(np.median(L)),
             'mean_hi': L[y == 1].mean(), 'mean_lo': L[y == 0].mean(), 'min_hi': int(L[y == 1].min()), 'max_hi': int(L[y == 1].max()),
             'min_lo': int(L[y == 0].min()), 'max_lo': int(L[y == 0].max()), 'n_lt_10': int((L < MIN_LEN).sum()),
             'n_padded': int((Lpad > L).sum()), 'auc_length_desc': roc_auc_score(y, L)}
        for q in ['n_events', 'NP_mag']:
            v = rows[q]
            vc = pd.Series(v.astype(float)).groupby(meta.muniyear.values).transform(lambda s: s - s.mean()).values
            r[f'rho_{q}'] = spearmanr(L, v).statistic
            r[f'rho_{q}_within'] = spearmanr(cen, vc).statistic
        summ.append(r)
        log(f'  {k}_cmp の長さ: 平均 {r["mean"]:.2f}(SD {r["sd"]:.2f})、最小 {r["min"]}・中央値 {r["median"]:.0f}・最大 {r["max"]}。'
            f'多収 平均 {r["mean_hi"]:.2f}({r["min_hi"]}〜{r["max_hi"]})、低収 平均 {r["mean_lo"]:.2f}({r["min_lo"]}〜{r["max_lo"]})')
        log(f'    長さが10未満の圃場 {r["n_lt_10"]} 件(末尾に0を足した圃場 {r["n_padded"]} 件)。長さだけの全体 AUC(記述、置換なし) '
            f'{r["auc_length_desc"]:.3f}')
        log(f'    長さと雨のイベント数の Spearman ρ {r["rho_n_events"]:+.3f}(層の中で中心化した後 {r["rho_n_events_within"]:+.3f})、'
            f'NP の平均(NP_mag = −mean(NP))との ρ {r["rho_NP_mag"]:+.3f}(層の中 {r["rho_NP_mag_within"]:+.3f})')
    rows['L_N_minus_L_NP'] = rows['L_N'] - rows['L_NP']
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'lengths.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(summ).to_csv(os.path.join(OUT, 'lengths_summary.csv'), index=False, encoding='utf-8-sig')
    log(f'  雨のイベント数・NP_mag は段階46の features.csv(段階38・39の関数で計算済み、120件の順番が段階43と一致)から')
    log(f'  書き出し: data/processed/stage48/cmp_{{N,NP}}.npz(V = 詰めた系列を NaN で59に埋めたもの、L = 詰める前の長さ、Lpad = 0を足した後)、'
        f'bin_{{N,NP}}.npy、outputs/stage48/lengths.csv・lengths_summary.csv')


# ====================================================================== MiniRocket(venv_rocket)
def _s6():
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage6'))
    import run_stage6 as s6
    return s6


def mr_fold(method, seed, data, tr, te, Ylab):
    """1つの fold・1つの乱数。method 'mrv' = MiniRocketMultivariateVariable(data は1次元の配列のリスト)、
    'mr' = 通常の MiniRocket(段階6の Panel、data は (n, 59))。変換と StandardScaler は1回、段階6の RidgeNTrain を
    ラベルの行ごとに学習し直す(段階6の pipeline と同じ構成)。"""
    import warnings as _w
    _w.filterwarnings('ignore')
    from sklearn.preprocessing import StandardScaler
    s6 = _s6()
    t0 = time.perf_counter()
    if method == 'mrv':
        from sktime.transformations.panel.rocket import MiniRocketMultivariateVariable

        def df(idx):
            return pd.DataFrame({'dim_0': [pd.Series(np.asarray(data[i], float)) for i in idx]})
        tf = MiniRocketMultivariateVariable(num_kernels=s6.N_KERNELS, random_state=seed).fit(df(tr))
        Ftr, Fte = np.asarray(tf.transform(df(tr)), float), np.asarray(tf.transform(df(te)), float)
    else:
        X = np.asarray(data, float)[:, None, :]
        p = s6.Panel('minirocket', random_state=seed).fit(X[tr])
        Ftr, Fte = p.transform(X[tr]), p.transform(X[te])
    sc = StandardScaler(with_mean=False).fit(Ftr)
    Ftr, Fte = sc.transform(Ftr), sc.transform(Fte)
    ok = bool(np.isfinite(Ftr).all() and np.isfinite(Fte).all())
    t_fixed = time.perf_counter() - t0
    L = Ylab.shape[0]
    S, Pd = np.zeros((L, len(te))), np.zeros((L, len(te)), bool)
    alpha = np.nan
    t1 = time.perf_counter()
    for i in range(L):
        c = s6.RidgeNTrain().fit(Ftr, Ylab[i, tr])
        S[i], Pd[i] = c.decision_function(Fte), c.predict(Fte) == 1
        if i == 0:
            alpha = float(np.isclose(c.alpha_ / len(tr), s6.BASE_ALPHAS[-1]))
    return S, Pd, {'t_fixed': t_fixed, 't_label': (time.perf_counter() - t1) / L, 'check': ok, 'alpha_at_max': alpha,
                   'n_feat': Ftr.shape[1]}


def mr_one_seed(method, seed, data, y, spx, Ylab):
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(mr_fold)(method, seed, data, tr, te, Ylab) for r, f, tr, te in spx)
    wall = time.time() - t0
    S = np.full((20, len(y)), np.nan)
    auc = np.full((len(spx), Ylab.shape[0]), np.nan)
    bacc = np.full_like(auc, np.nan)
    for j, ((r, f, tr, te), (Sj, Pdj, info)) in enumerate(zip(spx, res)):
        S[r, te] = Sj[0]
        auc[j], bacc[j] = s43.fold_metrics(Sj, Pdj, Ylab[:, te])
    inf = [q[2] for q in res]
    return {'S': S, 'auc': auc, 'bacc': bacc, 'wall': wall, 't_fixed': np.array([i['t_fixed'] for i in inf]),
            't_label': np.array([i['t_label'] for i in inf]), 'check': bool(all(i['check'] for i in inf)),
            'alpha_at_max': float(np.nanmean([i['alpha_at_max'] for i in inf])), 'n_feat': int(inf[0]['n_feat'])}


def rocket_data(X, cfg):
    k, form = cfg['input'], cfg['form']
    if cfg['method'] == 'mrv':
        return [np.asarray(v, float) for v in X[(k, 'cmp')]] if form == 'cmp' else [np.asarray(v, float) for v in X[(k, form)]]
    return X[(k, form)]


# ====================================================================== 試運転
def trial_row(name, cfg, o, Pt, nf):
    cpu = o['t_fixed'].sum() + o['t_label'].sum() * (1 + Pt)
    eff = o['wall'] / (cpu / min(N_JOBS, nf)) if cpu > 0 else 1.0
    return {'config': name, 'env': cfg['env'], 'method': cfg['method'], 'input': cfg['input'], 'form': cfg['form'],
            'trial_wall_s': o['wall'], 't_fixed_s': float(o['t_fixed'].mean()), 't_label_s': float(o['t_label'].mean()),
            'wall_over_cpu_per_job': eff, 'trial_P': Pt, 'trial_folds': nf, 'check': o['check']}


def part_trial_rocket(log):
    meta, y, sp, Yp = load_base()
    X, L = load_inputs()
    s6 = _s6()
    os.makedirs(TRIAL, exist_ok=True)
    log('\n==== 試運転(venv_rocket): 長さのばらつきへの対応・確認・所要時間 ====')
    cap = []
    # ---- 対応の確認(実際に小さな入力で動かす)
    from sktime.transformations.panel.rocket import MiniRocket, MiniRocketMultivariateVariable
    rng = np.random.default_rng(0)
    lens = [12, 20, 9, 30, 59, 16]
    df = pd.DataFrame({'dim_0': [pd.Series(rng.normal(size=n)) for n in lens]})
    for nm, est in [('MiniRocketMultivariateVariable', MiniRocketMultivariateVariable(num_kernels=200, random_state=0)),
                    ('MiniRocket(通常)', MiniRocket(num_kernels=200, random_state=0))]:
        try:
            F = est.fit(df).transform(df)
            ok, msg = True, f'長さ {lens} の nested_univ で動いた({np.asarray(F).shape})'
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f'{type(e).__name__}: {str(e)[:160]}'
        tag = est.get_class_tag('capability:unequal_length')
        mn = ''
        if ok:
            for m in [8, 9]:
                try:
                    d2 = pd.DataFrame({'dim_0': [pd.Series(rng.normal(size=n)) for n in [m, 20, 30]]})
                    MiniRocketMultivariateVariable(num_kernels=200, random_state=0).fit(d2).transform(d2)
                    mn = m
                    break
                except Exception:  # noqa: BLE001
                    continue
        cap.append({'method': nm, 'env': 'venv_rocket(sktime 1.2.0)', 'tag_unequal_length': tag, 'runs_unequal': ok,
                    'min_length': mn, 'used': nm == 'MiniRocketMultivariateVariable', 'note': msg})
        log(f'  対応 {nm}: タグ capability:unequal_length = {tag}、実際に動かす → {ok}({msg})'
            + (f'、動く最小の長さ {mn}' if mn else ''))
    log('  → 通常の MiniRocket は長さがばらばらの入力には使わない(0/1の系列だけ)。MiniRocketMultivariateVariable は系列長9未満で止まるが、'
        '詰めた系列の最小は16(N は33)なので0を足す必要は無い')
    with open(os.path.join(TRIAL, 'capability_rocket.json'), 'w', encoding='utf-8') as fh:
        json.dump(cap, fh, ensure_ascii=False, indent=1)
    # ---- 確認: 通常の MiniRocket の fold の計算が段階43の参照(段階41の N_full、乱数0)のスコアを再現するか
    nf = 20
    spx = sp[:nf]
    ref = np.load(os.path.join(D43, 'ref_N.npz'))
    o = mr_one_seed('mr', 0, X[('N', 'full')], y, spx, y[None, :])
    d = max(np.max(np.abs(o['S'][r, te] - ref['S'][0, r, te])) for r, f, tr, te in spx)
    log(f'  確認 通常の MiniRocket(段階6の Panel → StandardScaler(with_mean=False) → RidgeNTrain)を N_full・乱数0・先頭20 fold で計算すると、'
        f'段階43の参照 ref_N のスコアとの差の最大 {d:.2e} → 一致 {d < 1e-8}')
    assert d < 1e-8
    # ---- 所要時間(乱数0・先頭20 fold・置換5回)
    rows = []
    for name, cfg in configs().items():
        if cfg['env'] != 'rocket':
            continue
        Pt = 5
        o = mr_one_seed(cfg['method'], 0, rocket_data(X, cfg), y, spx, np.vstack([y[None, :], Yp[:Pt]]))
        r = trial_row(name, cfg, o, Pt, nf)
        r['trial_auc_20folds'] = float(np.nanmean(o['auc'][:, 0]))
        r['n_feat'] = o['n_feat']
        rows.append(r)
        log(f'  {name:12s}: 試運転 {o["wall"]:.1f} 秒、1 fold の固定 {r["t_fixed_s"]:.2f} 秒・ラベル1つ {r["t_label_s"]:.4f} 秒、'
            f'特徴量 {o["n_feat"]} 列、有限 {o["check"]}')
    pd.DataFrame(rows).to_csv(os.path.join(TRIAL, 'trial_rocket.csv'), index=False, encoding='utf-8-sig')


def _pre_patch():
    """段階43の run_config は precompute(method, X) で要約の特徴量・距離を作る。詰めた系列(VL)の要約 + LR だけ、
    詰めた系列版の7個(cmp_summary)に差し替える(ほかは段階43のまま)。"""
    orig = s43.precompute

    def pre(method, X):
        if method == 'sumlr' and isinstance(X, VL):
            return cmp_summary(X, [getattr(X, 'lengths')[i] for i in range(len(X))]) if hasattr(X, 'lengths') else None
        return orig(method, X)
    s43.precompute = pre


def vl_with_lengths(Xv, lengths):
    Xv.lengths = np.asarray(lengths)
    return Xv


def part_trial_aeon(log):
    meta, y, sp, Yp = load_base()
    X, L = load_inputs()
    _pre_patch()
    os.makedirs(TRIAL, exist_ok=True)
    log('\n==== 試運転(venv_aeon): 長さのばらつきへの対応・確認・所要時間 ====')
    from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
    from aeon.classification.feature_based import Catch22Classifier
    from aeon.classification.shapelet_based import RDSTClassifier
    from aeon.distances import pairwise_distance
    cap = []
    Xc = {k: vl_with_lengths(aeon_input(X, k, 'cmp'), L[k]) for k in INPUTS}
    tr0, te0 = sp[0][2], sp[0][3]
    for nm, cls, fn in [
        ('Catch22Classifier', Catch22Classifier, lambda Z: Catch22Classifier(random_state=0, n_jobs=1).fit(Z[tr0], y[tr0]).predict_proba(Z[te0])),
        ('RDSTClassifier', RDSTClassifier, lambda Z: RDSTClassifier(random_state=0, n_jobs=1).fit(Z[tr0], y[tr0]).predict(Z[te0])),
        ('KNeighborsTimeSeriesClassifier(DTW)', KNeighborsTimeSeriesClassifier,
         lambda Z: KNeighborsTimeSeriesClassifier(n_neighbors=1, distance='dtw', distance_params={'window': 0.1}).fit(Z[tr0], y[tr0]).predict(Z[te0]))]:
        tag = cls.get_class_tag('capability:unequal_length')
        res = []
        for k in INPUTS:
            try:
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter('always')
                    fn(Xc[k])
                nw = [str(w.message)[:90] for w in wl if 'invalid values' in str(w.message)]
                res.append(f'{k}_cmp 動いた' + (f'(警告: {nw[0]})' if nw else ''))
                ok = True
            except Exception as e:  # noqa: BLE001
                res.append(f'{k}_cmp {type(e).__name__}: {str(e)[:120]}')
                ok = False
        cap.append({'method': nm, 'env': 'venv_aeon(aeon 1.6.0)', 'tag_unequal_length': tag, 'runs_unequal': ok,
                    'min_length': '', 'used': ok, 'note': '; '.join(res)})
        log(f'  対応 {nm}: タグ {tag}、実際の詰めた系列(先頭の fold)で → {"; ".join(res)}')
    cap.append({'method': '要約 + LR', 'env': 'venv_aeon(sklearn)', 'tag_unequal_length': '', 'runs_unequal': True, 'min_length': 1,
                'used': True, 'note': '系列ごとに要約の7個を計算するだけなので長さによらない'})
    with open(os.path.join(TRIAL, 'capability_aeon.json'), 'w', encoding='utf-8') as fh:
        json.dump(cap, fh, ensure_ascii=False, indent=1)
    # ---- 確認: 系列のリスト(VL)の経路が配列と同じ結果になるか(59日の系列で)
    for k in INPUTS:
        full_vl = VL([x[None, :].astype(float) for x in X[(k, 'full')]])
        D1 = pairwise_distance(full_vl, method='dtw', window=0.1)
        Dref = np.load(os.path.join(O45, 'runs', f'b_{k}_w010.npz'))['Dm']
        log(f'  確認 {k}: 59日の系列をリストで渡した DTW(窓 0.1)の距離行列が段階45の保存値と一致 {np.allclose(D1, Dref, rtol=0, atol=1e-10)}')
        assert np.allclose(D1, Dref, rtol=0, atol=1e-10)
    r0, f0, tr0, te0 = sp[0]
    for m in ['catch22', 'rdst']:
        full_vl = VL([x[None, :].astype(float) for x in X[('NP', 'full')]])
        S, Pd, info = s43.fold_task(m, 0, full_vl, tr0, te0, y[None, :])
        ref = np.load(os.path.join(O43, 'runs', f'{m}_NP.npz'))['S'][0, r0, te0]
        d = float(np.max(np.abs(S[0] - ref)))
        log(f'  確認 {m}: NP の59日の系列をリストで渡して段階43の fold_task(乱数0、最初の fold)を計算すると、段階43の保存スコアとの差の最大 {d:.2e} '
            f'→ 一致 {d < 1e-8}(aeon 内部の確認 {info["check"]})')
        assert d < 1e-8
    for k in INPUTS:
        full_vl = VL([x[None, :].astype(float) for x in X[(k, 'full')]])
        F1 = cmp_summary(full_vl, [59] * 120)
        F0 = s43.summary_features(X[(k, 'full')][:, None, :])
        ok = np.allclose(F1[:, :6], F0[:, [0, 1, 2, 3, 4, 6]])
        log(f'  確認 {k}: 要約の関数を59日の系列に当てると段階43の要約7個のうち6個(正の値の和以外)と一致 {ok}')
        assert ok
        F2 = cmp_summary(Xc[k], L[k])
        ok2 = np.allclose(F2[:, 6], L[k]) and np.allclose(F2[:, 5], X[(k, 'full')].sum(1)) and np.allclose(F2[:, 0] * L[k], X[(k, 'full')].sum(1))
        log(f'  確認 {k}_cmp: 要約の長さ = 負の日の数、負の値の和 = 59日の和、平均 × 長さ = 59日の和 {ok2}')
        assert ok2
    # ---- 所要時間(乱数0・先頭20 fold)
    nf = 20
    rows = []
    for name, cfg in configs().items():
        if cfg['env'] != 'aeon':
            continue
        k, m = cfg['input'], cfg['method']
        Z = Xc[k] if cfg['form'] == 'cmp' else aeon_input(X, k, cfg['form'])
        if m.startswith('dtw'):
            t0 = time.time()
            Dm = s45.b_dist(Z, 0.1 if m == 'dtw010' else 1.0)
            td = time.time() - t0
            t1 = time.time()
            auc, bacc, S, Pd0 = s45.b_eval(Dm, y, sp[:nf], Yp, 5)
            te_ = time.time() - t1
            est = (td + te_ * (100 / nf) * (1 + P_KNN) / 6) / 3600
            rows.append({'config': name, 'env': 'aeon', 'method': m, 'input': k, 'form': 'cmp', 'trial_wall_s': td + te_,
                         'dist_s': td, 'eval_s': te_, 'est_hours_direct': est, 'trial_P': 5, 'trial_folds': nf, 'check': bool(np.isfinite(Dm).all()),
                         'trial_auc_20folds': float(np.nanmean(auc[:, 0]))})
            log(f'  {name:15s}: 距離 {td:.1f} 秒・評価(置換5回) {te_:.1f} 秒、有限 {np.isfinite(Dm).all()}')
            continue
        Pt = 2 if m == 'rdst' else 5
        o = s43.run_config(m, name, Z, y, sp, Yp, [0], Pt, log, n_folds=nf)
        r = trial_row(name, cfg, {'t_fixed': o['t_fixed'], 't_label': o['t_label'], 'wall': o['wall'], 'check': o['check_all']}, Pt, nf)
        r['trial_auc_20folds'] = float(np.nanmean(o['fold_auc']))
        rows.append(r)
        log(f'  {name:15s}: 試運転 {o["wall"]:.1f} 秒、1 fold の固定 {r["t_fixed_s"]:.3f} 秒・ラベル1つ {r["t_label_s"]:.4f} 秒、確認 {o["check_all"]}')
    pd.DataFrame(rows).to_csv(os.path.join(TRIAL, 'trial_aeon.csv'), index=False, encoding='utf-8-sig')


# ====================================================================== 計画(所要時間の規則)
def est_config(cfg, row):
    if cfg['method'].startswith('dtw'):
        return float(row['est_hours_direct'])
    chunk = CHUNK.get(cfg['method'], cfg['P'])
    return s44.est_h(row, cfg['P'], len(cfg['seeds']), min(chunk, cfg['P']))


def part_plan(log):
    tr = pd.concat([pd.read_csv(os.path.join(TRIAL, f), encoding='utf-8-sig') for f in ['trial_rocket.csv', 'trial_aeon.csv']])
    tr = tr.set_index('config')
    C = configs()
    log('\n==== 計画(D-028 の所要時間の規則、予算8時間) ====')

    def total(C):
        return sum(est_config(c, tr.loc[n]) for n, c in C.items())
    changed = []
    log(f'  既定の回数(置換200回、1-NN は1000回、MiniRocket は乱数0〜9、aeon は0〜2)での見積もり合計 {total(C):.2f} 時間')
    if total(C) > BUDGET_H:
        for n, c in C.items():
            if c['method'] == 'rdst':
                c['P'] = 100
        changed.append('RDST の置換を100回に減らした')
        log(f'  → 8時間を超えたので RDST の置換を100回に: 合計 {total(C):.2f} 時間')
    if total(C) > BUDGET_H:
        for n, c in C.items():
            if c['method'] == 'mrv':
                c['seeds'] = list(range(5))
        changed.append('MiniRocket(長さがばらばらの版)のカーネルの乱数を0〜4に減らした')
        log(f'  → まだ超えるので MiniRocket(長さがばらばらの版)の乱数を0〜4に: 合計 {total(C):.2f} 時間')
    if not changed:
        log('  → 8時間以内なので、既定の回数のまま')
    plan = {n: {**c, 'est_hours': round(est_config(c, tr.loc[n]), 3)} for n, c in C.items()}
    plan['_total_est_hours'] = round(total(C), 3)
    plan['_changed'] = changed
    with open(os.path.join(OUT, 'plan.json'), 'w', encoding='utf-8') as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    for n, c in C.items():
        log(f'    {n:15s} 置換 {c["P"]:4d} 回・乱数 {c["seeds"]}・見積もり {plan[n]["est_hours"]:.2f} 時間')
    log(f'  見積もり合計 {plan["_total_est_hours"]:.2f} 時間 → outputs/stage48/plan.json')


def load_plan():
    with open(os.path.join(OUT, 'plan.json'), encoding='utf-8') as fh:
        plan = json.load(fh)
    return {k: v for k, v in plan.items() if not k.startswith('_')}, plan


# ====================================================================== 本番
def save_final(name, S, seed_auc, seed_bacc, null, seeds, wall, check, alpha=np.nan, extra=None):
    np.savez(os.path.join(RUNS, f'{name}_final.npz'), S=S, seed_auc=np.asarray(seed_auc), seed_bacc=np.asarray(seed_bacc),
             null=null, seeds=np.array(seeds), wall=wall, check_all=check, alpha_at_max=alpha, **(extra or {}))


def log_result(log, name, seed_auc, seed_bacc, null, wall, t_all, check):
    a = float(np.mean(seed_auc))
    p = (1 + np.sum(null[:, 1] >= a)) / (1 + len(null))
    log(f'  {name:15s}: AUC {a:.4f}(乱数 {np.round(seed_auc, 4).tolist()})、bacc {np.mean(seed_bacc):.4f}、95%点 '
        f'{np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(置換 {len(null)} 回)、確認 {check}  [{wall:.0f} 秒、累計 {(time.time() - t_all) / 3600:.2f} 時間]')


def part_main_rocket(log):
    meta, y, sp, Yp = load_base()
    X, L = load_inputs()
    C, plan = load_plan()
    os.makedirs(RUNS, exist_ok=True)
    log(f'\n==== 本番(venv_rocket) 計画 outputs/stage48/plan.json(見積もり合計 {plan["_total_est_hours"]} 時間) ====')
    t_all = time.time()
    tim = []
    for name, cfg in C.items():
        if cfg['env'] != 'rocket':
            continue
        P, seeds = cfg['P'], cfg['seeds']
        Ylab = np.vstack([y[None, :], Yp[:P]])
        tag = json.dumps({'P': P})
        outs = []
        for s in seeds:
            f = os.path.join(RUNS, f'{name}_s{s}.npz')
            if os.path.exists(f) and str(np.load(f, allow_pickle=True)['tag']) == tag:
                z = np.load(f, allow_pickle=True)
                outs.append({k: z[k] for k in z.files})
                continue
            o = mr_one_seed(cfg['method'], s, rocket_data(X, cfg), y, sp, Ylab)
            np.savez(f, tag=tag, **{k: v for k, v in o.items()})
            outs.append(o)
            tim.append({'config': name, 'seed': s, 'P': P, 'wall_s': o['wall']})
            pd.DataFrame(tim).to_csv(os.path.join(OUT, 'timing_rocket.csv'), index=False, encoding='utf-8-sig')
            log(f'    {name} 乱数{s}: AUC {np.nanmean(o["auc"][:, 0]):.4f}、alpha 上限 {float(o["alpha_at_max"]):.2f}  [{o["wall"]:.0f} 秒]')
        S = np.stack([o['S'] for o in outs])
        auc = np.stack([o['auc'] for o in outs])
        bacc = np.stack([o['bacc'] for o in outs])
        seed_auc, seed_bacc = np.nanmean(auc[:, :, 0], 1), np.nanmean(bacc[:, :, 0], 1)
        null = np.c_[np.nanmean(np.nanmean(bacc[:, :, 1:], 1), 0), np.nanmean(np.nanmean(auc[:, :, 1:], 1), 0)]
        wall = float(sum(float(o['wall']) for o in outs))
        chk = bool(all(bool(o['check']) for o in outs))
        save_final(name, S, seed_auc, seed_bacc, null, seeds, wall, chk, float(np.mean([float(o['alpha_at_max']) for o in outs])))
        log_result(log, name, seed_auc, seed_bacc, null, wall, t_all, chk)
    log(f'\n本番(venv_rocket)の合計 {(time.time() - t_all) / 3600:.2f} 時間(このプロセスで計算した分)')


def part_main_aeon(log):
    meta, y, sp, Yp = load_base()
    X, L = load_inputs()
    _pre_patch()
    C, plan = load_plan()
    os.makedirs(RUNS, exist_ok=True)
    log(f'\n==== 本番(venv_aeon) 計画 outputs/stage48/plan.json(見積もり合計 {plan["_total_est_hours"]} 時間) ====')
    t_all = time.time()
    tim_f = os.path.join(OUT, 'timing_aeon.csv')
    tim = pd.read_csv(tim_f, encoding='utf-8-sig').to_dict('records') if os.path.exists(tim_f) else []
    for name, cfg in C.items():
        if cfg['env'] != 'aeon':
            continue
        k, m, P, seeds = cfg['input'], cfg['method'], cfg['P'], cfg['seeds']
        Z = vl_with_lengths(aeon_input(X, k, 'cmp'), L[k]) if cfg['form'] == 'cmp' else aeon_input(X, k, cfg['form'])
        if os.path.exists(os.path.join(RUNS, f'{name}_final.npz')):
            z = np.load(os.path.join(RUNS, f'{name}_final.npz'), allow_pickle=True)
            if len(z['null']) == P and list(z['seeds']) == list(seeds):
                log(f'  {name}: 途中結果を読み込んだ(AUC {np.mean(z["seed_auc"]):.4f})')
                continue
        if m.startswith('dtw'):
            t0 = time.time()
            Dm = s45.b_dist(Z, 0.1 if m == 'dtw010' else 1.0)
            auc, bacc, S, Pd0 = s45.b_eval(Dm, y, sp, Yp, P)
            wall = time.time() - t0
            null = np.c_[np.nanmean(bacc[:, 1:], 0), np.nanmean(auc[:, 1:], 0)]
            seed_auc, seed_bacc = [float(np.nanmean(auc[:, 0]))], [float(np.nanmean(bacc[:, 0]))]
            save_final(name, S, seed_auc, seed_bacc, null, seeds, wall, bool(np.isfinite(Dm).all()), extra={'Dm': Dm})
            tim.append({'config': name, 'perm_from': 0, 'perm_to': P, 'n_seeds': 1, 'wall_s': wall})
            pd.DataFrame(tim).to_csv(tim_f, index=False, encoding='utf-8-sig')
            log_result(log, name, seed_auc, seed_bacc, null, wall, t_all, bool(np.isfinite(Dm).all()))
            continue
        cs = CHUNK[m]
        tag = json.dumps({'seeds': seeds})
        for a in range(0, P, cs):
            b = min(a + cs, P)
            f = os.path.join(RUNS, f'{name}_p{a:04d}-{b:04d}.npz')
            if os.path.exists(f) and str(np.load(f, allow_pickle=True)['tag']) == tag:
                continue
            o = s43.run_config(m, name, Z, y, sp, Yp[a:b], seeds, b - a, log)
            np.savez(f, tag=tag, S=o['S'], seed_auc=o['seed_auc'], seed_bacc=o['seed_bacc'], null=o['null'],
                     wall=o['wall'], check_all=o['check_all'])
            tim = [t for t in tim if not (t['config'] == name and t['perm_from'] == a)]
            tim.append({'config': name, 'perm_from': a, 'perm_to': b, 'n_seeds': len(seeds), 'wall_s': o['wall']})
            pd.DataFrame(tim).to_csv(tim_f, index=False, encoding='utf-8-sig')
            log(f'    {name} 置換 {a}〜{b - 1}: 観測 AUC {o["seed_auc"].mean():.4f}、確認 {o["check_all"]}  [{o["wall"]:.0f} 秒、'
                f'累計 {(time.time() - t_all) / 3600:.2f} 時間]')
        zs = [np.load(os.path.join(RUNS, f'{name}_p{a:04d}-{min(a + cs, P):04d}.npz'), allow_pickle=True) for a in range(0, P, cs)]
        sa = np.array([z['seed_auc'] for z in zs])
        same = bool(np.allclose(sa, sa[0], atol=1e-12, rtol=0))
        null = np.vstack([z['null'] for z in zs])
        wall = float(sum(float(z['wall']) for z in zs))
        chk = bool(all(bool(z['check_all']) for z in zs)) and same
        save_final(name, zs[0]['S'], zs[0]['seed_auc'], zs[0]['seed_bacc'], null, seeds, wall, chk, extra={'chunks_same_obs': same})
        log(f'    {name}: まとまり {len(zs)} 個の観測の全体 AUC が一致 {same}')
        log_result(log, name, zs[0]['seed_auc'], zs[0]['seed_bacc'], null, wall, t_all, chk)
    log(f'\n本番(venv_aeon)の合計 {(time.time() - t_all) / 3600:.2f} 時間(このプロセスで計算した分)')


# ====================================================================== post(venv_rocket)
def baselines():
    """比較の基準(今の系列)の保存値: 名前 → (S, seed_auc, 表の行)。"""
    sm43 = pd.read_csv(os.path.join(O43, 'auc_summary.csv'), encoding='utf-8-sig')
    ref = pd.read_csv(os.path.join(D43, 'ref_summary.csv'), encoding='utf-8-sig')
    dw = pd.read_csv(os.path.join(O45, 'dtw_window.csv'), encoding='utf-8-sig')
    B = {}
    for k in INPUTS:
        z = np.load(os.path.join(D43, f'ref_{k}.npz'))
        r = ref[ref.input == k].iloc[0]
        B[f'ref_{k}'] = (z['S'], z['all_auc'], {'input': k, 'method': 'mr', 'form': 'full', 'auc': r.auc, 'seed_min': r.seed_min,
                                                 'seed_max': r.seed_max, 'bacc': r.bacc, 'auc_null_q95': r.auc_null_q95, 'p': r.p,
                                                 'p_bacc': r.p_bacc, 'n_perm': int(r.n_perm), 'n_seeds': int(r.n_seeds), 'seeds': '0〜9',
                                                 'alpha_at_max': r.alpha_at_max, 'source': '段階39〜41(段階43の ref_summary)'})
        for m in ['catch22', 'rdst', 'sumlr']:
            z = np.load(os.path.join(O43, 'runs', f'{m}_{k}.npz'), allow_pickle=True)
            r = sm43[(sm43.method == m) & (sm43.input == k)].iloc[0]
            B[f's43_{m}_{k}'] = (z['S'], z['seed_auc'], {'input': k, 'method': m, 'form': 'full', 'auc': r.auc, 'seed_min': r.seed_min,
                                                         'seed_max': r.seed_max, 'bacc': r.bacc, 'null_mean': r.null_mean,
                                                         'auc_null_q95': r.auc_null_q95, 'p': r.p, 'p_bacc': r.p_bacc,
                                                         'n_perm': int(r.n_perm), 'n_seeds': int(r.n_seeds),
                                                         'seeds': ' '.join(map(str, z['seeds'])), 'source': '段階43'})
        for w, wv in [('010', 0.1), ('100', 1.0)]:
            z = np.load(os.path.join(O45, 'runs', f'b_{k}_w{w}.npz'), allow_pickle=True)
            r = dw[(dw.input == k) & np.isclose(dw.window, wv) & dw.distance.str.startswith('DTW')].iloc[0]
            sa = np.array([np.nanmean(z['auc'][:, 0])])
            assert np.isclose(sa[0], r.auc)
            B[f's45_dtw{w}_{k}'] = (z['S'], sa, {'input': k, 'method': f'dtw{w}', 'form': 'full', 'auc': r.auc, 'seed_min': r.auc,
                                                 'seed_max': r.auc, 'bacc': r.bacc, 'auc_null_q95': r.auc_null_q95, 'p': r.p,
                                                 'p_bacc': r.p_bacc, 'n_perm': int(r.n_perm), 'n_seeds': 1, 'seeds': '0',
                                                 'source': '段階45(DTW の窓)'})
    return B


def readings(row_full_p, row_cmp_p, lo, hi):
    if row_full_p >= 0.05 and row_cmp_p >= 0.05:
        return '4', '詰めた系列も今の系列も p ≥ 0.05(記述のみ)'
    if hi < 0:
        return '1', '詰めた系列で下がり、差の区間が0より下 → 時期・間隔の情報が識別に効いている'
    if lo > 0:
        return '3', '詰めた系列の方が高く、差の区間が0より上 → 0がノイズになっていた可能性'
    if row_cmp_p < 0.05:
        return '2', '差の区間が0を含み、詰めた系列でも p < 0.05 → 減少の値の並びだけでも識別できる(時期・間隔が必要かは確かめられない)'
    return '補い', '差の区間が0を含み、詰めた系列は p ≥ 0.05、今の系列は p < 0.05 → 判定なし(差も、詰めた系列だけでの識別も確かめられない)'


def part_post(log):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage41'))
    import run_stage41 as s41
    s43.s27 = s41.s38.s27
    meta, y, sp, Yp = load_base()
    C, plan = load_plan()
    log('\n==== post(venv_rocket): まとめ・差(市町村単位のクラスターブートストラップ2000回)・図 ====')
    rows, res = [], {}
    for name, cfg in C.items():
        z = np.load(os.path.join(RUNS, f'{name}_final.npz'), allow_pickle=True)
        null = z['null']
        a, b = float(np.mean(z['seed_auc'])), float(np.mean(z['seed_bacc']))
        P = len(null)
        rows.append({'input': cfg['input'], 'method': cfg['method'], 'form': cfg['form'], 'config': name, 'auc': a,
                     'seed_min': float(np.min(z['seed_auc'])), 'seed_max': float(np.max(z['seed_auc'])), 'bacc': b,
                     'null_mean': float(np.nanmean(null[:, 1])), 'auc_null_q95': float(np.nanquantile(null[:, 1], .95)),
                     'p': (1 + np.sum(null[:, 1] >= a)) / (1 + P), 'bacc_null_q95': float(np.nanquantile(null[:, 0], .95)),
                     'p_bacc': (1 + np.sum(null[:, 0] >= b)) / (1 + P), 'n_perm': P, 'n_seeds': len(z['seeds']),
                     'seeds': ' '.join(map(str, z['seeds'])), 'alpha_at_max': float(z['alpha_at_max']),
                     'check': bool(z['check_all']), 'source': '段階48(新規)', 'new_test': True})
        res[name] = {'S': z['S'], 'seed': [{'all_auc': v} for v in z['seed_auc']]}
    B = baselines()
    for nm, (S, sa, r) in B.items():
        rows.append({**r, 'config': nm, 'new_test': False})
        res[nm] = {'S': S, 'seed': [{'all_auc': v} for v in sa]}
    # 参考: 段階44(乱数3〜5 などで置換1000回)
    p44 = pd.read_csv(os.path.join(O44, 'perm_summary.csv'), encoding='utf-8-sig')
    for _, r in p44.iterrows():
        mm = {'catch22': 'catch22', 'rdst': 'rdst', 'knn_dtw': 'dtw010'}.get(r.method)
        if mm and r.input in INPUTS:
            rows.append({'input': r.input, 'method': mm, 'form': 'full', 'config': f's44_{r.method}_{r.input}', 'auc': r.auc,
                         'bacc': r.bacc, 'auc_null_q95': r.auc_null_q95, 'p': r.p, 'p_bacc': r.p_bacc, 'n_perm': int(r.n_perm),
                         'seeds': str(r.seeds), 'source': '段階44(参考)', 'new_test': False})
    sm = pd.DataFrame(rows)
    sm['p_lt_005'] = sm.p < 0.05
    sm.to_csv(os.path.join(OUT, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ(p は補正前、置換は市町村×年の中)]')
    log(sm[['input', 'method', 'form', 'config', 'auc', 'seed_min', 'seed_max', 'bacc', 'auc_null_q95', 'p', 'n_perm', 'seeds', 'source']]
        .round(4).to_string(index=False))
    # ---- 差
    pairs = []
    for k in INPUTS:
        pairs += [(f'mrv_{k}_cmp', f'mrv_{k}_full'), (f'mr_{k}_bin', f'ref_{k}'), (f'mrv_{k}_full', f'ref_{k}'),
                  (f'catch22_{k}_cmp', f's43_catch22_{k}'), (f'catch22_{k}_bin', f's43_catch22_{k}'),
                  (f'dtw010_{k}_cmp', f's45_dtw010_{k}'), (f'dtw100_{k}_cmp', f's45_dtw100_{k}'),
                  (f'rdst_{k}_cmp', f's43_rdst_{k}'), (f'sumlr_{k}_cmp', f's43_sumlr_{k}')]
    dd, boot = s43.diffs_seed_norm(res, pairs, meta, sp, 2000, '120件')
    kind = {'cmp': '詰めた − 今', 'bin': '0/1 − 今'}
    dd['input'] = [a.split(' − ')[0].split('_')[1] for a in dd.comparison]
    dd['method'] = [a.split(' − ')[0].split('_')[0] for a in dd.comparison]
    dd['kind'] = [('実装の違い(長さがばらばらの版 − 通常)' if a.startswith('mrv') and a.split(' − ')[0].endswith('full')
                   else kind[a.split(' − ')[0].split('_')[2]]) for a in dd.comparison]
    dd['ci_contains_0'] = (dd.boot_q025 <= 0) & (dd.boot_q975 >= 0)
    dd.to_csv(os.path.join(OUT, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[差(市町村単位のクラスターブートストラップ2000回、段階43の diffs_seed_norm)]')
    log(dd[['input', 'method', 'kind', 'comparison', 'point_fold_mean', 'boot_q025', 'boot_q975', 'ci_contains_0']].round(4).to_string(index=False))
    # ---- 読み方
    smi = sm.set_index('config')
    rr = []
    for k in INPUTS:
        for m, base in [('mrv', f'mrv_{k}_full'), ('catch22', f's43_catch22_{k}'), ('dtw010', f's45_dtw010_{k}'),
                        ('dtw100', f's45_dtw100_{k}'), ('rdst', f's43_rdst_{k}'), ('sumlr', f's43_sumlr_{k}')]:
            c = f'{m}_{k}_cmp'
            d = dd[dd.comparison == f'{c} − {base}'].iloc[0]
            code, txt = readings(smi.loc[base, 'p'], smi.loc[c, 'p'], d.boot_q025, d.boot_q975)
            r = {'input': k, 'method': m, 'auc_full': smi.loc[base, 'auc'], 'p_full': smi.loc[base, 'p'], 'auc_cmp': smi.loc[c, 'auc'],
                 'p_cmp': smi.loc[c, 'p'], 'diff_cmp': d.point_fold_mean, 'ci_lo': d.boot_q025, 'ci_hi': d.boot_q975,
                 'reading': code, 'reading_text': txt}
            bn = {'mrv': (f'mr_{k}_bin', f'ref_{k}'), 'catch22': (f'catch22_{k}_bin', f's43_catch22_{k}')}.get(m)
            if bn:
                db = dd[dd.comparison == f'{bn[0]} − {bn[1]}'].iloc[0]
                r.update({'auc_bin': smi.loc[bn[0], 'auc'], 'p_bin': smi.loc[bn[0], 'p'], 'diff_bin': db.point_fold_mean,
                          'ci_bin_lo': db.boot_q025, 'ci_bin_hi': db.boot_q975,
                          'closer_to_full': '詰めた系列' if abs(d.point_fold_mean) < abs(db.point_fold_mean) else '0/1の系列',
                          'bin_reading': ('減少の大きさを除いても、時期・間隔だけで識別できる' if smi.loc[bn[0], 'p'] < 0.05
                                          else '0/1の系列は p ≥ 0.05')})
            rr.append(r)
            log(f'  [{k} {m}] 今 {r["auc_full"]:.3f}(p {r["p_full"]:.3f}) → 詰めた {r["auc_cmp"]:.3f}(p {r["p_cmp"]:.3f})、差 '
                f'{r["diff_cmp"]:+.3f} [{r["ci_lo"]:+.3f}, {r["ci_hi"]:+.3f}] → 読み方 {code}: {txt}')
            if bn:
                log(f'      0/1 {r["auc_bin"]:.3f}(p {r["p_bin"]:.3f})、差 {r["diff_bin"]:+.3f} [{r["ci_bin_lo"]:+.3f}, {r["ci_bin_hi"]:+.3f}] → '
                    f'{r["bin_reading"]}。今の系列に近いのは {r["closer_to_full"]}')
    rd = pd.DataFrame(rr)
    rd.to_csv(os.path.join(OUT, 'readings.csv'), index=False, encoding='utf-8-sig')
    new = sm[sm.new_test]
    log(f'\n  新しく置換で p を出した比較 {len(new)} 個、うち補正前 p < 0.05 は {int((new.p < 0.05).sum())} 個'
        f'({", ".join(new.config[new.p < 0.05])})')
    # ---- capability.csv
    cap = []
    for f in ['capability_rocket.json', 'capability_aeon.json']:
        with open(os.path.join(TRIAL, f), encoding='utf-8') as fh:
            cap += json.load(fh)
    pd.DataFrame(cap).to_csv(os.path.join(OUT, 'capability.csv'), index=False, encoding='utf-8-sig')
    # ---- timing.csv(まとめ)
    tl = []
    for f in ['timing_rocket.csv', 'timing_aeon.csv']:
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            t = pd.read_csv(p, encoding='utf-8-sig')
            tl.append(t.groupby('config').wall_s.sum().reset_index())
    if tl:
        tt = pd.concat(tl)
        tt['est_hours'] = [C[c]['est_hours'] if c in C else np.nan for c in tt.config]
        tt['wall_hours'] = tt.wall_s / 3600
        tt.to_csv(os.path.join(OUT, 'timing.csv'), index=False, encoding='utf-8-sig')
        log(f'  所要時間: 実際の合計 {tt.wall_hours.sum():.2f} 時間(見積もり {plan["_total_est_hours"]} 時間)')
    plot_auc(sm, rd)
    plot_lengths()


def plot_auc(sm, rd):
    plt = s43._mpl()
    methods = [('mrv', 'MiniRocket\n(ばらばらの版)'), ('catch22', 'Catch22'), ('dtw010', 'DTW 1-NN\n窓 0.1'), ('dtw100', 'DTW 1-NN\n窓 1.0'),
               ('rdst', 'RDST'), ('sumlr', '要約 + LR')]
    col = {'full': '#8c8b86', 'cmp': s43.C_HI, 'bin': s43.C_LO}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, k in zip(axes, INPUTS):
        for i, (m, lab) in enumerate(methods):
            r = rd[(rd.input == k) & (rd.method == m)].iloc[0]
            vals = [('full', r.auc_full, r.p_full), ('cmp', r.auc_cmp, r.p_cmp)]
            if pd.notna(r.get('auc_bin', np.nan)):
                vals.append(('bin', r.auc_bin, r.p_bin))
            for j, (form, a, p) in enumerate(vals):
                x = i + (j - 1) * 0.27
                ax.bar(x, a - 0.5, bottom=0.5, width=0.25, color=col[form], label=FORMS[form] if i == 0 else None)
                ax.text(x, max(a, 0.5) + 0.006, f'{a:.3f}' + ('*' if p < 0.05 else ''), ha='center', va='bottom', fontsize=7, color=s43.INK,
                        rotation=90)
            if m == 'mrv':
                rr = sm[sm.config == f'ref_{k}'].iloc[0]
                ax.plot([i - 0.27 - 0.125, i - 0.27 + 0.125], [rr.auc, rr.auc], color=s43.INK, lw=1.2, ls='--',
                        label='通常の MiniRocket(保存値)' if True else None)
        ax.axhline(0.5, color=s43.MUTED, lw=0.8)
        ax.set_xticks(range(len(methods)), [m[1] for m in methods], fontsize=8.5)
        ax.set_title(f'{s43.INAME[k]}', loc='left', fontsize=10, color=s43.INK)
        ax.set_ylim(0.38, 0.76)
        s43.style(ax)
    axes[0].set_ylabel('全体 AUC')
    h, lab = axes[0].get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, lab):
        seen.setdefault(ll, hh)
    fig.legend(seen.values(), seen.keys(), loc='lower center', ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle('段階48: 今の系列(0を入れた59日)・詰めた系列(負の日だけ)・0/1の系列の全体 AUC(* = 補正前 p < 0.05)',
                 x=0.01, ha='left', fontsize=11, color=s43.INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(OUT, 'fig_auc_compare.png'), dpi=150)
    plt.close(fig)


def plot_lengths():
    plt = s43._mpl()
    d = pd.read_csv(os.path.join(OUT, 'lengths.csv'), encoding='utf-8-sig')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k in zip(axes, INPUTS):
        L = d[f'L_{k}']
        bins = np.arange(L.min() - 0.5, L.max() + 1.5, 1)
        for yy, c, lab in [(1, s43.C_HI, '多収'), (0, s43.C_LO, '低収')]:
            v = L[d.y == yy]
            ax.hist(v, bins=bins, alpha=0.55, color=c, label=f'{lab}({len(v)}件、平均 {v.mean():.1f})')
        ax.set_title(f'{k}_cmp の長さ(値が負の日の数)', loc='left', fontsize=10, color=s43.INK)
        ax.set_xlabel('日数')
        ax.legend(frameon=False, fontsize=8)
        s43.style(ax)
    axes[0].set_ylabel('圃場の数')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_lengths.png'), dpi=150)
    plt.close(fig)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['prep', 'trial_rocket', 'trial_aeon', 'plan', 'main_rocket', 'main_aeon', 'post', 'fig'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log, fh = s43.open_log(os.path.join(OUT, 'run_log.txt'), append=True)
    t0 = time.time()
    log(f'\n######## 段階48 --part {args.part}  {time.strftime("%Y-%m-%d %H:%M:%S")}  Python {sys.version.split()[0]}  ({sys.executable})  並列数 {N_JOBS}')
    {'prep': part_prep, 'trial_rocket': part_trial_rocket, 'trial_aeon': part_trial_aeon, 'plan': part_plan,
     'main_rocket': part_main_rocket, 'main_aeon': part_main_aeon, 'post': part_post,
     'fig': lambda lg: (plot_auc(pd.read_csv(os.path.join(OUT, 'auc_summary.csv'), encoding='utf-8-sig'),
                                 pd.read_csv(os.path.join(OUT, 'readings.csv'), encoding='utf-8-sig')), plot_lengths())}[args.part](log)
    log(f'--part {args.part} の時間 {time.time() - t0:.0f} 秒')
    fh.close()


if __name__ == '__main__':
    main()
