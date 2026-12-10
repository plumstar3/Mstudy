"""
段階46: 条件付きロジスティック回帰で特徴量の重なりを記述する(EXP-055、D-026)。

層(市町村×年)を条件付けた条件付きロジスティック回帰(CLR)で、
  F1 NP_mag(雨の直後の減少の大きさ)、F2 RISE_mag(雨での上昇量)、F3 減少が現れない最長の期間(G1 か longstretch1)、
  F4 CO_FirstMin_ac(NP の catch22)
の単独の効果と、ほかの特徴量で調整した後の効果を並べる。設定と読み方は docs/decisions.md の D-026(計算の前に記録)。

実行(リポジトリのルートから):
  rocket\\venv_aeon\\Scripts\\python rocket\\analysis\\stage46\\run_stage46.py --part c22     (catch24 の再利用と一致の確認、書き出し)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage46\\run_stage46.py --part step1  (手順1: longstretch1 の意味の確認)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage46\\run_stage46.py --part main   (手順2〜4)
出力: rocket/outputs/stage46/、受け渡しのデータは rocket/data/processed/stage46/
"""
import os

for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from itertools import combinations  # noqa: E402
from math import comb, log as mlog  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, ROCKET_DIR)
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage46')
DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage46')
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D38 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38')
O45RUNS = os.path.join(ROCKET_DIR, 'outputs', 'stage45', 'runs')
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

T = 59
EARLY = (1, 34)
LATE = (35, 59)
RHO_RULE = 0.8
STRETCH_RULE = 0.95
P_PERM = 10000
B_BOOT = 2000
N_JOBS = 16
SCORE_TOL = 1e-4
SE_MAX = 5.0
ALPHAS = np.logspace(-4, 0.5, 19)
FNUM = {'F1': 1, 'F2': 2, 'F3': 3, 'F4': 4}
DESC = {'NP_mag': '雨の直後の減少の大きさ −mean(NP)', 'RISE_mag': '雨での上昇量の平均(段階39の RISE)',
        'G1': '雨の直後の減少が現れない(NP = 0)最長の日数', 'longstretch1': 'SB_BinaryStats_mean_longstretch1(NP)',
        'FirstMin_ac': 'CO_FirstMin_ac(NP の自己相関の最初の極小)',
        'NP_mag_early': '前半〜中盤(1〜34日)の減少の大きさ', 'NP_mag_late': '後半(35〜59日)の減少の大きさ',
        'n_events': '雨のイベント数(参考)', 'G2': '雨の日の無い日が続く最長の日数(参考)'}
INK = '#28251f'
C_MARG = '#7a7770'
C_ADJ = '#2a78d6'
C_REF = '#eb6834'


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


# ====================================================================== 共通
def load_meta():
    meta = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    return meta, meta.y.values.astype(int), meta.muniyear.values.astype(str)


def longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def aeon_longstretch1(x):
    """aeon 1.6.0 の _SB_BinaryStats_mean_longstretch1 + _long_stretch の numpy での再現(最後の1点は使わない)。"""
    s = x.mean()
    mb = (x[:-1] - s > 0).astype(float)
    last, mx = 0, 0
    for i in range(len(mb)):
        if mb[i] != 1 or i == len(mb) - 1:
            mx = max(mx, i - last)
            last = i
    return mx


def center(v, g):
    return v - pd.Series(v).groupby(g).transform('mean').values


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def build_base():
    """段階39の day_table で NP・RISE・雨のイベントを作り直し、段階38・39・43 の保存値と一致を確かめる。"""
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage38'))
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
    import run_stage39 as s39
    meta, y, g = load_meta()
    D, E, NP, RISE, m39 = s39.day_table(log)
    ok_order = np.array_equal(m39.field_id.values, meta.field_id.values) and np.array_equal(m39.year.values, meta.year.values)
    X43 = np.load(os.path.join(D43, 'X_NP.npy'))
    ok_np43 = np.array_equal(X43, NP)
    ok_np39 = np.array_equal(np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :], NP)
    rain = RISE > 0
    rise_mag = RISE.sum(1) / np.maximum(rain.sum(1), 1)
    fs = pd.read_csv(os.path.join(D39, 'field_summaries.csv'), encoding='utf-8-sig')
    ok_rise = np.allclose(fs.RISE.values, rise_mag, rtol=0, atol=1e-15)
    nev = meta[['field_id', 'year']].merge(E.groupby(['field_id', 'year']).size().rename('n').reset_index(), how='left').n
    ev38 = pd.read_csv(os.path.join(D38, 'rain_events.csv'), encoding='utf-8-sig')
    nev38 = meta[['field_id', 'year']].merge(ev38.groupby(['field_id', 'year']).size().rename('n').reset_index(), how='left').n
    ok_ev = nev.notna().all() and np.array_equal(nev.values, nev38.values)
    ok_y = np.array_equal(m39.y.values, y)
    log(f'  確認 段階39の meta と段階43の meta の並び(field_id・year)が一致 {ok_order}、ラベルが一致 {ok_y}')
    log(f'  確認 段階39の day_table の NP が段階43の X_NP.npy と一致 {ok_np43}、段階39の NP_X.npy と一致 {ok_np39}')
    log(f'  確認 RISE_mag(1〜59日の max(Δθ, 0) の合計 ÷ 雨の日の数)が段階39の field_summaries.csv の RISE と一致 {ok_rise}')
    log(f'  確認 雨のイベント数が段階38の rain_events.csv の件数と一致し、120件すべてにある {ok_ev}(平均 {nev.mean():.2f})')
    assert ok_order and ok_np43 and ok_np39 and ok_rise and ok_ev and ok_y
    c24 = pd.read_csv(os.path.join(DATA, 'catch24_NP.csv'), encoding='utf-8-sig')
    assert np.array_equal(c24.field_id.values, meta.field_id.values) and np.array_equal(c24.year.values, meta.year.values)
    return dict(meta=meta, y=y, g=g, NP=NP, RISE=RISE, rain=rain, rise_mag=rise_mag, n_events=nev.values.astype(float), c24=c24)


# ====================================================================== c22(venv_aeon)
def part_c22():
    log(f'\n######## 段階46 --part c22  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage45'))
    import run_stage45 as s45
    import aeon
    meta, y, g = load_meta()
    X = np.ascontiguousarray(np.load(os.path.join(D43, 'X_NP.npy'))[:, None, :])
    names = s45.c22_names()
    F45 = np.load(os.path.join(O45RUNS, 'a_features.npz'))['F']
    F = s45.c22_transform(X, y)
    same = np.array_equal(F, F45)
    mx = float(np.nanmax(np.abs(F - F45)))
    log(f'  aeon {aeon.__version__}。段階45の保存値(outputs/stage45/runs/a_features.npz)を再利用し、段階45の c22_transform'
        f'(catch24・outlier_norm・replace_nans)で計算し直して比べた: 完全一致 {same}、差の最大 {mx:.2e}')
    assert np.allclose(F, F45, rtol=0, atol=1e-12)
    df = pd.DataFrame(F45, columns=names)
    df.insert(0, 'year', meta.year.values)
    df.insert(0, 'field_id', meta.field_id.values)
    df.to_csv(os.path.join(DATA, 'catch24_NP.csv'), index=False, encoding='utf-8-sig')
    log(f'  書き出し: data/processed/stage46/catch24_NP.csv({df.shape[0]} 件 × 24 特徴、値は段階45の保存値)')


# ====================================================================== 手順1
def part_step1():
    import statsmodels
    log(f'\n######## 段階46 --part step1  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    log(f'  statsmodels {statsmodels.__version__}(この段階で venv_rocket に追加。依存の patsy・formulaic・interface_meta・narwhals・'
        f'wrapt も入った。既存のパッケージの版は変わっていない。requirements.txt を pip freeze で更新)')
    log('\n==== 入力の作成と確認(段階39の day_table を import) ====')
    B = build_base()
    meta, y, g, NP, rain, c24 = B['meta'], B['y'], B['g'], B['NP'], B['rain'], B['c24']
    # 層
    st = meta.groupby('muniyear').agg(n=('y', 'size'), k=('y', 'sum'))
    log('\n==== 層(市町村×年) ====')
    log(f'  層の数 {len(st)}、件数の分布(件数: 層の数) {st.n.value_counts().sort_index().to_dict()}')
    log('  件数 × 多収の数:\n' + pd.crosstab(st.n, st.k).to_string())
    uni = st[(st.k == 0) | (st.k == st.n)]
    log(f'  全員が同じラベルの層(CLR で情報を持たない): {uni.index.tolist()}(計 {int(uni.n.sum())} 件)→ 実質 '
        f'{len(st) - len(uni)} 層・{int(len(meta) - uni.n.sum())} 件')
    # 手順1
    log('\n==== 手順1: longstretch1 の意味の確認 ====')
    ls = c24['SB_BinaryStats_mean_longstretch1'].values
    rows = []
    for i in range(len(meta)):
        x = NP[i]
        m = x.mean()
        above = x > m
        rows.append({'field_id': meta.field_id[i], 'year': meta.year[i], 'muniyear': g[i], 'y': y[i],
                     'longstretch1': ls[i], 'longstretch1_numpy': aeon_longstretch1(x),
                     'G1': longest_run(x == 0), 'G2': longest_run(~rain[i]),
                     'L_above58': longest_run(above[:-1]),
                     'n_zero_days': int((x == 0).sum()), 'n_rain_days': int(rain[i].sum()), 'np_mean': m,
                     'n_above': int(above.sum()), 'share_zero_in_above': float((x[above] == 0).mean()) if above.any() else np.nan})
    S = pd.DataFrame(rows)
    ok_np = np.array_equal(S.longstretch1.values, S.longstretch1_numpy.values)
    log(f'  確認 aeon の数え方の numpy での再現(最後の1点を使わず、平均より上でない点どうしの間隔)が catch24 の値と一致 {ok_np}')
    assert ok_np
    log(f'  NP が平均より上の日のうち NP = 0 の日の割合: 最小 {S.share_zero_in_above.min():.3f}、5%点 '
        f'{S.share_zero_in_above.quantile(.05):.3f}、中央値 {S.share_zero_in_above.median():.3f}、1 の圃場 '
        f'{int((S.share_zero_in_above == 1).sum())}/120')
    summ = []
    for b in ['G1', 'G2', 'L_above58']:
        r_all = spearman(S.longstretch1, S[b])
        r_w = spearman(center(S.longstretch1.values.astype(float), g), center(S[b].values.astype(float), g))
        summ.append({'compare': f'longstretch1 ~ {b}', 'rho_all': r_all, 'rho_within': r_w,
                     'frac_equal': float((S.longstretch1 == S[b]).mean()),
                     'frac_equal_plus1': float((S.longstretch1 == S[b] + 1).mean()),
                     'frac_equal_or_plus1': float(((S.longstretch1 == S[b]) | (S.longstretch1 == S[b] + 1)).mean())})
    r_g = spearman(S.G1, S.G2)
    r_gw = spearman(center(S.G1.values.astype(float), g), center(S.G2.values.astype(float), g))
    summ.append({'compare': 'G1 ~ G2', 'rho_all': r_g, 'rho_within': r_gw, 'frac_equal': float((S.G1 == S.G2).mean()),
                 'frac_equal_plus1': np.nan, 'frac_equal_or_plus1': np.nan})
    SM = pd.DataFrame(summ)
    log(SM.round(4).to_string(index=False))
    log(f'  値の範囲: longstretch1 {S.longstretch1.min():.0f}〜{S.longstretch1.max():.0f}、G1 {S.G1.min()}〜{S.G1.max()}、'
        f'G2 {S.G2.min()}〜{S.G2.max()}')
    S.to_csv(os.path.join(OUT, 'stretch_check.csv'), index=False, encoding='utf-8-sig')
    SM.to_csv(os.path.join(OUT, 'stretch_check_summary.csv'), index=False, encoding='utf-8-sig')
    rw = float(SM.loc[SM['compare'] == 'longstretch1 ~ G1', 'rho_within'].iloc[0])
    f3 = 'G1' if rw >= STRETCH_RULE else 'longstretch1'
    log(f'\n  [判断(D-026)] 層の中で中心化した後の ρ(longstretch1, G1) = {rw:.4f} '
        f'{"≥" if rw >= STRETCH_RULE else "<"} {STRETCH_RULE} → F3 = {f3}')
    with open(os.path.join(DATA, 'step1_decision.json'), 'w', encoding='utf-8') as f:
        json.dump({'rho_within_longstretch1_G1': rw, 'F3': f3}, f, ensure_ascii=False, indent=1)


# ====================================================================== CLR の道具
def l0_of(y, g):
    tot = 0.0
    for s in np.unique(g):
        m = g == s
        tot -= mlog(comb(int(m.sum()), int(y[m].sum())))
    return tot


def clogl(beta, y, Z, g):
    """自作の条件付き対数尤度(層ごとに組み合わせを数え上げる)。"""
    from scipy.special import logsumexp
    tot = 0.0
    for s in np.unique(g):
        idx = np.flatnonzero(g == s)
        n, k = len(idx), int(y[idx].sum())
        if k in (0, n):
            continue
        eta = Z[idx] @ beta
        num = eta[y[idx] == 1].sum()
        den = logsumexp([eta[list(c)].sum() for c in combinations(range(n), k)])
        tot += num - den
    return tot


def clr_fit(y, Z, g):
    """戻り値: params, bse, llf, converged, max|score|。Z の列が0個なら ℓ(0)。"""
    if Z.shape[1] == 0:
        return np.zeros(0), np.zeros(0), l0_of(y, g), True, 0.0
    from statsmodels.discrete.conditional_models import ConditionalLogit
    mod = ConditionalLogit(y, Z, groups=g)
    r = mod.fit(disp=0, maxiter=200)
    sc = float(np.max(np.abs(mod.score(r.params))))
    if not np.isfinite(sc) or sc >= SCORE_TOL:
        try:
            r2 = mod.fit(method='newton', disp=0, maxiter=200, start_params=r.params)
            sc2 = float(np.max(np.abs(mod.score(r2.params))))
            if np.isfinite(sc2) and (sc2 < sc or not np.isfinite(sc)):
                r, sc = r2, sc2
        except Exception:
            pass
    bse = np.asarray(r.bse, float)
    return np.asarray(r.params, float), bse, float(r.llf), bool(np.isfinite(sc) and sc < SCORE_TOL), sc


def lr_p(l1, l0, df):
    from scipy.stats import chi2
    s = max(2 * (l1 - l0), 0.0)
    return s, float(chi2.sf(s, df))


def unstable(b, se, conv):
    return (not conv) or np.any(~np.isfinite(se)) or np.any(se > SE_MAX) or np.any(np.abs(b) > SE_MAX)


def perm_task(i, y, Z, g):
    from src.evaluation import permute_within
    yp = permute_within(y, g, np.random.default_rng([0, i]))
    b, se, llf, conv, _ = clr_fit(yp, Z, g)
    return llf, conv


def boot_task(b, y, Zs, g, subsets):
    """層のクラスターブートストラップ1回。subsets: {名前: 列の index のタプル}。"""
    strata = np.unique(g)
    rng = np.random.default_rng([46, b])
    pick = rng.choice(len(strata), len(strata), replace=True)
    idx, gg = [], []
    for pos, s in enumerate(pick):
        ii = np.flatnonzero(g == strata[s])
        idx.append(ii)
        gg += [f'b{pos}'] * len(ii)
    idx = np.concatenate(idx)
    gg = np.array(gg)
    yb = y[idx]
    out = {'l0': l0_of(yb, gg)}
    for key, (Z, subs) in Zs.items():
        Zb = Z[idx]
        res = {}
        for cols in subs:
            pb, se, llf, conv, _ = clr_fit(yb, Zb[:, list(cols)], gg)
            res[cols] = (llf, conv, pb)
        out[key] = res
    return out


def dominance(r2):
    """r2: {列のタプル(昇順): R²}。一般優越と、大きさごとの条件付き優越。"""
    full = max(r2, key=len)
    k = len(full)
    gen, cond = {}, {}
    for j in full:
        per = []
        for size in range(k):
            inc = [r2[tuple(sorted(s + (j,)))] - r2[s] for s in r2 if len(s) == size and j not in s]
            per.append(float(np.mean(inc)))
        cond[j] = per
        gen[j] = float(np.mean(per))
    return gen, cond


def all_subsets(cols):
    return [tuple(c) for r in range(len(cols) + 1) for c in combinations(cols, r)]


def ridge_loso(y, Z, g):
    """層を1つずつ丸ごと抜く交差検証で alpha を選び、全件で当てはめた ridge の係数を返す。"""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    strata = [s for s in np.unique(g) if 0 < y[g == s].sum() < (g == s).sum()]
    cv = []
    for a in ALPHAS:
        tot = 0.0
        for s in strata:
            tr = g != s
            r = ConditionalLogit(y[tr], Z[tr], groups=g[tr]).fit_regularized(alpha=a, L1_wt=0.0)
            te = g == s
            tot += clogl(np.asarray(r.params), y[te], Z[te], g[te])
        cv.append(tot)
    a_best = float(ALPHAS[int(np.argmax(cv))])
    r = ConditionalLogit(y, Z, groups=g).fit_regularized(alpha=a_best, L1_wt=0.0)
    return a_best, np.asarray(r.params), np.array(cv)


# ====================================================================== main
def part_main():
    from joblib import Parallel, delayed
    from scipy.stats import chi2
    t_start = time.time()
    log(f'\n######## 段階46 --part main  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})  並列数 {N_JOBS}')
    log('\n==== 入力の作成と確認(step1 と同じ。段階39の day_table を import) ====')
    B = build_base()
    meta, y, g, NP = B['meta'], B['y'], B['g'], B['NP']
    dec = json.load(open(os.path.join(DATA, 'step1_decision.json'), encoding='utf-8'))
    S1 = pd.read_csv(os.path.join(OUT, 'stretch_check.csv'), encoding='utf-8-sig')
    assert np.array_equal(S1.field_id.values, meta.field_id.values)
    f3 = dec['F3']
    log(f'  手順1の決定: F3 = {f3}(層の中の ρ(longstretch1, G1) = {dec["rho_within_longstretch1_G1"]:.4f})')
    # ---- 手順2: 特徴量
    raw = pd.DataFrame({
        'NP_mag': -NP.mean(1),
        'RISE_mag': B['rise_mag'],
        f3: S1[f3].values.astype(float),
        'FirstMin_ac': B['c24']['CO_FirstMin_ac'].values.astype(float),
        'NP_mag_early': -NP[:, EARLY[0] - 1:EARLY[1]].mean(1),
        'NP_mag_late': -NP[:, LATE[0] - 1:LATE[1]].mean(1),
        'n_events': B['n_events'],
        'G2': S1.G2.values.astype(float)})
    other = 'longstretch1' if f3 == 'G1' else 'G1'
    raw[other] = S1[other].values.astype(float)
    FMAP = {'F1': 'NP_mag', 'F2': 'RISE_mag', 'F3': f3, 'F4': 'FirstMin_ac'}
    N, G = len(meta), len(np.unique(g))
    C = pd.DataFrame({c: center(raw[c].values, g) for c in raw.columns})
    sdw = np.sqrt((C ** 2).sum(0) / (N - G))
    Z = C / sdw
    log('\n==== 手順2: 特徴量と前処理 ====')
    log(f'  層の中で中心化し、層の中の標準偏差(全層をまとめたもの、自由度 {N} − {G} = {N - G})で割った。全120件(ラベルを使わない)')
    log('  ' + '、'.join(f'{c} の層の中の SD {sdw[c]:.4g}' for c in raw.columns))
    feat = pd.concat([meta[['field_id', 'year', 'muniCd', 'muniyear', 'y']], raw.add_prefix('raw_'), Z.add_prefix('z_')], axis=1)
    feat.to_csv(os.path.join(OUT, 'features.csv'), index=False, encoding='utf-8-sig')
    ok_z = np.allclose(Z.groupby(g).mean().values, 0, atol=1e-10) and np.allclose((Z ** 2).sum(0) / (N - G), 1)
    log(f'  確認 標準化した特徴量の層ごとの平均が0、まとめた層の中の分散が1 {ok_z}')
    assert ok_z
    log('  記述(層ごとの平均を引く前、多収 / 低収の平均):')
    for c in raw.columns:
        log(f'    {c:13s} 多収 {raw[c][y == 1].mean():.4g} / 低収 {raw[c][y == 0].mean():.4g}')
    # 相関・VIF
    cols_corr = ['NP_mag', 'RISE_mag', f3, 'FirstMin_ac', 'NP_mag_early', 'NP_mag_late', 'n_events', 'G2', other]
    R = pd.DataFrame([[spearman(C[a], C[b]) for b in cols_corr] for a in cols_corr], index=cols_corr, columns=cols_corr)
    R.index.name = 'feature'
    R.to_csv(os.path.join(OUT, 'feature_corr_within.csv'), encoding='utf-8-sig')
    log('\n  [層の中で中心化した特徴量どうしの Spearman]')
    log(R.round(3).to_string())
    # 冗長性の規則
    drop, pairs = set(), []
    for a, b in combinations(['F1', 'F2', 'F3', 'F4'], 2):
        r = R.loc[FMAP[a], FMAP[b]]
        if abs(r) >= RHO_RULE:
            pairs.append((a, b, r))
            drop.add(b)
    main_keys = [k for k in ['F1', 'F2', 'F3', 'F4'] if k not in drop]
    MAIN = [FMAP[k] for k in main_keys]
    ALL4 = [FMAP[k] for k in ['F1', 'F2', 'F3', 'F4']]
    TIMING = [c for c in MAIN if c != 'NP_mag'] + ['NP_mag_early', 'NP_mag_late']
    log(f'\n  [冗長性の規則(D-026)] 層の中の |ρ| ≥ {RHO_RULE} の組: '
        + ('、'.join(f'{a}({FMAP[a]})~{b}({FMAP[b]}) {r:+.3f}' for a, b, r in pairs) if pairs else 'なし'))
    log(f'  → 主のモデルから外す: {sorted(drop) if drop else "なし"}。主のモデル = {MAIN}')
    if drop:
        log(f'  → 4個すべてのモデル {ALL4} は参考として同じ表を出す(D-026 の補い。判定には使わない、置換検定なし)')
    log(f'  時期を分けたモデル = {TIMING}(前半〜中盤と後半の層の中の ρ {R.loc["NP_mag_early", "NP_mag_late"]:+.3f}、規則は当てはめない)')

    def vif(cols):
        X = Z[cols].values
        out = []
        for j in range(len(cols)):
            o = np.delete(X, j, 1)
            A = np.c_[np.ones(N), o]
            beta = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
            res = X[:, j] - A @ beta
            r2 = 1 - (res ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
            out.append(1 / (1 - r2))
        return out
    vrows = []
    sets = {'4個すべて': ALL4, '主のモデル': MAIN, '時期を分けたモデル': TIMING}
    for nm, cols in sets.items():
        for c, v in zip(cols, vif(cols)):
            vrows.append({'set': nm, 'feature': c, 'vif': v})
    V = pd.DataFrame(vrows)
    V.to_csv(os.path.join(OUT, 'vif.csv'), index=False, encoding='utf-8-sig')
    log('\n  [VIF(層の中で標準化した特徴量)]')
    log(V.round(3).to_string(index=False))

    # ---- 手順3
    Zall = Z.values
    col = {c: i for i, c in enumerate(Z.columns)}
    L0 = l0_of(y, g)
    log('\n==== 手順3: 条件付きロジスティック回帰 ====')
    from statsmodels.discrete.conditional_models import ConditionalLogit
    ll_sm0 = ConditionalLogit(y, Zall[:, [col['NP_mag']]], groups=g).loglike(np.zeros(1))
    log(f'  ℓ(0) = −Σ log C(層の件数, 層の多収の数) = {L0:.6f}(statsmodels の β = 0 での値 {ll_sm0:.6f}、一致 '
        f'{np.isclose(L0, ll_sm0)})')
    assert np.isclose(L0, ll_sm0)
    fits = {}

    def fit(cols, yy=y):
        b, se, llf, conv, sc = clr_fit(yy, Zall[:, [col[c] for c in cols]], g)
        return {'cols': list(cols), 'b': b, 'se': se, 'llf': llf, 'conv': conv, 'score': sc}
    # 自作の対数尤度との一致
    fm = fit(MAIN)
    own = clogl(fm['b'], y, Zall[:, [col[c] for c in MAIN]], g)
    log(f'  確認 主のモデルの statsmodels の対数尤度 {fm["llf"]:.8f} と自作の条件付き対数尤度 {own:.8f} が一致 '
        f'{np.isclose(fm["llf"], own, atol=1e-8)}')
    assert np.isclose(fm['llf'], own, atol=1e-8)
    tests = []
    flags = []
    # 3-1 単独
    MARG = ['NP_mag', 'RISE_mag', f3, 'FirstMin_ac', 'NP_mag_early', 'NP_mag_late']
    mrows = []
    for c in MARG:
        f = fit([c])
        fits[('marg', c)] = f
        s, p = lr_p(f['llf'], L0, 1)
        b, se = f['b'][0], f['se'][0]
        mrows.append({'feature': c, 'desc': DESC[c], 'beta': b, 'se': se, 'or': np.exp(b), 'or_lo': np.exp(b - 1.96 * se),
                      'or_hi': np.exp(b + 1.96 * se), 'lr': s, 'p_lr': p, 'p_wald': float(chi2.sf((b / se) ** 2, 1)),
                      'r2_mcfadden': 1 - f['llf'] / L0, 'converged': f['conv'], 'max_abs_score': f['score']})
        tests.append({'family': '3-1 単独', 'model': '主', 'test': f'{c} vs なし', 'df': 1, 'stat': s, 'p': p})
        if unstable(f['b'], f['se'], f['conv']):
            flags.append(('単独', [c]))
    M = pd.DataFrame(mrows)
    M.to_csv(os.path.join(OUT, 'clr_marginal.csv'), index=False, encoding='utf-8-sig')
    log('\n  [3-1 単独の効果(層の中で1標準偏差あたりのオッズ比、Wald の95%区間、尤度比検定)]')
    log(M[['feature', 'or', 'or_lo', 'or_hi', 'lr', 'p_lr', 'p_wald', 'r2_mcfadden', 'converged']].round(4).to_string(index=False))

    # 3-2 調整後
    def adjusted(cols, tag):
        f = fit(cols)
        fits[('adj', tag)] = f
        if unstable(f['b'], f['se'], f['conv']):
            flags.append((tag, list(cols)))
        rows = []
        for j, c in enumerate(cols):
            red = fit([x for x in cols if x != c])
            s, p = lr_p(f['llf'], red['llf'], 1)
            b, se = f['b'][j], f['se'][j]
            rows.append({'model': tag, 'feature': c, 'beta': b, 'se': se, 'or': np.exp(b), 'or_lo': np.exp(b - 1.96 * se),
                         'or_hi': np.exp(b + 1.96 * se), 'lr_drop1': s, 'p_lr_drop1': p,
                         'p_wald': float(chi2.sf((b / se) ** 2, 1)), 'converged': f['conv']})
            tests.append({'family': '3-2 調整後(1つ抜き)', 'model': tag, 'test': f'{c} を抜く', 'df': 1, 'stat': s, 'p': p})
        sg, pg = lr_p(f['llf'], L0, len(cols))
        tests.append({'family': '3-2 全体', 'model': tag, 'test': f'{len(cols)}個 vs なし', 'df': len(cols), 'stat': sg, 'p': pg})
        return f, pd.DataFrame(rows), sg, pg
    fmain, Amain, sg, pg = adjusted(MAIN, '主')
    A = [Amain]
    gl = [{'model': '主', 'features': ' + '.join(MAIN), 'k': len(MAIN), 'llf': fmain['llf'], 'l0': L0,
           'r2_mcfadden': 1 - fmain['llf'] / L0, 'lr': sg, 'df': len(MAIN), 'p_lr_chi2': pg}]
    if drop:
        fref, Aref, sgr, pgr = adjusted(ALL4, '参考(4個すべて)')
        A.append(Aref)
        gl.append({'model': '参考(4個すべて)', 'features': ' + '.join(ALL4), 'k': 4, 'llf': fref['llf'], 'l0': L0,
                   'r2_mcfadden': 1 - fref['llf'] / L0, 'lr': sgr, 'df': 4, 'p_lr_chi2': pgr})
    A = pd.concat(A, ignore_index=True)
    A.to_csv(os.path.join(OUT, 'clr_adjusted.csv'), index=False, encoding='utf-8-sig')
    log('\n  [3-2 調整後の効果(1つ抜きの尤度比検定)]')
    log(A[['model', 'feature', 'or', 'or_lo', 'or_hi', 'lr_drop1', 'p_lr_drop1', 'p_wald', 'converged']].round(4).to_string(index=False))
    # 置換
    log(f'\n  [3-2 全体の尤度比の置換検定(層の中、{P_PERM} 回)]')
    from src.evaluation import permute_within
    Y43 = np.load(os.path.join(D43, 'perms.npy')).astype(int)
    ok_p = all(np.array_equal(Y43[i], permute_within(y, g, np.random.default_rng([0, i]))) for i in range(len(Y43)))
    log(f'  確認 置換 i = 0〜{len(Y43) - 1} が段階43の perms.npy と一致 {ok_p}')
    assert ok_p
    t0 = time.time()
    Zm = Zall[:, [col[c] for c in MAIN]]
    res = Parallel(n_jobs=N_JOBS, batch_size=50)(delayed(perm_task)(i, y, Zm, g) for i in range(P_PERM))
    lp = np.array([r[0] for r in res])
    cp = np.array([r[1] for r in res])
    null = np.maximum(2 * (lp - L0), 0)
    p_perm = (np.sum(null >= sg - 1e-12) + 1) / (P_PERM + 1)
    np.save(os.path.join(DATA, 'perm_null_lr.npy'), null)
    gl[0].update({'n_perm': P_PERM, 'p_perm': p_perm, 'null_q95': float(np.quantile(null, .95)),
                  'null_mean': float(null.mean()), 'n_perm_not_converged': int((~cp).sum())})
    tests.append({'family': '3-2 全体(置換)', 'model': '主', 'test': f'{len(MAIN)}個 vs なし、置換 {P_PERM} 回', 'df': len(MAIN),
                  'stat': sg, 'p': p_perm})
    GL = pd.DataFrame(gl)
    GL.to_csv(os.path.join(OUT, 'clr_global.csv'), index=False, encoding='utf-8-sig')
    log(f'  観測の尤度比 {sg:.3f}(χ²({len(MAIN)}) の p {pg:.4f})、置換の p {p_perm:.4f}、帰無の平均 {null.mean():.3f}(χ² なら '
        f'{len(MAIN)})、95%点 {np.quantile(null, .95):.3f}(χ² なら {chi2.ppf(.95, len(MAIN)):.3f})、収束しなかった置換 '
        f'{int((~cp).sum())} 回  [{time.time() - t0:.0f} 秒]')
    log(GL.round(4).to_string(index=False))

    # 3-3 2×2
    def two_by_two(Aset, tag):
        rows = []
        for _, r in Aset.iterrows():
            mr = M[M.feature == r.feature].iloc[0]
            sm, sa = mr.p_lr < 0.05, r.p_lr_drop1 < 0.05
            cat = {(True, True): '固有の情報を持つ', (True, False): 'ほかの特徴量と情報が重なっている',
                   (False, True): '抑制効果(suppression)の可能性', (False, False): 'この件数では効果を確かめられない'}[(sm, sa)]
            ov = not (r.or_lo > mr.or_hi or mr.or_lo > r.or_hi)
            rows.append({'model': tag, 'feature': r.feature, 'or_marg': mr['or'], 'or_marg_lo': mr.or_lo, 'or_marg_hi': mr.or_hi,
                         'p_marg': mr.p_lr, 'or_adj': r['or'], 'or_adj_lo': r.or_lo, 'or_adj_hi': r.or_hi, 'p_adj': r.p_lr_drop1,
                         'marg_sig': sm, 'adj_sig': sa, 'category': cat, 'or_ratio_adj_over_marg': r['or'] / mr['or'],
                         'logor_ratio_adj_over_marg': r.beta / mr.beta, 'ci_overlap': ov,
                         'same_direction': bool(np.sign(r.beta) == np.sign(mr.beta))})
        return pd.DataFrame(rows)
    T22 = [two_by_two(Amain, '主')]
    if drop:
        T22.append(two_by_two(A[A.model != '主'], '参考(4個すべて)'))
    T22 = pd.concat(T22, ignore_index=True)
    T22.to_csv(os.path.join(OUT, 'clr_2x2.csv'), index=False, encoding='utf-8-sig')
    log('\n  [3-3 単独 × 調整後の表]')
    log(T22[['model', 'feature', 'or_marg', 'p_marg', 'or_adj', 'p_adj', 'category', 'or_ratio_adj_over_marg', 'ci_overlap',
             'same_direction']].round(4).to_string(index=False))

    # 3-4 時期
    ft = fit(TIMING)
    fits[('adj', 'timing')] = ft
    if unstable(ft['b'], ft['se'], ft['conv']):
        flags.append(('時期', TIMING))
    trows = []
    for j, c in enumerate(TIMING):
        red = fit([x for x in TIMING if x != c])
        s, p = lr_p(ft['llf'], red['llf'], 1)
        b, se = ft['b'][j], ft['se'][j]
        mr = M[M.feature == c]
        trows.append({'feature': c, 'beta': b, 'se': se, 'or': np.exp(b), 'or_lo': np.exp(b - 1.96 * se),
                      'or_hi': np.exp(b + 1.96 * se), 'lr_drop1': s, 'p_lr_drop1': p, 'converged': ft['conv'],
                      'or_marg': float(mr['or'].iloc[0]) if len(mr) else np.nan,
                      'p_marg': float(mr.p_lr.iloc[0]) if len(mr) else np.nan})
        if c in ('NP_mag_early', 'NP_mag_late'):
            tests.append({'family': '3-4 時期(1つ抜き)', 'model': '時期', 'test': f'{c} を抜く', 'df': 1, 'stat': s, 'p': p})
    TM = pd.DataFrame(trows)
    sgt, pgt = lr_p(ft['llf'], L0, len(TIMING))
    TM.attrs['global'] = (sgt, pgt)
    TM.to_csv(os.path.join(OUT, 'clr_timing.csv'), index=False, encoding='utf-8-sig')
    log(f'\n  [3-4 時期を分けたモデル {TIMING}](全体の尤度比 {sgt:.3f}、χ² の p {pgt:.4f}。記述のみで検定の数に入れない)')
    log(TM.round(4).to_string(index=False))
    e = TM[TM.feature == 'NP_mag_early'].iloc[0]
    la = TM[TM.feature == 'NP_mag_late'].iloc[0]
    log(f'  後半のオッズ比 {la["or"]:.3f} [{la.or_lo:.3f}, {la.or_hi:.3f}]、前半〜中盤 {e["or"]:.3f} [{e.or_lo:.3f}, {e.or_hi:.3f}]')

    # 3-5 安定性
    log('\n  [3-5 推定の安定性]')
    ridge_rows = []
    if flags:
        log(f'  不安定なモデル(収束しない・標準誤差 > {SE_MAX}・|係数| > {SE_MAX}): {flags} → ridge を併記')
        seen = set()
        for tag, cols in flags:
            key = tuple(cols)
            if key in seen:
                continue
            seen.add(key)
            a_best, pr, cv = ridge_loso(y, Zall[:, [col[c] for c in cols]], g)
            f = fit(cols)
            for j, c in enumerate(cols):
                ridge_rows.append({'model': tag, 'feature': c, 'alpha': a_best, 'beta_ridge': pr[j], 'or_ridge': np.exp(pr[j]),
                                   'beta_mle': f['b'][j], 'or_mle': np.exp(f['b'][j]), 'se_mle': f['se'][j]})
            log(f'    {tag} {cols}: alpha = {a_best:.4g}(交差検証の条件付き対数尤度 {cv.max():.3f})')
        pd.DataFrame(ridge_rows).to_csv(os.path.join(OUT, 'clr_ridge.csv'), index=False, encoding='utf-8-sig')
    else:
        log(f'  すべてのモデルが収束し、標準誤差 ≤ {SE_MAX}・|係数| ≤ {SE_MAX} → ridge は出さない(D-026)')
    allfits = [f for f in fits.values()]
    log(f'  収束: 当てはめたモデル {len(allfits)} 個のうち収束 {sum(f["conv"] for f in allfits)} 個。標準誤差の最大 '
        f'{max(f["se"].max() for f in allfits):.3f}、|係数| の最大 {max(np.abs(f["b"]).max() for f in allfits):.3f}')

    # ブートストラップ(主のオッズ比と優越分析)
    log(f'\n  [3-5・3-6 層のクラスターブートストラップ({B_BOOT} 回、default_rng([46, b]))]')
    t0 = time.time()
    Zs = {'main': (Zall[:, [col[c] for c in MAIN]], all_subsets(range(len(MAIN))))}
    if drop:
        Zs['all4'] = (Zall[:, [col[c] for c in ALL4]], all_subsets(range(4)))
    BR = Parallel(n_jobs=N_JOBS, batch_size=10)(delayed(boot_task)(b, y, Zs, g, None) for b in range(B_BOOT))
    log(f'  [{time.time() - t0:.0f} 秒]')
    brows, drows = [], []
    for key, cols, tag in [('main', MAIN, '主')] + ([('all4', ALL4, '参考(4個すべて)')] if drop else []):
        subs = all_subsets(range(len(cols)))
        full = tuple(range(len(cols)))
        # 点推定
        r2 = {s: 1 - fit([cols[i] for i in s])['llf'] / L0 for s in subs}
        gen, cond = dominance(r2)
        # ブートストラップ
        Bb = np.array([br[key][full][2] for br in BR])
        conv_full = np.array([br[key][full][1] for br in BR])
        conv_all = np.array([all(br[key][s][1] for s in subs) for br in BR])
        gens = []
        for br in BR:
            r2b = {s: 1 - br[key][s][0] / br['l0'] for s in subs}
            gens.append(dominance(r2b)[0])
        fm2 = fits[('adj', tag)] if ('adj', tag) in fits else fit(cols)
        for j, c in enumerate(cols):
            q = np.quantile(Bb[:, j], [.025, .975])
            brows.append({'model': tag, 'feature': c, 'or': np.exp(fm2['b'][j]),
                          'or_wald_lo': np.exp(fm2['b'][j] - 1.96 * fm2['se'][j]),
                          'or_wald_hi': np.exp(fm2['b'][j] + 1.96 * fm2['se'][j]),
                          'or_boot_lo': np.exp(q[0]), 'or_boot_hi': np.exp(q[1]), 'or_boot_median': np.exp(np.median(Bb[:, j])),
                          'frac_boot_beta_pos': float((Bb[:, j] > 0).mean()), 'n_boot': B_BOOT,
                          'n_boot_not_converged': int((~conv_full).sum()), 'max_abs_beta_boot': float(np.abs(Bb[:, j]).max())})
            gq = np.quantile([d[j] for d in gens], [.025, .975])
            drows.append({'model': tag, 'feature': c, 'general_dominance': gen[j],
                          'share_of_r2': gen[j] / r2[full] if r2[full] > 0 else np.nan,
                          'boot_lo': gq[0], 'boot_hi': gq[1], 'r2_full': r2[full],
                          **{f'cond_size{k}': v for k, v in enumerate(cond[j])},
                          'r2_alone': r2[(j,)], 'n_boot_any_not_converged': int((~conv_all).sum())})
    BT = pd.DataFrame(brows)
    BT.to_csv(os.path.join(OUT, 'clr_bootstrap.csv'), index=False, encoding='utf-8-sig')
    DM = pd.DataFrame(drows)
    DM.to_csv(os.path.join(OUT, 'dominance.csv'), index=False, encoding='utf-8-sig')
    log('  [オッズ比の区間: Wald とブートストラップ]')
    log(BT[['model', 'feature', 'or', 'or_wald_lo', 'or_wald_hi', 'or_boot_lo', 'or_boot_hi', 'frac_boot_beta_pos',
            'n_boot_not_converged']].round(4).to_string(index=False))
    log('  [3-6 優越分析(McFadden の擬似 R²、一般優越)]')
    log(DM.round(4).to_string(index=False))

    # ---- 手順4 OLS
    log('\n==== 手順4: 感度分析(層の中で標準化した収量、層の固定効果つきの OLS) ====')
    import statsmodels.api as sm
    lab = pd.read_csv(LABELED, encoding='utf-8-sig')
    yy = meta[['field_id', 'year']].merge(lab[['field_id', 'year', 'yield']], how='left', validate='one_to_one')['yield'].values
    assert np.isfinite(yy).all()
    gs = pd.Series(yy).groupby(g)
    nn = gs.transform('size').values
    zy = (yy - gs.transform('mean').values) / gs.transform('std').values
    keep = nn >= 2
    log(f'  収量は field_year_labeled.csv の yield(120件すべてあり)。1件だけの層を除いた {int(keep.sum())} 件')
    D = pd.get_dummies(pd.Series(g[keep]), drop_first=True).astype(float).values
    orows = []
    for tag, cols in [('主', MAIN)] + ([('参考(4個すべて)', ALL4)] if drop else []) + [('時期', TIMING)]:
        X = np.c_[np.ones(keep.sum()), D, Z.loc[keep, cols].values]
        r = sm.OLS(zy[keep], X).fit()
        k0 = 1 + D.shape[1]
        for j, c in enumerate(cols):
            Xr = np.delete(X, k0 + j, 1)
            rr = sm.OLS(zy[keep], Xr).fit()
            pr2 = (rr.ssr - r.ssr) / rr.ssr
            clr_b = A[(A.model == tag) & (A.feature == c)].beta if tag != '時期' else TM[TM.feature == c].beta
            cb = float(clr_b.iloc[0])
            orows.append({'model': tag, 'feature': c, 'coef': r.params[k0 + j], 'se': r.bse[k0 + j], 't': r.tvalues[k0 + j],
                          'p': r.pvalues[k0 + j], 'partial_r2': pr2, 'clr_beta': cb,
                          'same_sign_as_clr': bool(np.sign(cb) == np.sign(r.params[k0 + j])), 'n': int(keep.sum()),
                          'r2_model': r.rsquared})
    OL = pd.DataFrame(orows)
    OL.to_csv(os.path.join(OUT, 'ols_sensitivity.csv'), index=False, encoding='utf-8-sig')
    log(OL.round(4).to_string(index=False))
    log('  (層の中で標準化した収量なので、層の固定効果はほぼ0になる。係数は「特徴量が層の中で1標準偏差大きいと、収量の z が何だけ違うか」)')

    # ---- 検定の数
    TS = pd.DataFrame(tests)
    TS.to_csv(os.path.join(OUT, 'tests.csv'), index=False, encoding='utf-8-sig')
    main_t = TS[TS.model != '参考(4個すべて)']
    ref_t = TS[TS.model == '参考(4個すべて)']
    log(f'\n[検定の数] 主(単独・調整後・全体・置換・時期): {len(main_t)} 個、そのうち補正前の p < 0.05 は {int((main_t.p < .05).sum())} 個。'
        f'参考のモデル: {len(ref_t)} 個、そのうち {int((ref_t.p < .05).sum())} 個')
    log(TS.round(4).to_string(index=False))

    # ---- 読み方
    log('\n[読み方(D-026)]')
    for tag in T22.model.unique():
        for _, r in T22[T22.model == tag].iterrows():
            log(f'  {tag} {r.feature}: 単独 OR {r.or_marg:.3f}(p {r.p_marg:.3f})→ 調整後 {r.or_adj:.3f}(p {r.p_adj:.3f}) → {r.category}'
                f'(OR の比 {r.or_ratio_adj_over_marg:.3f}、区間の重なり {r.ci_overlap})')
    tm = T22[T22.model == '主']
    st_feats = [c for c in [f3, 'FirstMin_ac'] if c in MAIN]
    remain = [c for c in st_feats if bool(tm[tm.feature == c].adj_sig.iloc[0])]
    if remain:
        log(f'  F3・F4 のうち調整後も残ったもの {remain} → 「減少の大きさ・上昇量とは別に、減少の時間的な構造(現れない期間の長さ、繰り返し方)が'
            f'収量と関連する」')
    else:
        log('  F3・F4 は調整後に p < 0.05 で残らなかった(時間的な構造の独自の関連は、この件数では確かめられない)')
    ref = T22[T22.model == '参考(4個すべて)'] if drop else tm
    if 'RISE_mag' in ref.feature.values:
        r1 = ref[ref.feature == 'NP_mag'].iloc[0]
        r2_ = ref[ref.feature == 'RISE_mag'].iloc[0]
        log(f'  F1・F2({"参考のモデル" if drop else "主のモデル"}): NP_mag 単独 {r1.or_marg:.3f} → 調整後 {r1.or_adj:.3f}(p {r1.p_adj:.3f})、'
            f'RISE_mag 単独 {r2_.or_marg:.3f} → 調整後 {r2_.or_adj:.3f}(p {r2_.p_adj:.3f})')
    log(f'  全体の検定: χ² の p {pg:.4f}、置換の p {p_perm:.4f}'
        + (' → この件数では検出できなかった(オッズ比と区間は記述する)' if p_perm >= .05 else ' → p < 0.05'))
    log(f'  時期: 後半 OR {la["or"]:.3f}、前半〜中盤 OR {e["or"]:.3f} → '
        + ('後半の方が大きい向き(段階40〜42と同じ向き。差の検定はしない)' if la['or'] > e['or'] else '後半の方が大きい向きではない'))
    om = OL[OL.model == '主']
    log('  手順4: ' + '、'.join(f'{r.feature} {"同じ向き" if r.same_sign_as_clr else "逆の向き"}' for _, r in om.iterrows()))

    # ---- 図
    plot_all(M, A, TM, DM, R, MAIN, drop, f3)
    log(f'\n--part main の時間 {time.time() - t_start:.0f} 秒')


# ====================================================================== 図
def plot_all(M, A, TM, DM, R, MAIN, drop, f3):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    # フォレストプロット
    feats = ['NP_mag', 'RISE_mag', f3, 'FirstMin_ac']
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    series = [('単独', M.set_index('feature'), C_MARG, 'p_lr', -0.22)]
    series.append(('調整後(主のモデル)', A[A.model == '主'].set_index('feature'), C_ADJ, 'p_lr_drop1', 0.0))
    if drop:
        series.append(('調整後(参考: 4個すべて)', A[A.model != '主'].set_index('feature'), C_REF, 'p_lr_drop1', 0.22))
    for nm, d, c, pc, off in series:
        for i, f in enumerate(feats):
            if f not in d.index:
                continue
            r = d.loc[f]
            yv = len(feats) - 1 - i + off
            ax.plot([r.or_lo, r.or_hi], [yv, yv], color=c, lw=2)
            ax.plot(r['or'], yv, 'o', color=c, ms=7, mfc=c if r[pc] < 0.05 else 'white', mew=2, label=nm)
            ax.text(r.or_hi * 1.03, yv, f'{r["or"]:.2f} (p {r[pc]:.3f})', va='center', fontsize=8, color=c)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale('log')
    ax.set_yticks(range(len(feats)))
    SHORT = {'NP_mag': '減少の大きさ', 'RISE_mag': '雨での上昇量', 'longstretch1': '平均より上が続く最長の日数',
             'G1': 'NP = 0 が続く最長の日数', 'FirstMin_ac': '自己相関の最初の極小'}
    ax.set_yticklabels([f'{f}\n{SHORT[f]}' for f in feats[::-1]], fontsize=8.5)
    ax.set_xlabel('オッズ比(層の中で1標準偏差あたり、対数軸、線 = Wald の95%区間、塗り = p < 0.05)')
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title('段階46: 条件付きロジスティック回帰の単独と調整後のオッズ比(主ラベル120件、層 = 市町村×年)', loc='left', fontsize=10.5,
                 color=INK)
    ax.grid(axis='x', color='#e5e3dd')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_forest.png'), dpi=150)
    plt.close(fig)
    # 時期
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (f, nm) in enumerate([('NP_mag_early', '前半〜中盤(1〜34日)'), ('NP_mag_late', '後半(35〜59日)')]):
        r = TM[TM.feature == f].iloc[0]
        mr = M[M.feature == f].iloc[0]
        ax.plot([mr.or_lo, mr.or_hi], [1 - i + 0.12] * 2, color=C_MARG, lw=2)
        ax.plot(mr['or'], 1 - i + 0.12, 'o', color=C_MARG, mfc=C_MARG if mr.p_lr < .05 else 'white', mew=2,
                label='単独' if i == 0 else None)
        ax.plot([r.or_lo, r.or_hi], [1 - i - 0.12] * 2, color=C_ADJ, lw=2)
        ax.plot(r['or'], 1 - i - 0.12, 'o', color=C_ADJ, mfc=C_ADJ if r.p_lr_drop1 < .05 else 'white', mew=2,
                label='時期を分けたモデルの中' if i == 0 else None)
        ax.text(max(r.or_hi, mr.or_hi) * 1.03, 1 - i, f'単独 {mr["or"]:.2f}(p {mr.p_lr:.3f})\nモデル内 {r["or"]:.2f}(p {r.p_lr_drop1:.3f})',
                va='center', fontsize=8)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale('log')
    ax.set_yticks([1, 0])
    ax.set_yticklabels(['前半〜中盤 NP_mag\n(1〜34日)', '後半 NP_mag\n(35〜59日)'])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel('オッズ比(層の中で1標準偏差あたり、対数軸)')
    ax.legend(frameon=False, fontsize=8.5, loc='upper left')
    ax.set_title('段階46: 減少の大きさを時期で分けたモデル(差の検定はしない)', loc='left', fontsize=10.5, color=INK)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_timing.png'), dpi=150)
    plt.close(fig)
    # 優越分析
    tags = DM.model.unique()
    fig, axs = plt.subplots(1, len(tags), figsize=(5.5 * len(tags), 3.6), squeeze=False)
    for ax, tag in zip(axs[0], tags):
        d = DM[DM.model == tag]
        x = np.arange(len(d))
        ax.bar(x, d.general_dominance, color=C_ADJ if tag == '主' else C_REF, width=0.6)
        ax.errorbar(x, d.general_dominance, yerr=[d.general_dominance - d.boot_lo, d.boot_hi - d.general_dominance], fmt='none',
                    ecolor=INK, capsize=3, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(d.feature, fontsize=8.5)
        ax.set_ylabel('一般優越(擬似 R² への平均の寄与)')
        ax.set_title(f'{tag}: 擬似 R² = {d.r2_full.iloc[0]:.3f}(線 = ブートストラップの95%区間)', loc='left', fontsize=9.5, color=INK)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    fig.suptitle('段階46: 優越分析(McFadden 型の擬似 R²、条件付き尤度)', x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_dominance.png'), dpi=150)
    plt.close(fig)
    # 相関
    fig, ax = plt.subplots(figsize=(7.5, 6.3))
    im = ax.imshow(R.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(R)))
    ax.set_xticklabels(R.columns, rotation=45, ha='right', fontsize=8.5)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels(R.index, fontsize=8.5)
    for i in range(len(R)):
        for j in range(len(R)):
            v = R.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5, color='white' if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label='Spearman')
    ax.set_title('段階46: 層の中で中心化した特徴量どうしの相関(ラベルは使わない)', loc='left', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_corr.png'), dpi=150)
    plt.close(fig)


def part_fig():
    """保存した CSV から図だけを描き直す(計算はしない)。"""
    rd = lambda n: pd.read_csv(os.path.join(OUT, n), encoding='utf-8-sig')  # noqa: E731
    M, A, TM, DM = rd('clr_marginal.csv'), rd('clr_adjusted.csv'), rd('clr_timing.csv'), rd('dominance.csv')
    R = rd('feature_corr_within.csv').set_index('feature')
    f3 = json.load(open(os.path.join(DATA, 'step1_decision.json'), encoding='utf-8'))['F3']
    MAIN = A[A.model == '主'].feature.tolist()
    drop = set(A.feature) - set(MAIN)
    plot_all(M, A, TM, DM, R, MAIN, drop, f3)
    log(f'\n######## 段階46 --part fig  {time.strftime("%Y-%m-%d %H:%M:%S")}: 保存した CSV から図を描き直した(フォレストプロットの凡例と軸の名前の位置だけを直した)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['c22', 'step1', 'main', 'fig'])
    a = ap.parse_args()
    {'c22': part_c22, 'step1': part_step1, 'main': part_main, 'fig': part_fig}[a.part]()


if __name__ == '__main__':
    main()
