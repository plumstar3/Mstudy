"""
段階47: 主ラベルに使っていない圃場での確認(EXP-056、D-027)。

主ラベル label_muniyear_median の120件に含まれず、label_muniyear_median_min2 にだけラベルがある圃場(2〜3圃場の小さな集団)で、
  H1: longstretch1 の単独の CLR で OR < 1
  H2: FirstMin_ac の単独の CLR で OR > 1
  H3: 主の120件全体で学習した MiniRocket(NP)のスコアで、確認用の圃場の全体 AUC > 0.5
を、方向と検定を事前に固定して確かめる(片側、置換の p < 0.05)。設定と読み方は docs/decisions.md の D-027。
確認用の圃場のラベルは、D-027 を記録するまで読まない(--part build・c22・power はラベルの値を使わない)。

実行(リポジトリのルートから):
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage47\\run_stage47.py --part build   (手順1: 確認用の圃場と入力、ラベルの有無だけを使う)
  rocket\\venv_aeon\\Scripts\\python   rocket\\analysis\\stage47\\run_stage47.py --part c22     (catch24、ラベルを使わない)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage47\\run_stage47.py --part power   (手順2: 検出力、ラベルを使わない)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage47\\run_stage47.py --part main    (手順4: D-027 の記録の後にラベルを読む)
出力: rocket/outputs/stage47/、受け渡しのデータは rocket/data/processed/stage47/
"""
import os

for _v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_v, '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, ROCKET_DIR)
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage47')
DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage47')
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
O46 = os.path.join(ROCKET_DIR, 'outputs', 'stage46')
O45RUNS = os.path.join(ROCKET_DIR, 'outputs', 'stage45', 'runs')
TS = os.path.join(ROCKET_DIR, 'data', 'processed', 'soilmoisture_timeseries_fixed.csv')
LAB = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

MAIN_LABEL = 'label_muniyear_median'
HOLD_LABEL = 'label_muniyear_median_min2'
T_LEN = 60
MIN_N = 40
P_PERM = 10000
N_SIM = 2000
P_PERM_SIM = 2000
OR_H1 = 0.60      # 段階46の単独の OR(longstretch1)
OR_H2 = 1.56      # 段階46の単独の OR(FirstMin_ac)
SEEDS = list(range(10))
N_JOBS = 16
FEATS = {'longstretch1': 'SB_BinaryStats_mean_longstretch1', 'FirstMin_ac': 'CO_FirstMin_ac'}
INK = '#28251f'
C_HI, C_LO, C46, CHO = '#2a78d6', '#eb6834', '#7a7770', '#2a78d6'


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def s38mod():
    for d in ['stage38', 'stage29', 'stage27', 'stage13', 'stage6']:
        p = os.path.join(ROCKET_DIR, 'analysis', d)
        if p not in sys.path:
            sys.path.insert(0, p)
    import run_stage38 as s38
    return s38


# ====================================================================== 入力(段階36の窓・段階38の theta_ext・段階29の components)
def windows(cases, log_excl=None):
    """段階36の build_inputs と同じ切り出し(収穫日より後を使わない、開花日から60日、θ(−1) は開花日の前日)。
    段階36の関数は stage36 のデータに書き出すので呼ばず、同じ処理を書いて主の120件で一致を確かめる。"""
    ts = pd.read_csv(TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515].copy()
    ts['date'] = pd.to_datetime(ts.date)
    tsh = ts.merge(cases[['field_id', 'year', 'harvest_date']], on=['field_id', 'year'])
    tsh = tsh[tsh.date <= tsh.harvest_date]
    series = {k: g.set_index('date').VWC for k, g in tsh.groupby(['field_id', 'year'])}
    TH, keep, excl = [], [], []
    for i, r in cases.iterrows():
        s = series.get((r.field_id, r.year))
        if s is None:
            excl.append((r.field_id, r.year, '系列なし'))
            continue
        w = s.reindex(pd.date_range(r.flower_date, periods=T_LEN))
        if w.isna().any():
            excl.append((r.field_id, r.year, f'窓の中に観測の無い日 {int(w.isna().sum())}'))
            continue
        prev = s.get(r.flower_date - pd.Timedelta(days=1), np.nan)
        TH.append(np.concatenate([[prev], w.to_numpy(float)]))
        keep.append(i)
    return np.array(TH), cases.loc[keep].reset_index(drop=True), excl


def make_inputs(TH, meta, s38):
    th, ok = s38.theta_ext(TH, meta)
    assert ok
    X = th[:, 3:][:, None, :]
    pre = th[:, 1:4] - th[:, 0:3]
    comps, rain, post = s38.s29.components(X, pre, s38.K)
    D = np.diff(th[:, 3:], axis=1)
    return {'NP': comps['N_post'][:, 0, :], 'D': D, 'N': np.minimum(D, 0.0)}


def read_lab():
    lab = pd.read_csv(LAB, encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ['flower_date', 'harvest_date']:
        lab[c] = pd.to_datetime(lab[c])
    lab['muniyear'] = lab.muniCd + '_' + lab.year.astype(str)
    return lab


def part_build():
    log(f'\n######## 段階47 --part build  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    log('  import する関数: 段階38の theta_ext・K・s29_runs(段階38経由で段階29の components)、段階6の pipeline・RidgeNTrain'
        '(MiniRocket)、段階45の c22_transform(catch24、venv_aeon)、src.evaluation の permute_within。窓の切り出しは段階36の'
        ' build_inputs と同じ処理(段階36の関数は stage36 のデータに書き出すので呼ばない)を書き、主の120件で一致を確かめる')
    s38 = s38mod()
    lab = read_lab()
    # ---- 主の120件で作り方の一致を確かめる
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    c120 = m43[['field_id', 'year']].merge(lab[['field_id', 'year', 'flower_date', 'harvest_date', 'muniCd']], how='left')
    TH, mk, ex = windows(c120)
    ok_n = len(mk) == 120 and np.array_equal(mk.field_id.values, m43.field_id.values)
    I = make_inputs(TH, mk, s38)
    oks = {k: np.array_equal(I[k], np.load(os.path.join(D43, f'X_{k}.npy'))) for k in ['NP', 'D', 'N']}
    log(f'  確認 主の120件に同じ作り方を当てはめると、120件すべて窓がそろい {ok_n}、段階43の入力と完全一致 {oks}')
    assert ok_n and all(oks.values())
    # ---- 確認用の圃場(ラベルの有無だけを使う)
    has_hold = lab[HOLD_LABEL].notna()
    has_main = lab[MAIN_LABEL].notna()
    cand = lab[has_hold & ~has_main][['field_id', 'year', 'muniCd', 'muniyear', 'flower_date', 'harvest_date', 'flower_source']].copy()
    gsize = lab.groupby('muniyear').size()
    cand['group_size_all'] = cand.muniyear.map(gsize).values
    log('\n==== 手順1: 確認用の圃場(ラベルの値は見ない。ラベルがあるかどうかだけを使う) ====')
    log(f'  候補({HOLD_LABEL} あり・{MAIN_LABEL} なし): {len(cand)} 件・{cand.muniyear.nunique()} 層。304件全体での層の大きさ: '
        f'{cand.groupby("muniyear").group_size_all.first().value_counts().sort_index().to_dict()}')
    TH, hm, ex = windows(cand.reset_index(drop=True))
    log(f'  開花起点の60日がそろう: {len(hm)} 件(外した {len(ex)} 件: '
        f'{pd.Series([e[2].split(" ")[0] for e in ex]).value_counts().to_dict() if ex else {}})')
    in120 = set(zip(m43.field_id, m43.year))
    assert not any((a, b) in in120 for a, b in zip(hm.field_id, hm.year))
    st = hm.groupby('muniyear').size()
    hm['n_in_stratum'] = hm.muniyear.map(st).values
    hm['informative'] = hm.n_in_stratum == 2      # min2 の付け方では、2件残る層は多収1・低収1(ラベルを読んだ後に確かめる)
    log(f'  確認用の圃場 {len(hm)} 件・層 {len(st)} 個。層に残った件数の内訳(件数: 層の数) {st.value_counts().sort_index().to_dict()}、'
        f'304件全体での層の大きさ(2圃場・3圃場)の内訳(層の数) {hm.groupby("muniyear").group_size_all.first().value_counts().sort_index().to_dict()}')
    log(f'  年ごとの件数 {hm.year.value_counts().sort_index().to_dict()}、層の数 {hm.groupby("year").muniyear.nunique().to_dict()}、'
        f'開花日 実測 / 予測 {hm.flower_source.value_counts().to_dict()}')
    log(f'  {HOLD_LABEL} の付け方(2圃場は1位と2位、3圃場は中央の1件が空欄)では、ラベル付きの圃場は層ごとに最大2件で、2件残る層は'
        f'必ず多収1・低収1。→ 両クラスが残る層の見込み {int((st == 2).sum())} 個・{int(hm.informative.sum())} 件'
        f'(ラベルを読んだ後に確かめる)、1件だけの層 {int((st == 1).sum())} 個(CLR・ペアの比較から除き、MiniRocket の全体 AUC には含める)')
    mu120 = set(m43.muniCd)
    mo = sorted(set(hm.muniCd) & mu120)
    log(f'  主の120件と市町村が重なる: 確認用の {hm.muniCd.nunique()} 市町村のうち {len(mo)} 市町村(層は年が違えば別)。'
        f'同じ市町村×年の層は重ならない: {len(set(hm.muniyear) & set(m43.muniyear)) == 0}')
    hm['muni_in_main120'] = hm.muniCd.isin(mu120)
    if len(hm) < MIN_N:
        log(f'  確認用の圃場が {MIN_N} 件未満なので、手順3以降を行わずに止める(指示書)')
    I = make_inputs(TH, hm, s38)
    for k, v in I.items():
        np.save(os.path.join(DATA, f'X_{k}_holdout.npy'), v)
        assert np.isfinite(v).all()
    out = hm[['field_id', 'year', 'muniCd', 'muniyear', 'flower_date', 'flower_source', 'group_size_all', 'n_in_stratum',
              'informative', 'muni_in_main120']]
    out.to_csv(os.path.join(OUT, 'holdout_set.csv'), index=False, encoding='utf-8-sig')
    out.to_csv(os.path.join(DATA, 'holdout_meta.csv'), index=False, encoding='utf-8-sig')
    summ = [{'item': '候補(ラベルあり・主ラベルなし)', 'value': len(cand)}, {'item': '60日がそろう(確認用)', 'value': len(hm)},
            {'item': '層の数', 'value': len(st)}, {'item': '2件残る層(両クラスの見込み)', 'value': int((st == 2).sum())},
            {'item': '1件だけの層', 'value': int((st == 1).sum())},
            {'item': '全体で2圃場の層', 'value': int((hm.groupby('muniyear').group_size_all.first() == 2).sum())},
            {'item': '全体で3圃場の層', 'value': int((hm.groupby('muniyear').group_size_all.first() == 3).sum())},
            {'item': '主の120件と重なる市町村', 'value': len(mo)}, {'item': '確認用の市町村', 'value': hm.muniCd.nunique()}]
    summ += [{'item': f'{y}年の件数', 'value': int(n)} for y, n in hm.year.value_counts().sort_index().items()]
    pd.DataFrame(summ).to_csv(os.path.join(OUT, 'holdout_summary.csv'), index=False, encoding='utf-8-sig')
    log(f'  書き出し: data/processed/stage47/X_{{NP,D,N}}_holdout.npy({len(hm)} 件 × 59)、holdout_meta.csv(ラベルの列なし)')


# ====================================================================== catch24(venv_aeon)
def part_c22():
    log(f'\n######## 段階47 --part c22  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage43'))
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage45'))
    import run_stage45 as s45
    names = s45.c22_names()
    X = np.ascontiguousarray(np.load(os.path.join(DATA, 'X_NP_holdout.npy'))[:, None, :])
    hm = pd.read_csv(os.path.join(DATA, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ydum = np.arange(len(X)) % 2             # 変換はラベルを使わない。Catch22Classifier の fit に渡すだけのダミー(確認用のラベルは使わない)
    F = s45.c22_transform(X, ydum)
    # 確認: 主の120件でダミーのラベルでも段階45の保存値と同じ(変換がラベルによらない)
    X120 = np.ascontiguousarray(np.load(os.path.join(D43, 'X_NP.npy'))[:, None, :])
    F120 = s45.c22_transform(X120, np.arange(120) % 2)
    ok = np.array_equal(F120, np.load(os.path.join(O45RUNS, 'a_features.npz'))['F'])
    log(f'  確認 主の120件で、ダミーのラベルで計算した catch24 が段階45の保存値と完全一致(変換はラベルによらない) {ok}')
    assert ok
    df = pd.DataFrame(F, columns=names)
    df.insert(0, 'year', hm.year.values)
    df.insert(0, 'field_id', hm.field_id.values)
    df.to_csv(os.path.join(DATA, 'catch24_holdout.csv'), index=False, encoding='utf-8-sig')
    log(f'  書き出し: data/processed/stage47/catch24_holdout.csv({len(df)} 件、ダミーのラベルで計算)')


# ====================================================================== 特徴量と道具
def stage46_sd():
    """段階46の120件で求めた層の中の標準偏差(features.csv から計算し直し、run_log の値と比べる)。"""
    f = pd.read_csv(os.path.join(O46, 'features.csv'), encoding='utf-8-sig')
    g = f.muniyear.values
    out = {}
    for c in ['NP_mag', 'longstretch1', 'FirstMin_ac']:
        v = f[f'raw_{c}'].values
        cc = v - pd.Series(v).groupby(g).transform('mean').values
        out[c] = float(np.sqrt((cc ** 2).sum() / (len(f) - len(np.unique(g)))))
        assert np.allclose(cc / out[c], f[f'z_{c}'].values)
    return out


def holdout_features():
    hm = pd.read_csv(os.path.join(DATA, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    c24 = pd.read_csv(os.path.join(DATA, 'catch24_holdout.csv'), encoding='utf-8-sig')
    assert np.array_equal(c24.field_id.values, hm.field_id.values) and np.array_equal(c24.year.values, hm.year.values)
    NP = np.load(os.path.join(DATA, 'X_NP_holdout.npy'))
    raw = pd.DataFrame({'NP_mag': -NP.mean(1), 'longstretch1': c24[FEATS['longstretch1']].values.astype(float),
                        'FirstMin_ac': c24[FEATS['FirstMin_ac']].values.astype(float)})
    sd = stage46_sd()
    g = hm.muniyear.values
    Z = pd.DataFrame({c: (raw[c].values - pd.Series(raw[c].values).groupby(g).transform('mean').values) / sd[c] for c in raw})
    return hm, raw, Z, sd


def pair_clr(Dm, it=100):
    """対応のあるペアの CLR(1変数)。Dm: (B, m) = 多収 − 低収 の特徴量の差。戻り値 β̂, ℓ(β̂)(ベクトル化した Newton 法)。
    ℓ(β) = Σ log σ(β d)。完全分離では β を ±30 で止める(ℓ はほぼ0)。"""
    Dm = np.atleast_2d(Dm).astype(float)
    b = np.zeros(Dm.shape[0])
    for _ in range(it):
        s = 1 / (1 + np.exp(-b[:, None] * Dm))
        g = (Dm * (1 - s)).sum(1)
        h = (Dm ** 2 * s * (1 - s)).sum(1)
        step = np.where(h > 1e-12, g / np.maximum(h, 1e-12), np.sign(g) * 5)
        step = np.clip(step, -5, 5)
        b = np.clip(b + step, -30, 30)
        if np.max(np.abs(step)) < 1e-10:
            break
    ll = -np.logaddexp(0, -b[:, None] * Dm).sum(1)
    return b, ll


def signed_lr(Dm):
    b, ll = pair_clr(Dm)
    m = np.atleast_2d(Dm).shape[1]
    lr = np.maximum(2 * (ll + m * np.log(2)), 0)
    return np.sign(b) * lr, b, lr


def p_one_sided(t_obs, t_null, direction):
    if direction < 0:
        return (np.sum(t_null <= t_obs + 1e-12) + 1) / (len(t_null) + 1)
    return (np.sum(t_null >= t_obs - 1e-12) + 1) / (len(t_null) + 1)


# ====================================================================== 手順2: 検出力(ラベルを使わない)
def part_power():
    from scipy.stats import chi2
    log(f'\n######## 段階47 --part power  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    hm, raw, Z, sd = holdout_features()
    log(f'  段階46の120件の層の中の標準偏差: ' + '、'.join(f'{k} {v:.4g}' for k, v in sd.items())
        + '(段階46の features.csv から計算し直し、z の列と一致)')
    inf = hm.informative.values
    strata = hm.muniyear.values[inf]
    pairs = [np.flatnonzero((hm.muniyear.values == s) & inf) for s in pd.unique(strata)]
    assert all(len(p) == 2 for p in pairs)
    m = len(pairs)
    log(f'\n==== 手順2: 検出力の事前の見積もり(ラベルを使わない) ====')
    log(f'  両クラスの見込みの層 {m} 個(すべて2件のペア)。各ペアの「片方 − もう片方」の差に、段階46の単独の OR が本当の効果として'
        f'条件付きロジットでラベルを生成({N_SIM} 回)。検定は手順4と同じ片側の置換検定(符号つきの尤度比、層の中の並べ替え = ペアの入れ替え)')
    log(f'  ただし計算量のため、シミュレーションの各回の置換は {P_PERM_SIM} 回(本番は {P_PERM} 回)。参考に χ² の片側の検出力も出す')
    rows = []
    rng0 = np.random.default_rng(47)
    for feat, OR, direc in [('longstretch1', OR_H1, -1), ('FirstMin_ac', OR_H2, +1)]:
        beta = np.log(OR)
        dz = np.array([Z[feat].values[a] - Z[feat].values[b] for a, b in pairs])     # a − b
        n_tie = int((dz == 0).sum())
        rej, rej_chi = 0, 0
        flips = np.random.default_rng([47, 1]).integers(0, 2, size=(P_PERM_SIM, m)) * 2 - 1   # 置換 = ペアの向きの入れ替え
        for s in range(N_SIM):
            pa = 1 / (1 + np.exp(-beta * dz))                 # a が多収の確率
            a_hi = rng0.random(m) < pa
            d = np.where(a_hi, dz, -dz)                       # 多収 − 低収
            t, b, lr = signed_lr(d[None, :])
            tn, _, _ = signed_lr(flips * np.abs(d)[None, :] * np.sign(d)[None, :])
            p = p_one_sided(t[0], tn, direc)
            rej += p < 0.05
            pc = chi2.sf(lr[0], 1) / 2 if np.sign(b[0]) == direc else 1 - chi2.sf(lr[0], 1) / 2
            rej_chi += pc < 0.05
        pw, pwc = rej / N_SIM, rej_chi / N_SIM
        se = np.sqrt(pw * (1 - pw) / N_SIM)
        rows.append({'hypothesis': 'H1' if direc < 0 else 'H2', 'feature': feat, 'assumed_or': OR, 'direction': 'OR < 1' if direc < 0 else 'OR > 1',
                     'n_pairs': m, 'n_pairs_tied': n_tie, 'sd_dz': float(np.std(dz)), 'n_sim': N_SIM, 'n_perm_per_sim': P_PERM_SIM,
                     'power_perm': pw, 'power_perm_mc_se': se, 'power_chi2_one_sided': pwc})
        log(f'  {feat}: 仮定の OR {OR}、ペア {m} 組(差が0のペア {n_tie} 組)、差の SD {np.std(dz):.3f}(段階46の SD 単位) → '
            f'検出力(置換・片側) {pw:.3f}(± {se:.3f})、χ² の片側 {pwc:.3f}')
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(OUT, 'power.csv'), index=False, encoding='utf-8-sig')
    log(P.round(4).to_string(index=False))


# ====================================================================== 手順4(ラベルを読む)
def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def auc_many(score, Ys):
    """置換したラベルの行ごとの AUC(順位で計算)。"""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = Ys.sum(1)
    n0 = Ys.shape[1] - n1
    return ((Ys * r[None, :]).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def pair_auc(score, y, strata):
    v = []
    for s in pd.unique(strata):
        idx = np.flatnonzero(strata == s)
        hi, lo = idx[y[idx] == 1], idx[y[idx] == 0]
        for a in hi:
            for b in lo:
                v.append(1.0 if score[a] > score[b] else 0.5 if score[a] == score[b] else 0.0)
    return float(np.mean(v)) if v else np.nan, len(v)


def mr_task(inp, seed, X120, y120, Xh):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage6'))
    import run_stage6 as s6
    est = s6.pipeline('minirocket', seed).fit(X120, y120)
    return est.decision_function(Xh), float(est[-1].alpha_ / len(y120))


def part_main():
    from joblib import Parallel, delayed
    from scipy.stats import chi2, binomtest
    from statsmodels.discrete.conditional_models import ConditionalLogit
    from src.evaluation import permute_within
    t_start = time.time()
    log(f'\n######## 段階47 --part main  {time.strftime("%Y-%m-%d %H:%M:%S")}  ({sys.executable})')
    hm, raw, Z, sd = holdout_features()
    # ---- ラベルを読む(D-027 の記録の後)
    lab = read_lab()
    yy = hm[['field_id', 'year']].merge(lab[['field_id', 'year', HOLD_LABEL, MAIN_LABEL]], how='left', validate='one_to_one')
    assert yy[MAIN_LABEL].isna().all() and yy[HOLD_LABEL].notna().all()
    y = yy[HOLD_LABEL].values.astype(int)
    g = hm.muniyear.values
    log('\n==== ラベルを読んだ(D-027 の記録の後) ====')
    log(f'  確認用 {len(y)} 件: 多収 {int(y.sum())} / 低収 {int((1 - y).sum())}')
    kk = pd.Series(y).groupby(g).agg(['size', 'sum'])
    both = kk[(kk['sum'] > 0) & (kk['sum'] < kk['size'])].index
    inf = np.isin(g, both)
    ok_inf = np.array_equal(inf, hm.informative.values) and (kk.loc[both, 'size'] == 2).all() and (kk.loc[both, 'sum'] == 1).all()
    log(f'  両クラスが残る層 {len(both)} 個・{int(inf.sum())} 件。ラベルを読む前の見込み(2件残る層 = 多収1・低収1)と一致 {ok_inf}')
    single = kk[kk['size'] == 1]
    log(f'  1件だけの層 {len(single)} 個(多収 {int(single["sum"].sum())} / 低収 {int(len(single) - single["sum"].sum())})')
    assert ok_inf
    pairs = [(np.flatnonzero((g == s) & (y == 1))[0], np.flatnonzero((g == s) & (y == 0))[0]) for s in pd.unique(g[inf])]
    m = len(pairs)
    # 置換ラベル(層の中、default_rng([0, i]))
    t0 = time.time()
    Yp = np.array([permute_within(y, g, np.random.default_rng([0, i])) for i in range(P_PERM)])
    ok_cnt = (pd.DataFrame(Yp.T).groupby(g).sum().values == kk['sum'].values[:, None]).all()
    log(f'  置換ラベル {P_PERM} 回(層の中、default_rng([0, i]))を作った。層ごとの多収の数が保たれる {bool(ok_cnt)}  [{time.time() - t0:.0f} 秒]')

    def dmat(Ylab, x):
        """ペアごとの 多収 − 低収 の差(置換ラベルの行ごと)。"""
        out = np.empty((Ylab.shape[0], m))
        for j, (a, b) in enumerate(pairs):
            sa = Ylab[:, a] == 1
            out[:, j] = np.where(sa, x[a] - x[b], x[b] - x[a])
        return out
    # ---- 4-1 CLR
    log('\n==== 4-1 CLR(両クラスが残る層だけ) ====')
    rows, prow = [], []
    for H, feat, direc in [('H1', 'longstretch1', -1), ('H2', 'FirstMin_ac', +1), ('参考', 'NP_mag', 0)]:
        x = Z[feat].values
        mod = ConditionalLogit(y[inf], x[inf][:, None], groups=g[inf])
        r = mod.fit(disp=0)
        b, se = float(r.params[0]), float(r.bse[0])
        d_obs = dmat(y[None, :], x)
        t_obs, b_own, lr = signed_lr(d_obs)
        ok_own = np.isclose(b_own[0], b, atol=1e-4) and np.isclose(lr[0], 2 * (r.llf + m * np.log(2)), atol=1e-6)
        tn, _, _ = signed_lr(dmat(Yp, x))
        if direc != 0:
            p_perm = p_one_sided(t_obs[0], tn, direc)
            p_chi = chi2.sf(lr[0], 1) / 2 if np.sign(b) == direc else 1 - chi2.sf(lr[0], 1) / 2
        else:
            p_perm = (np.sum(np.abs(tn) >= abs(t_obs[0]) - 1e-12) + 1) / (P_PERM + 1)
            p_chi = chi2.sf(lr[0], 1)
        rows.append({'hypothesis': H, 'model': '単独', 'feature': feat, 'direction': {-1: 'OR < 1', 1: 'OR > 1', 0: '両側(参考)'}[direc],
                     'n_pairs': m, 'beta': b, 'se': se, 'or': np.exp(b), 'or_lo': np.exp(b - 1.96 * se), 'or_hi': np.exp(b + 1.96 * se),
                     'lr': lr[0], 'p_lr': p_chi, 'p_perm': p_perm, 'n_perm': P_PERM, 'confirmed': (p_perm < 0.05) if direc != 0 else np.nan,
                     'same_as_own_pair_clr': ok_own})
        prow.append({'hypothesis': H, 'feature': feat, 'stat_obs': t_obs[0], 'null_mean': float(tn.mean()),
                     'null_q05': float(np.quantile(tn, .05)), 'null_q95': float(np.quantile(tn, .95)), 'p_perm': p_perm,
                     'direction': rows[-1]['direction']})
        log(f'  {H} {feat}: OR {np.exp(b):.3f} [{np.exp(b - 1.96 * se):.3f}, {np.exp(b + 1.96 * se):.3f}]、尤度比 {lr[0]:.3f}、'
            f'{"片側" if direc else "両側"}の p: χ² {p_chi:.4f}、置換 {p_perm:.4f}(自作のペアの CLR と statsmodels が一致 {ok_own})')
        assert ok_own
    # 参考: 2個・3個
    for cols in [['longstretch1', 'FirstMin_ac'], ['NP_mag', 'longstretch1', 'FirstMin_ac']]:
        r = ConditionalLogit(y[inf], Z.loc[inf, cols].values, groups=g[inf]).fit(disp=0)
        for j, c in enumerate(cols):
            b, se = float(r.params[j]), float(r.bse[j])
            rows.append({'hypothesis': '参考', 'model': f'{len(cols)}個', 'feature': c, 'direction': '両側(参考)', 'n_pairs': m,
                         'beta': b, 'se': se, 'or': np.exp(b), 'or_lo': np.exp(b - 1.96 * se), 'or_hi': np.exp(b + 1.96 * se),
                         'lr': np.nan, 'p_lr': float(r.pvalues[j]), 'p_perm': np.nan, 'n_perm': np.nan, 'confirmed': np.nan,
                         'same_as_own_pair_clr': np.nan})
    C = pd.DataFrame(rows)
    # 段階46の値を並べる
    m46 = pd.read_csv(os.path.join(O46, 'clr_marginal.csv'), encoding='utf-8-sig').set_index('feature')
    a46 = pd.read_csv(os.path.join(O46, 'clr_adjusted.csv'), encoding='utf-8-sig')
    a46m = a46[a46.model == '主'].set_index('feature')
    C['or_stage46_marg'] = C.feature.map(m46['or'])
    C['or_stage46_adj_main'] = C.feature.map(a46m['or'])
    C.to_csv(os.path.join(OUT, 'clr_holdout.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(prow).to_csv(os.path.join(OUT, 'perm_holdout.csv'), index=False, encoding='utf-8-sig')
    log(C[['hypothesis', 'model', 'feature', 'or', 'or_lo', 'or_hi', 'p_lr', 'p_perm', 'confirmed', 'or_stage46_marg']].round(4).to_string(index=False))

    # ---- 4-2 ペアの符号
    log('\n==== 4-2 ペアの比較(記述) ====')
    srows = []
    for feat, direc, txt in [('longstretch1', -1, '多収の方が短い'), ('FirstMin_ac', +1, '多収の方が大きい'), ('NP_mag', 0, '多収の方が大きい(参考)')]:
        x = raw[feat].values
        d = np.array([x[a] - x[b] for a, b in pairs])
        win = (d < 0) if direc < 0 else (d > 0)
        tie = d == 0
        frac = float((win.sum() + 0.5 * tie.sum()) / m)
        n_eff = int((~tie).sum())
        p_sign = binomtest(int(win.sum()), n_eff, 0.5, alternative='greater').pvalue if n_eff > 0 and direc != 0 else \
            (binomtest(int(win.sum()), n_eff, 0.5).pvalue if n_eff > 0 else np.nan)
        srows.append({'feature': feat, 'what': txt, 'n_pairs': m, 'n_win': int(win.sum()), 'n_tie': int(tie.sum()),
                      'n_lose': int(m - win.sum() - tie.sum()), 'frac_win_tie_half': frac,
                      'p_sign_one_sided' if direc else 'p_sign_two_sided': p_sign})
        log(f'  {feat}: {txt} ペア {int(win.sum())}、同じ値 {int(tie.sum())}、逆 {int(m - win.sum() - tie.sum())} → 割合(同じ値は0.5) '
            f'{frac:.3f}、符号検定の{"片側" if direc else "両側"}の p {p_sign:.4f}')
    S = pd.DataFrame(srows)
    S.to_csv(os.path.join(OUT, 'pairs_sign.csv'), index=False, encoding='utf-8-sig')

    # ---- 4-3 MiniRocket
    log('\n==== 4-3 MiniRocket(主の120件全体で学習、カーネルの乱数 0〜9) ====')
    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    y120 = m43.y.values.astype(int)
    # 確認: 段階43の参照(段階41の sktime の MiniRocket)の fold を再現
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage6'))
    import run_stage6 as s6
    z = np.load(os.path.join(D43, 'splits.npz'))
    te = np.flatnonzero(z['test_mask'][0])
    tr = np.flatnonzero(~z['test_mask'][0])
    X120np = np.load(os.path.join(D43, 'X_NP.npy'))[:, None, :]
    sc = s6.pipeline('minirocket', 0).fit(X120np[tr], y120[tr]).decision_function(X120np[te])
    ref = np.load(os.path.join(D43, 'ref_NP.npz'))['S'][0, int(z['repeat'][0]), te]
    ok_ref = np.allclose(sc, ref, atol=1e-8)
    log(f'  確認 段階6の pipeline(乱数0)で段階43の分割の最初の fold を学習すると、段階43の参照(sktime の MiniRocket、NP)の'
        f'テストのスコアと一致 {ok_ref}(差の最大 {np.max(np.abs(sc - ref)):.2e})')
    assert ok_ref
    mrows, scores = [], {}
    for inp in ['NP', 'D', 'N']:
        X120 = np.load(os.path.join(D43, f'X_{inp}.npy'))[:, None, :]
        Xh = np.load(os.path.join(DATA, f'X_{inp}_holdout.npy'))[:, None, :]
        res = Parallel(n_jobs=10)(delayed(mr_task)(inp, s, X120, y120, Xh) for s in SEEDS)
        Sx = np.array([r[0] for r in res])
        al = np.array([r[1] for r in res])
        s_mean = Sx.mean(0)
        scores[inp] = s_mean
        a_obs = auc(s_mean, y)
        a_null = auc_many(s_mean, Yp)
        p = (np.sum(a_null >= a_obs - 1e-12) + 1) / (P_PERM + 1)
        pa, npair = pair_auc(s_mean, y, g)
        pn = np.array([pair_auc(s_mean, yp, g)[0] for yp in Yp[:2000]])
        p_pair = (np.sum(pn >= pa - 1e-12) + 1) / (len(pn) + 1)
        seed_auc = [auc(s, y) for s in Sx]
        mrows.append({'hypothesis': 'H3' if inp == 'NP' else '参考', 'input': inp, 'n': len(y), 'auc_all': a_obs,
                      'auc_null_mean': float(a_null.mean()), 'auc_null_q95': float(np.quantile(a_null, .95)), 'p_perm_one_sided': p,
                      'n_perm': P_PERM, 'confirmed': (p < 0.05) if inp == 'NP' else np.nan, 'auc_pairs': pa, 'n_pairs': npair,
                      'p_pairs_one_sided_2000perm': p_pair, 'seed_auc_min': min(seed_auc), 'seed_auc_max': max(seed_auc),
                      'alpha_at_max_frac': float(np.isclose(al, s6.BASE_ALPHAS[-1]).mean()),
                      'auc_single_strata_only': auc(s_mean[~inf], y[~inf]) if len(np.unique(y[~inf])) == 2 else np.nan})
        np.save(os.path.join(DATA, f'mr_scores_{inp}.npy'), Sx)
        np.save(os.path.join(DATA, f'mr_null_auc_{inp}.npy'), a_null)
        log(f'  {inp}: 全体 AUC {a_obs:.4f}(乱数別 {min(seed_auc):.3f}〜{max(seed_auc):.3f})、置換の平均 {a_null.mean():.4f}・95%点 '
            f'{np.quantile(a_null, .95):.4f}、片側 p {p:.4f}。層の中のペアだけ {pa:.4f}({npair} 組、置換2000回の片側 p {p_pair:.4f})。'
            f'alpha が上限の割合 {np.isclose(al, s6.BASE_ALPHAS[-1]).mean():.1f}')
    MR = pd.DataFrame(mrows)
    MR.to_csv(os.path.join(OUT, 'minirocket_holdout.csv'), index=False, encoding='utf-8-sig')
    log(MR.round(4).to_string(index=False))

    # ---- 4-4 段階46のモデル
    log('\n==== 4-4 段階46の主のモデルの係数をそのまま当てはめる(記述) ====')
    cols = ['NP_mag', 'longstretch1', 'FirstMin_ac']
    beta = a46m.loc[cols, 'beta'].values
    eta_c = Z[cols].values @ beta                                         # 層の中で中心化(ペアの比較用)
    eta_u = (raw[cols].values / np.array([sd[c] for c in cols])) @ beta  # 中心化しない(全体 AUC 用、1件だけの層も含める)
    a_all = auc(eta_u, y)
    an = auc_many(eta_u, Yp)
    p_all = (np.sum(an >= a_all - 1e-12) + 1) / (P_PERM + 1)
    pa, npair = pair_auc(eta_c, y, g)
    pn = np.array([pair_auc(eta_c, yp, g)[0] for yp in Yp[:2000]])
    p_pair = (np.sum(pn >= pa - 1e-12) + 1) / (len(pn) + 1)
    M4 = pd.DataFrame([{'model': '段階46の主(NP_mag・longstretch1・FirstMin_ac)', 'beta_NP_mag': beta[0], 'beta_longstretch1': beta[1],
                        'beta_FirstMin_ac': beta[2], 'auc_all_uncentered': a_all, 'p_all_one_sided': p_all,
                        'auc_pairs': pa, 'n_pairs': npair, 'p_pairs_one_sided_2000perm': p_pair}])
    M4.to_csv(os.path.join(OUT, 'stage46_model_holdout.csv'), index=False, encoding='utf-8-sig')
    log(f'  係数 {dict(zip(cols, beta.round(4)))}(段階46の clr_adjusted.csv)。全体 AUC(中心化しない線形予測子) {a_all:.4f}(置換の片側 p '
        f'{p_all:.4f})、層の中のペア {pa:.4f}({npair} 組、片側 p {p_pair:.4f})')

    # ---- 判定
    log('\n[判定(D-027)] H1・H2・H3 は置換の片側 p < 0.05 で「確認できた」。3つを別々に判定し、補正はしない(3つ試した)')
    pw = pd.read_csv(os.path.join(OUT, 'power.csv'), encoding='utf-8-sig').set_index('hypothesis')
    for H in ['H1', 'H2']:
        r = C[(C.hypothesis == H)].iloc[0]
        pwr = pw.loc[H, 'power_perm']
        if r.p_perm < 0.05:
            msg = '確認できた →「主ラベルに使っていない圃場でも、同じ向きの関連が確認できた」'
        elif pwr < 0.5:
            msg = f'確認できなかった。検出力 {pwr:.2f} < 0.5 →「件数が少なく、確かめるだけの検出力がなかった」。OR の点推定の向き: ' + \
                  ('仮説と同じ' if (r.beta < 0) == (H == 'H1') else '仮説と逆')
        elif pwr >= 0.8:
            msg = f'確認できなかった。検出力 {pwr:.2f} ≥ 0.8 →「段階45・46の関連は、選び方による楽観的な結果だった可能性がある」'
        else:
            msg = f'確認できなかった。検出力 {pwr:.2f}(0.5〜0.8、読み方の規則の間)。OR の点推定の向き: ' + \
                  ('仮説と同じ' if (r.beta < 0) == (H == 'H1') else '仮説と逆')
        log(f'  {H} {r.feature}: OR {r["or"]:.3f}、置換の片側 p {r.p_perm:.4f} → {msg}')
    r = MR[MR.input == 'NP'].iloc[0]
    log(f'  H3 MiniRocket・NP: 全体 AUC {r.auc_all:.4f}、置換の片側 p {r.p_perm_one_sided:.4f} → '
        + ('確認できた' if r.p_perm_one_sided < 0.05 else ('確認できなかった(AUC < 0.5、向きが逆)' if r.auc_all < 0.5 else '確認できなかった')))
    plot_all(C, MR, scores, y)
    log(f'\n--part main の時間 {time.time() - t_start:.0f} 秒')


def plot_all(C, MR, scores, y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
    matplotlib.rcParams['axes.unicode_minus'] = False
    m46 = pd.read_csv(os.path.join(O46, 'clr_marginal.csv'), encoding='utf-8-sig').set_index('feature')
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    feats = ['longstretch1', 'FirstMin_ac', 'NP_mag']
    lbl = {'longstretch1': 'longstretch1(H1: OR < 1)', 'FirstMin_ac': 'FirstMin_ac(H2: OR > 1)', 'NP_mag': 'NP_mag(参考)'}
    for i, f in enumerate(feats):
        yv = len(feats) - 1 - i
        r = m46.loc[f]
        ax.plot([r.or_lo, r.or_hi], [yv + 0.13] * 2, color=C46, lw=2)
        ax.plot(r['or'], yv + 0.13, 'o', color=C46, ms=7, label='段階46: 主の120件(単独)' if i == 0 else None)
        h = C[(C.model == '単独') & (C.feature == f)].iloc[0]
        ax.plot([h.or_lo, h.or_hi], [yv - 0.13] * 2, color=CHO, lw=2)
        ax.plot(h['or'], yv - 0.13, 'o', color=CHO, ms=7, label='段階47: 確認用の圃場(単独)' if i == 0 else None)
        ax.text(max(r.or_hi, h.or_hi) * 1.04, yv, f'120件 {r["or"]:.2f}\n確認用 {h["or"]:.2f}(置換 p {h.p_perm:.3f})', va='center', fontsize=8)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale('log')
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([lbl[f] for f in feats[::-1]], fontsize=9)
    ax.set_xlabel('オッズ比(段階46の層の中の1標準偏差あたり、対数軸、線 = Wald の95%区間)')
    ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title('段階47: 主の120件と確認用の圃場の単独の CLR のオッズ比', loc='left', fontsize=10.5, color=INK)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_or_compare.png'), dpi=150)
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for j, inp in enumerate(['NP', 'D', 'N']):
        s = scores[inp]
        ax = axs[0, j]
        bins = np.linspace(s.min(), s.max(), 18)
        ax.hist(s[y == 1], bins=bins, alpha=0.6, color=C_HI, label=f'多収({int(y.sum())})')
        ax.hist(s[y == 0], bins=bins, alpha=0.6, color=C_LO, label=f'低収({int((1 - y).sum())})')
        r = MR[MR.input == inp].iloc[0]
        ax.set_title(f'{inp}{"(H3)" if inp == "NP" else "(参考)"}: 確認用の圃場のスコア、全体 AUC {r.auc_all:.3f}', loc='left',
                     fontsize=9.5, color=INK)
        ax.set_xlabel('決定スコア(乱数0〜9の平均)')
        ax.legend(frameon=False, fontsize=8)
        ax = axs[1, j]
        an = np.load(os.path.join(DATA, f'mr_null_auc_{inp}.npy'))
        ax.hist(an, bins=40, color='#c9c6bd')
        ax.axvline(r.auc_all, color=C_HI, lw=2, label=f'観測 {r.auc_all:.3f}')
        ax.axvline(np.quantile(an, .95), color=INK, ls='--', lw=1, label=f'95%点 {np.quantile(an, .95):.3f}')
        ax.set_title(f'層の中の置換 {P_PERM} 回の全体 AUC(片側 p {r.p_perm_one_sided:.3f})', loc='left', fontsize=9.5, color=INK)
        ax.legend(frameon=False, fontsize=8)
        for a in axs[:, j]:
            for sp_ in ['top', 'right']:
                a.spines[sp_].set_visible(False)
    fig.suptitle('段階47: 主の120件で学習した MiniRocket を確認用の圃場に当てはめたスコアと帰無分布', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_minirocket_holdout.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['build', 'c22', 'power', 'main'])
    a = ap.parse_args()
    {'build': part_build, 'c22': part_c22, 'power': part_power, 'main': part_main}[a.part]()


if __name__ == '__main__':
    main()
