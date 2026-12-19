"""
A115(AEXP-115): 記号力学(同点を含む順序パターンの頻度)の特徴量(Q-136、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。(120, 59)
  パターン  次数 m = 3 の弱順序(同点を含む)13種類。窓 (x_t, x_{t+τ}, x_{t+2τ})、τ ∈ {1, 2, 4, 7}。
            差の絶対値 ≤ 1e-12 を同点とする
  特徴量    各 τ で13パターンの割合 + その Shannon エントロピー = 14個 × 4 = 56個
  分類器    StandardScaler(学習 fold で fit)→ LogisticRegression(C = 1)。固定(A110 と同じ器)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([136, i]))
  差        OP_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A115/run_A115.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A115/run_A115.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A115/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'   # 子プロセスの警告を止める(試運転の後に追加。結果には関係しない)

import argparse  # noqa: E402
import itertools  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A115')
CONFIGS = [('OP_NP', os.path.join(D39, 'NP_X.npy')), ('OP_D', os.path.join(D41, 'D_full_X.npy'))]
TAUS = (1, 2, 4, 7)
EPS = 1e-12


# ---------------------------------------------------------------- 弱順序のパターン
def _sgn(d):
    return np.where(d > EPS, 1, np.where(d < -EPS, -1, 0))


def _dense_rank(w):
    """独立な式: 並べ替えて、差が EPS を超えるときだけ順位を上げる密な順位"""
    order = sorted(range(len(w)), key=lambda i: w[i])
    rk = [0] * len(w)
    cur = 0
    for j, i in enumerate(order):
        if j > 0 and w[i] - w[order[j - 1]] > EPS:
            cur += 1
        rk[i] = cur
    return tuple(rk)


# 順位ベクトル r ∈ {0,1,2}^3 から、符号の組と密な順位の両方の辞書を作る
_SIGN_KEYS, _DENSE_KEYS = [], []
for r in itertools.product(range(3), repeat=3):
    sk = (int(np.sign(r[1] - r[0])), int(np.sign(r[2] - r[1])), int(np.sign(r[2] - r[0])))
    dk = tuple(int(v) for v in np.unique(r, return_inverse=True)[1])
    if sk not in _SIGN_KEYS:
        _SIGN_KEYS.append(sk)
        _DENSE_KEYS.append(dk)
PAT_NAMES = [''.join('-0+'[s + 1] for s in sk) for sk in _SIGN_KEYS]
LOOKUP = -np.ones(27, dtype=int)
for k, sk in enumerate(_SIGN_KEYS):
    LOOKUP[(sk[0] + 1) * 9 + (sk[1] + 1) * 3 + (sk[2] + 1)] = k
DENSE2IDX = {dk: k for k, dk in enumerate(_DENSE_KEYS)}
FEAT_NAMES = [f't{t}_{p}' for t in TAUS for p in PAT_NAMES + ['entropy']]


def encode(X, tau):
    a, b, c = X[:, :-2 * tau], X[:, tau:X.shape[1] - tau], X[:, 2 * tau:]
    code = (_sgn(b - a) + 1) * 9 + (_sgn(c - b) + 1) * 3 + (_sgn(c - a) + 1)
    return LOOKUP[code]


def op_features(X, log, name):
    n, T = X.shape
    F = np.zeros((n, len(FEAT_NAMES)))
    ok_b = ok_c = True
    ok_c &= (len(PAT_NAMES) == 13 and len(set(_DENSE_KEYS)) == 13)
    col = 0
    for tau in TAUS:
        P = encode(X, tau)
        ok_c &= bool(np.all(P >= 0)) and P.shape[1] == T - 2 * tau
        for i in range(n):                          # 独立な符号化との一致
            q = [DENSE2IDX[_dense_rank([X[i, t], X[i, t + tau], X[i, t + 2 * tau]])] for t in range(T - 2 * tau)]
            ok_b &= (q == P[i].tolist())
        cnt = np.stack([(P == k).sum(1) for k in range(13)], 1)
        ok_c &= bool(np.all(cnt.sum(1) == T - 2 * tau))
        fr = cnt / (T - 2 * tau)
        with np.errstate(divide='ignore', invalid='ignore'):
            ent = -np.nansum(np.where(fr > 0, fr * np.log(fr), 0.0), axis=1)
        F[:, col:col + 13] = fr
        F[:, col + 13] = ent
        col += 14
    log(f'  [{name}] 確認 (b) 符号の組による符号化と密な順位による独立な符号化が全件・全 τ で一致: {ok_b}')
    log(f'  [{name}] 確認 (c) パターン13種類・各 τ の数の和 = 59 − 2τ: {ok_c}')
    if not (ok_b and ok_c):
        raise SystemExit('順序パターンの確認が合わない。止めて報告する')
    return F


# ---------------------------------------------------------------- 評価
def fold_job(F, tr, te, Yall):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F[tr])
    Ztr, Zte = np.nan_to_num(sc.transform(F[tr])), np.nan_to_num(sc.transform(F[te]))
    dec = np.zeros((Yall.shape[0], len(te)))
    for i in range(Yall.shape[0]):
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr, Yall[i][tr])
        dec[i] = clf.decision_function(Zte)
    return dec


def evaluate(log, out_dir, P, n_boot):
    from joblib import Parallel, delayed
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok_a = (len(meta) == 120 and int(meta.y.sum()) == 61 and len(m41) == 120
            and np.array_equal(m41.field_id.values, meta.field_id.values)
            and np.array_equal(m41.year.values, meta.year.values) and np.array_equal(m41.y.values, meta.y.values))
    log(f'  確認 (a) 件数 120・多収 61・段階41 の meta の順が段階39 と同じ: {ok_a}')
    if not ok_a:
        raise SystemExit('件数・クラス・meta の順が想定と違う。止めて報告する')
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([136, i])) for i in range(P)]).reshape(P, 120)
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {'NP': ref}
    rows = []
    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    Sm = pd.DataFrame({'NP': ref['S'].mean(axis=(0, 1))})

    for nm, path in CONFIGS:
        X = np.load(path).astype(np.float64)
        X = X.reshape(X.shape[0], -1)
        if X.shape != (120, 59) or not np.all(np.isfinite(X)):
            raise SystemExit(f'{nm} の形・値が想定と違う: {X.shape}。止めて報告する')
        F = op_features(X, log, nm)
        fd = pd.DataFrame(F, columns=FEAT_NAMES)
        fd.insert(0, 'field_id', meta.field_id.values)
        fd.insert(1, 'year', meta.year.values)
        fd.to_csv(os.path.join(out_dir, f'features_{nm}.csv'), index=False, encoding='utf-8-sig')
        desc = pd.DataFrame(F, columns=FEAT_NAMES).describe().T
        log(f'  [{nm}] 特徴量の要約(ラベルなし、平均の大きい順に上位15)\n'
            + desc.sort_values('mean', ascending=False).head(15).round(4).to_string())
        n_const = int(np.sum(F.std(0) == 0))
        log(f'  [{nm}] 全120件で一定の列: {n_const} / {F.shape[1]}(StandardScaler の後は0になる)')
        Fv = F[:, F.std(0) > 0]
        cm = np.corrcoef(Fv, rowvar=False)
        off = np.abs(cm[np.triu_indices_from(cm, 1)])
        log(f'  [{nm}] 特徴量どうしの |相関|(一定の列を除く): 中央値 {np.nanmedian(off):.3f}、0.9 超 {int(np.sum(off > 0.9))} / {len(off)} 組')

        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        tag = {'P': P, 'n': 120, 'feats': FEAT_NAMES}
        if os.path.exists(part) and pickle.load(open(part, 'rb'))['tag'] == tag:
            res = pickle.load(open(part, 'rb'))['res']
            log(f'  [{nm}] 途中結果を読み込んだ')
        else:
            t0 = time.time()
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(F, tr, te, Yall) for r, f, tr, te in sp)
            log(f'  [{nm}] 計算 {time.time() - t0:.0f} 秒(並列 {s13.N_JOBS})')
            pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))

        S = np.full((1, s6.N_REPEATS, 120), np.nan)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for j, ((r, f, tr, te), dec) in enumerate(zip(sp, res)):
            S[0, r, te] = dec[0]
            Yte = Yall[:, te]
            A[j] = [a39.auc_or_nan(Yte[i], dec[i]) for i in range(P + 1)]
            Bc[j] = a39.bacc_rows(dec, Yte)
        auc = np.nanmean(A[:, 0])
        null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
        p = (int(np.sum(null[:, 1] >= auc)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        log(f'  [{nm}] 全体 AUC {auc:.4f}  bacc {np.nanmean(Bc[:, 0]):.4f}  fold の AUC の SD {np.nanstd(A[:, 0]):.4f}')
        if P:
            log(f'  [{nm}] 帰無: 平均 {np.nanmean(null[:, 1]):.4f}、95%点 {np.nanquantile(null[:, 1], .95):.4f}、p {p:.4f}(Wilson [{lo:.3f}, {hi:.3f}])')
        np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
        res_b[nm] = {'S': np.repeat(S, nref, axis=0), 'seed': [{'all_auc': auc}]}
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        rows.append({'config': nm, 'auc': auc, 'bacc': np.nanmean(Bc[:, 0]), 'n_perm': P,
                     'null_mean': np.nanmean(null[:, 1]) if P else np.nan,
                     'auc_null_q95': np.nanquantile(null[:, 1], .95) if P else np.nan,
                     'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'W_pooled': (C * same).sum() / (Nn * same).sum(),
                     'B_pooled': (C * between).sum() / (Nn * between).sum()})
        Sm[nm] = S.mean(axis=(0, 1))

        # 参考: 全120件で学習した LR の標準化係数(記述)
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        Z = np.nan_to_num(StandardScaler().fit_transform(F))
        coef = LogisticRegression(C=1.0, max_iter=5000).fit(Z, y).coef_[0]
        cf = pd.DataFrame({'feature': FEAT_NAMES, 'coef_std': coef}).sort_values('coef_std', key=np.abs, ascending=False)
        cf.to_csv(os.path.join(out_dir, f'coef_all120_{nm}.csv'), index=False, encoding='utf-8-sig')
        log(f'  [{nm}] 参考: 全120件の LR の標準化係数(|係数| の大きい順、上位8)\n' + cf.head(8).round(3).to_string(index=False))

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    dd, _ = s39.diffs(res_b, [('OP_NP', 'NP'), ('OP_D', 'NP'), ('OP_NP', 'OP_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('HMM_NP', 'A107/scores_HMM_NP.npy'),
                      ('MIL_GB', 'A108/scores_MIL_GB.npy'), ('TDA_NP', 'A110/scores_TDA_NP.npy')]:
        pth = os.path.join(ROCKET_DIR, 'auto', 'outputs', fpath)
        if os.path.exists(pth):
            Sm[nm] = np.load(pth).mean(axis=(0, 1))
    cs = Sm.corr(method='spearman')
    cs.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + cs.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A115({args.part})  設定は plan_queue.md の Q-136')
    log(f'  パターン(符号の組 b−a, c−b, c−a): {PAT_NAMES}')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
