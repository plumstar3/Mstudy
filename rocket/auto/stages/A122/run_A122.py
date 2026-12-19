"""
A122(AEXP-122): ウェーブレット散乱変換(wavelet scattering)の特徴量(Q-143、事前に決定、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、主)・D(段階41 の D_full_X.npy、副)。(120, 59)
  散乱変換  長さ N = 128 の先頭に系列を置き、残りは0。周波数 f(cycles/日)で
            ψ̂_j(f) = exp(−(f − ξ_j)² / (2σ_j²))(f > 0)、それ以外 0。ξ_j = 0.35 × 2^−j、σ_j = 0.4 ξ_j、j = 0〜4
            U1_j = |x ∗ ψ_j|、U2_{j1,j2} = |U1_j1 ∗ ψ_j2|(j2 > j1)、巡回畳み込み(FFT)
  特徴量    S0 = Σx/59、S1_j = ΣU1_j/59(5個)、S2 = ΣU2/59(10個)の16個(和は128点すべて)
  分類器    StandardScaler(学習 fold で fit)→ LogisticRegression(C = 1)。固定(A110・A115・A116・A118 と同じ器)
  評価      make_splits(y, muniCd, 5, 20, 0)。置換1000回(市町村×年の中、default_rng([143, i]))
  差        SC_X − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ(ペア合算の差)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A122/run_A122.py --part trial   (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A122/run_A122.py --part main    (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A122/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'

import argparse  # noqa: E402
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
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A122')
CONFIGS = [('SC_NP', os.path.join(D39, 'NP_X.npy')), ('SC_D', os.path.join(D41, 'D_full_X.npy'))]
N_PAD = 128
T_LEN = 59
J = 5
XI = 0.35 * 2.0 ** -np.arange(J)
SIG = 0.4 * XI
PAIRS = [(j1, j2) for j1 in range(J) for j2 in range(j1 + 1, J)]
FEAT_NAMES = ['S0'] + [f'S1_j{j}' for j in range(J)] + [f'S2_j{a}_j{b}' for a, b in PAIRS]


# ---------------------------------------------------------------- 散乱変換
def filters():
    f = np.fft.fftfreq(N_PAD)
    H = np.zeros((J, N_PAD))
    for j in range(J):
        H[j] = np.where(f > 0, np.exp(-(f - XI[j]) ** 2 / (2 * SIG[j] ** 2)), 0.0)
    return H


H = filters()
H_TIME = np.fft.ifft(H, axis=1)          # 時間領域のフィルタ(複素)


def pad(x):
    z = np.zeros(N_PAD)
    z[:len(x)] = x
    return z


def conv_fft(z, j):
    return np.fft.ifft(np.fft.fft(z) * H[j])


def conv_loop(z, j):
    """独立な実装: 時間領域のフィルタによる素朴な巡回畳み込み"""
    h = H_TIME[j]
    out = np.zeros(N_PAD, dtype=complex)
    for t in range(N_PAD):
        s = 0j
        for k in range(N_PAD):
            s += z[k] * h[(t - k) % N_PAD]
        out[t] = s
    return out


def scat(z, conv=conv_fft):
    U1 = [np.abs(conv(z, j)) for j in range(J)]
    U2 = [np.abs(conv(U1[a], b)) for a, b in PAIRS]
    feats = [z.sum() / T_LEN] + [u.sum() / T_LEN for u in U1] + [u.sum() / T_LEN for u in U2]
    return np.array(feats), U1, U2


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def sc_features(X, log, name, n_loop):
    n = X.shape[0]
    F = np.zeros((n, len(FEAT_NAMES)))
    max_b = max_c = 0.0
    for i in range(n):
        z = pad(X[i])
        F[i], U1, U2 = scat(z)
        Fs, _, _ = scat(np.roll(z, 17))
        max_c = max(max_c, rel(Fs, F[i]))
        if i < n_loop:
            _, U1l, U2l = scat(z, conv_loop)
            max_b = max(max_b, max(rel(U1[j], U1l[j]) for j in range(J)), max(rel(U2[k], U2l[k]) for k in range(len(PAIRS))))
    ok_f = bool(np.all(H[:, 0] == 0) and np.all(H <= 1.0 + 1e-12))
    log(f'  [{name}] 確認 (b) FFT の畳み込みと素朴な巡回畳み込み(2重ループ)の U1・U2 の最大相対差({n_loop} 件): {max_b:.2e}')
    log(f'  [{name}] 確認 (c) 巡回で17日ずらした特徴量の最大相対差(全件): {max_c:.2e}、ψ̂(0) = 0 かつ ψ̂ ≤ 1: {ok_f}')
    lp = (H ** 2).sum(0)
    log(f'  [{name}] 参考: Littlewood–Paley の和 Σ|ψ̂_j|² の f > 0 での最大 {lp.max():.3f}、f ∈ (0, 0.35] の最小 {lp[(np.fft.fftfreq(N_PAD) > 0) & (np.fft.fftfreq(N_PAD) <= 0.35)].min():.3f}')
    if not (max_b <= 1e-9 and max_c <= 1e-9 and ok_f):
        raise SystemExit('散乱変換の確認が合わない。止めて報告する')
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


def evaluate(log, out_dir, P, n_boot, n_loop):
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
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([143, i])) for i in range(P)]).reshape(P, 120)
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
        if X.shape != (120, T_LEN) or not np.all(np.isfinite(X)) or np.any(X.std(1) == 0):
            raise SystemExit(f'{nm} の形・値が想定と違う: {X.shape}。止めて報告する')
        t0 = time.time()
        F = sc_features(X, log, nm, n_loop)
        log(f'  [{nm}] 特徴量の計算 {time.time() - t0:.0f} 秒')
        fd = pd.DataFrame(F, columns=FEAT_NAMES)
        fd.insert(0, 'field_id', meta.field_id.values)
        fd.insert(1, 'year', meta.year.values)
        fd.to_csv(os.path.join(out_dir, f'features_{nm}.csv'), index=False, encoding='utf-8-sig')
        desc = pd.DataFrame(F, columns=FEAT_NAMES).describe().T
        log(f'  [{nm}] 特徴量の要約(ラベルなし)\n' + desc[['mean', 'std', 'min', 'max']].to_string(float_format=lambda v: f'{v:.3e}'))
        n_const = int(np.sum(F.std(0) == 0))
        log(f'  [{nm}] 全120件で一定の列: {n_const} / {F.shape[1]}')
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
    dd, _ = s39.diffs(res_b, [('SC_NP', 'NP'), ('SC_D', 'NP'), ('SC_NP', 'SC_D')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    for nm, fpath in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('HMM_NP', 'A107/scores_HMM_NP.npy'),
                      ('MIL_GB', 'A108/scores_MIL_GB.npy'), ('TDA_NP', 'A110/scores_TDA_NP.npy'),
                      ('OP_NP', 'A115/scores_OP_NP.npy'), ('RQA_NP', 'A116/scores_RQA_NP.npy'),
                      ('VG_NP', 'A118/scores_VG_NP.npy'), ('CB_NP', 'A121/scores_CB_NP.npy')]:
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
    log(f'A122({args.part})  設定は plan_queue.md の Q-143')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100, 5)
    else:
        evaluate(log, out_dir, 1000, 2000, 120)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
