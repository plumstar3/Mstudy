"""
A133(AEXP-133): リザバー計算(Echo State Network)の model space を NP で
(Q-156、事前に決定。設定と読み方は計算の前に plan_queue.md の Q-156 に記入)。

  リザバー  h(t) = tanh(W_in x(t) + W_r h(t−1) + ξ ε_t)、R = 800、W_r は非零の割合 0.25 の U(−1, 1) を
            スペクトル半径 0.99 に、W_in は U(−1, 1) × 0.15、ξ = 0.001、h(0) = 0、漏れ・ウォッシュアウトなし。
            入力は NP をその集合の全値の SD で割ったもの。リザバーの乱数 0〜9
  ESN_rm_NP 集合の全件の S = 平均 H_nᵀH_n / T の上位75固有ベクトルで縮め、系列ごとに ĥ(t+1) = U ĥ(t) + u を
            ridge(λ = 5)→ 75 × 76 = 5,700 特徴(reservoir model space)
  ESN_os_NP 系列ごとに x(t+1) = U_o h(t) + u_o を ridge(λ = 5)→ 801 特徴(output model space)
  器        StandardScaler(with_mean=False)→ RidgeClassifierCV(alphas = logspace(−3, 3, 10) × n_train)
  主        make_splits(y, muniCd, 5, 20, 0)、置換1000回(市町村×年の中、default_rng([156, i]))
  拡張      225件(A092)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回(default_rng([1156, i]))
根拠: Bianchi, Scardapane, Løkse & Jenssen, arXiv:1803.07870 v3(Eq. 2・7・8・11・12)。値は要約ツール経由(未確認)。
変換はラベルを使わないので乱数ごとに全件で1回計算し、尺度合わせと分類器だけを学習 fold で fit する。
実行(rocket/ から、venv_rocket):
  venv_rocket/Scripts/python auto/stages/A133/run_A133.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A133/run_A133.py --part main
出力: rocket/auto/outputs/A133/(試運転は trial/)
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A132'))
import run_A039 as a39  # noqa: E402
import run_A132 as a132  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s6, s13 = a39.s39, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A133')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
R, RHO, BETA, OMEGA, XI, LAM, DPC = 800, 0.99, 0.25, 0.15, 0.001, 5.0, 75
BASE_ALPHAS = a39.BASE_ALPHAS
CONFIGS = ('ESN_rm_NP', 'ESN_os_NP')


def reservoir(seed):
    rng = np.random.default_rng(seed)
    Wr = rng.uniform(-1, 1, (R, R)) * (rng.random((R, R)) < BETA)
    rho0 = np.max(np.abs(np.linalg.eigvals(Wr)))
    Wr *= RHO / rho0
    Win = rng.uniform(-1, 1, R) * OMEGA
    return Wr, Win, rng


def states(x, Wr, Win, rng):
    """x: (n, T)。戻り値 H: (n, T, R)、H[:, t] は x[:, t] を入れた後の状態。"""
    n, T = x.shape
    H = np.empty((n, T, R))
    h = np.zeros((n, R))
    for t in range(T):
        h = np.tanh(x[:, t, None] * Win[None, :] + h @ Wr.T + XI * rng.standard_normal((n, R)))
        H[:, t] = h
    return H


def ridge_dual(A, Y, lam):
    """系列ごとの ridge(バイアス列を含めて罰則)。A: (n, m, p)、Y: (n, m, q)。戻り値 (n, p, q)。"""
    K = A @ A.transpose(0, 2, 1) + lam * np.eye(A.shape[1])[None]
    return A.transpose(0, 2, 1) @ np.linalg.solve(K, Y)


def esn_features(X, seed, log=None):
    x = X[:, 0, :].astype(float)
    x = x / x.std()
    Wr, Win, rng = reservoir(seed)
    rho_chk = np.max(np.abs(np.linalg.eigvals(Wr)))
    H = states(x, Wr, Win, rng)
    n, T, _ = H.shape
    one = np.ones((n, T - 1, 1))
    # output model space
    A_os = np.concatenate([H[:, :-1], one], 2)
    th_os = ridge_dual(A_os, x[:, 1:, None], LAM)                     # (n, R + 1, 1)
    F_os = th_os[:, :, 0]
    # reservoir model space(標本の共分散の固有ベクトルで縮める)
    S = np.einsum('ntr,nts->rs', H, H) / (n * T)
    w, V = np.linalg.eigh(S)
    E = V[:, ::-1][:, :DPC]
    Hh = H @ E
    A_rm = np.concatenate([Hh[:, :-1], one], 2)
    th_rm = ridge_dual(A_rm, Hh[:, 1:], LAM)                          # (n, D + 1, D)
    F_rm = th_rm.reshape(n, -1)
    # 確認: 1件目を主形式で解いて照合
    a, yv = A_rm[0], Hh[0, 1:]
    prim = np.linalg.solve(a.T @ a + LAM * np.eye(a.shape[1]), a.T @ yv)
    dev_rm = np.max(np.abs(prim - th_rm[0])) / np.max(np.abs(prim))
    a, yv = A_os[0], x[0, 1:]
    prim = np.linalg.solve(a.T @ a + LAM * np.eye(a.shape[1]), a.T @ yv)
    dev_os = np.max(np.abs(prim - th_os[0, :, 0])) / np.max(np.abs(prim))
    info = {'rho': rho_chk, 'sat': float(np.mean(np.abs(H) > 0.99)), 'h_abs_mean': float(np.abs(H).mean()),
            'var_expl_D': float(w[::-1][:DPC].sum() / w.sum()), 'dev_rm': dev_rm, 'dev_os': dev_os}
    if abs(rho_chk - RHO) / RHO > 1e-6 or dev_rm > 1e-6 or dev_os > 1e-6:
        raise SystemExit(f'乱数{seed}: 確認が合わない {info}。止めて報告する')
    return {'ESN_rm_NP': F_rm, 'ESN_os_NP': F_os}, info


def run_config(nm, Fs, meta, sp, seeds, PI, log, out_dir):
    """A132 の run_config と同じ手順。Fs: 乱数ごとの特徴量のリスト。"""
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'seeds': seeds, 'P': len(PI), 'n': len(meta)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    dist = np.ones(len(y))
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, seed_rows = [], []
    for si, (seed, F) in enumerate(zip(seeds, Fs)):
        t0 = time.time()
        if si == 0:
            log(f'    {nm}: 特徴量 {F.shape[1]}、定数の列 {int((F.std(0) == 0).sum())}')
        feats = []
        for r, f, tr, te in sp:
            sc = StandardScaler(with_mean=False).fit(F[tr])
            feats.append((sc.transform(F[tr]), sc.transform(F[te])))
        n_check = 3 if si == 0 else 1
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, dist, PI, n_check)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        del feats
        max_dev = max(x_[2] for x_ in res)
        al_ok = all(x_[3] for x_ in res)
        n_redo = sum(x_[4] for x_ in res)
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'{nm} 乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        Yall = np.vstack([y, y[PI]])
        for k, ((r, f, tr, te), (dec, aon, *_)) in enumerate(zip(sp, res)):
            S[si, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
            Bc[k] = a39.bacc_rows(dec, Yte)
        alpha_max = np.mean([np.isclose(x_[1][0], BASE_ALPHAS[-1]) for x_ in res])
        alpha_max_perm = np.mean([np.isclose(x_[1][1:], BASE_ALPHAS[-1]).mean() for x_ in res]) if P else np.nan
        row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': alpha_max, 'alpha_at_max_perm': alpha_max_perm, 'max_rel_dev_vs_sklearn': max_dev,
               'n_redo_sklearn': n_redo}
        seed_rows.append(row)
        nulls.append(np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)])
        log(f'    {nm} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  alpha 上限 {alpha_max:.2f}'
            f'(置換 {alpha_max_perm:.2f})  sklearn との最大相対差 {max_dev:.1e}・学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    null = np.mean(np.stack(nulls), 0) if P else np.zeros((0, 2))
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
    out = {'S': S, 'seed': seed_rows, 'null': null}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def make_feats(X, seeds, log, tag):
    Fs = {c: [] for c in CONFIGS}
    infos = []
    for seed in seeds:
        t0 = time.time()
        F, info = esn_features(X, seed)
        for c in CONFIGS:
            Fs[c].append(F[c])
        infos.append(dict(set=tag, seed=seed, **info))
        log(f'  {tag} 乱数{seed}: ρ {info["rho"]:.6f}、|h| > 0.99 の割合 {info["sat"]:.4f}、|h| の平均 {info["h_abs_mean"]:.3f}、'
            f'上位{DPC}成分の寄与 {info["var_expl_D"]:.3f}、ridge の照合 rm {info["dev_rm"]:.1e}・os {info["dev_os"]:.1e}'
            f'  [{time.time() - t0:.0f}s]')
    return Fs, infos


def run(log, out_dir, seeds, P, n_boot):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values.astype(int)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    a132.overlap_check(meta.muniCd.values, sp, log, '主')

    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    if len(m) != 225 or int(m.y.sum()) != 114 or not np.array_equal(X3[:120], X):
        raise SystemExit('拡張の225件が想定と違う。止めて報告する')
    y3 = m.y.values.astype(int)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a132.overlap_check(m.muniCd.values, sp3, log, '拡張')

    PI = a132.perms(meta.muniyear.to_numpy(dtype=str), 120, P, 156, log, '主')
    PI3 = a132.perms(m.muniyear.to_numpy(dtype=str), 225, P, 1156, log, '拡張')

    log('\n[変換(ラベルを使わない)]')
    Fs, inf1 = make_feats(X, seeds, log, '主 120件')
    Fs3, inf3 = make_feats(X3, seeds, log, '拡張 225件')
    pd.DataFrame(inf1 + inf3).to_csv(os.path.join(out_dir, 'reservoir_info.csv'), index=False, encoding='utf-8-sig')

    outs, outs3, rows = {}, {}, []
    for c in CONFIGS:
        log(f'\n[主 120件] {c}')
        outs[c] = run_config(c, Fs[c], meta, sp, seeds, PI, log, out_dir)
        log(f'\n[拡張 225件] {c}')
        outs3[c] = run_config(c + '_x', Fs3[c], m, sp3, seeds, PI3, log, out_dir)
        rows.append(dict(eval='主 120件', config=c, **a132.judge(outs[c], P)))
        rows.append(dict(eval='拡張 225件', config=c + '_x', **a132.judge(outs3[c], P)))

    src = m.src.values
    Snp3 = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[:len(seeds)]
    for row in rows:
        if row['eval'] != '拡張 225件':
            continue
        SS = outs3[row['config'][:-2]]['S']
        for sub in ('main120', 'hold105'):
            for nm, Z in (('ESN', SS), ('NPx', Snp3)):
                row[f'{nm}_{sub}_side'] = float(np.mean([np.nanmean(
                    [a39.auc_or_nan(y3[te[src[te] == sub]], Z[si, r, te[src[te] == sub]]) for r, f, tr, te in sp3])
                    for si in range(len(seeds))]))
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(p は補正前、置換は市町村×年の中)]\n' + sm.round(4).T.to_string())

    ref = a39.load_ref(seeds)
    npx_rows = [{'all_auc': float(np.nanmean([a39.auc_or_nan(y3[te], Snp3[si, r, te]) for r, f, tr, te in sp3]))}
                for si in range(len(seeds))]
    log(f'  NP(段階39、乱数 {seeds[0]}〜{seeds[-1]})の保存済み AUC {np.mean([r["all_auc"] for r in ref["seed"]]):.4f}、'
        f'拡張の NP_x(A128) {np.mean([r["all_auc"] for r in npx_rows]):.4f}')
    pairs = [(c, 'NP') for c in CONFIGS] + [('ESN_rm_NP', 'ESN_os_NP')]
    dd, _ = s39.diffs({**outs, 'NP': ref}, pairs, meta, sp, n_boot, '主 120件')
    ddx, _ = s39.diffs({**outs3, 'NP': {'S': Snp3, 'seed': npx_rows}}, pairs, m, sp3, n_boot, '拡張 225件')
    dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    crow = []
    for c in CONFIGS:
        rho = pd.Series(np.nanmean(outs[c]['S'], (0, 1))).corr(pd.Series(np.nanmean(ref['S'], (0, 1))), method='spearman')
        rho3 = pd.Series(np.nanmean(outs3[c]['S'], (0, 1))).corr(pd.Series(np.nanmean(Snp3, (0, 1))), method='spearman')
        crow.append({'config': c, 'rho_main_vs_NP': rho, 'rho_ext_vs_NPx': rho3})
    cr = pd.DataFrame(crow)
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), index=False, encoding='utf-8-sig')
    log('\n[OOF スコアの相関(Spearman、記述)]\n' + cr.round(3).to_string(index=False))

    best = 3
    for c in CONFIGS:
        r0 = next(r for r in rows if r['config'] == c)
        d0 = dd[(dd.set == '主 120件') & (dd.comparison == f'{c} − NP')].iloc[0]
        k = 1 if (r0['p'] < 0.05 and d0.boot_q025 > 0) else (2 if r0['p'] < 0.05 else 3)
        best = min(best, k)
        log(f'[判定] {c}: 読み方{k}(p {r0["p"]:.4f}、{c} − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}])')
    log(f'[判定] まとめ: 読み方{best}')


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

    t0 = time.time()
    log(f'A133({args.part})  numpy {np.__version__}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-156')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
