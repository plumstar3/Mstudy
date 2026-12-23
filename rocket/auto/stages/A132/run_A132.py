"""
A132(AEXP-132): Hydra 単体(競合する畳み込みカーネルの数え上げ)を自作して NP で
(Q-155、事前に決定。設定と読み方は計算の前に plan_queue.md の Q-155 に記入)。

  HY_NP  NP(120, 1, 59)→ Hydra(k = 8、g = 64、長さ9、dilation 1・2・4、半分の群は1次差分、
         最大の soft・最小の hard、クリップなし、3,072特徴)→ StandardScaler(with_mean=False)
         → RidgeClassifierCV(alphas = logspace(−3, 3, 10) × n_train)。カーネルの乱数 0〜9
  主     make_splits(y, muniCd, 5, 20, 0)、置換1000回(市町村×年の中、default_rng([155, i]))
  拡張   225件(A092)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回(default_rng([1155, i]))
  記述   HY − NP(段階39 の NP / A128 の NP_x、市町村単位のクラスターブートストラップ2000回、ペア合算)、
         OOF スコアの NP との Spearman、alpha の張り付き、拡張の120件側・105件側
根拠: Dempster, Schmidt & Webb, arXiv:2203.13652 の 3.1〜3.3 節(本文)。
Hydra の変換はデータから何も学ばないので、乱数ごとに全件で1回計算し、尺度合わせと分類器だけを学習 fold で fit する。
分類器は A039 の fold_job(wridge_batch、重み1 = 重みなし)で観測と置換をまとめて解き、sklearn と一致を確認する。
実行(rocket/ から、venv_rocket):
  venv_rocket/Scripts/python auto/stages/A132/run_A132.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A132/run_A132.py --part main
出力: rocket/auto/outputs/A132/(試運転は trial/)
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

s39, s6, s13 = a39.s39, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A132')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
K, G, KLEN = 8, 64, 9
BASE_ALPHAS = a39.BASE_ALPHAS


def hydra_features(X, seed):
    """Hydra の変換(論文 3.2・3.3 節の既定値)。X: (n, 1, L)。戻り値 (n, d × G × K × 2)。"""
    rng = np.random.default_rng(seed)
    x = X[:, 0, :].astype(float)
    dx = np.diff(x, axis=1)
    L = x.shape[1]
    dils = [2 ** i for i in range(10) if (KLEN - 1) * 2 ** i + 1 <= L]
    feats = []
    ar = np.arange(K)
    for d in dils:
        W = rng.standard_normal((G, K, KLEN))
        W -= W.mean(-1, keepdims=True)
        W /= np.abs(W).sum(-1, keepdims=True)
        for h, z in enumerate((x, dx)):
            Wh = W[h * G // 2:(h + 1) * G // 2]
            p = (KLEN // 2) * d
            zp = np.pad(z, ((0, 0), (p, p)))
            idx = np.arange(z.shape[1])[:, None] + d * np.arange(KLEN)[None, :]
            out = np.einsum('ntj,gkj->ngkt', zp[:, idx], Wh)          # (n, G/2, K, T)
            amax, vmax, amin = out.argmax(2), out.max(2), out.argmin(2)  # (n, G/2, T)
            soft = ((amax[..., None] == ar) * vmax[..., None]).sum(2)   # (n, G/2, K)
            hard = (amin[..., None] == ar).sum(2)
            feats += [soft.reshape(len(x), -1), hard.reshape(len(x), -1).astype(float)]
    return np.hstack(feats), dils


def run_config(nm, X, meta, sp, seeds, PI, log, out_dir):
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
    for si, seed in enumerate(seeds):
        t0 = time.time()
        F, dils = hydra_features(X, seed)
        if si == 0:
            log(f'    {nm}: dilation {dils}、特徴量 {F.shape[1]}、定数の列 {int((F.std(0) == 0).sum())}')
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


def judge(out, P):
    obs = float(np.mean([r['all_auc'] for r in out['seed']]))
    null = out['null'][:, 1]
    p = (int(np.sum(null >= obs)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    return {'auc': obs, 'seed_min': min(r['all_auc'] for r in out['seed']),
            'seed_max': max(r['all_auc'] for r in out['seed']),
            'bacc': float(np.mean([r['all_bacc'] for r in out['seed']])),
            'null_mean': null.mean(), 'null_q95': np.quantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
            'p_lt_005': p < 0.05, 'n_perm': P,
            'alpha_at_max': float(np.mean([r['alpha_at_max'] for r in out['seed']])),
            'alpha_at_max_perm': float(np.mean([r['alpha_at_max_perm'] for r in out['seed']]))}


def run(log, out_dir, seeds, P, n_boot):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values.astype(int)
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    overlap_check(meta.muniCd.values, sp, log, '主')

    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    if len(m) != 225 or int(m.y.sum()) != 114 or not np.array_equal(X3[:120], X):
        raise SystemExit('拡張の225件が想定と違う。止めて報告する')
    y3 = m.y.values.astype(int)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    overlap_check(m.muniCd.values, sp3, log, '拡張')

    PI = perms(meta.muniyear.to_numpy(dtype=str), 120, P, 155, log, '主')
    PI3 = perms(m.muniyear.to_numpy(dtype=str), 225, P, 1155, log, '拡張')

    log('\n[主 120件]')
    out = run_config('HY_NP', X, meta, sp, seeds, PI, log, out_dir)
    log('\n[拡張 225件]')
    out3 = run_config('HY_NP_x', X3, m, sp3, seeds, PI3, log, out_dir)

    rows = [dict(eval='主 120件', config='HY_NP', **judge(out, P)),
            dict(eval='拡張 225件', config='HY_NP_x', **judge(out3, P))]
    src = m.src.values
    Snp3 = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[:len(seeds)]
    for sub in ('main120', 'hold105'):
        for nm, SS in (('HY', out3['S']), ('NPx', Snp3)):
            rows[1][f'{nm}_{sub}_side'] = float(np.mean([np.nanmean(
                [a39.auc_or_nan(y3[te[src[te] == sub]], SS[si, r, te[src[te] == sub]]) for r, f, tr, te in sp3])
                for si in range(len(seeds))]))
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(p は補正前、置換は市町村×年の中)]\n' + sm.round(4).T.to_string())

    ref = a39.load_ref(seeds)
    npx_rows = [{'all_auc': float(np.nanmean([a39.auc_or_nan(y3[te], Snp3[si, r, te]) for r, f, tr, te in sp3]))}
                for si in range(len(seeds))]
    log(f'  NP(段階39、乱数 {seeds[0]}〜{seeds[-1]})の保存済み AUC {np.mean([r["all_auc"] for r in ref["seed"]]):.4f}、'
        f'拡張の NP_x(A128) {np.mean([r["all_auc"] for r in npx_rows]):.4f}')
    pairs = [('HY_NP', 'NP')]
    dd, _ = s39.diffs({'HY_NP': out, 'NP': ref}, pairs, meta, sp, n_boot, '主 120件')
    ddx, _ = s39.diffs({'HY_NP': out3, 'NP': {'S': Snp3, 'seed': npx_rows}}, pairs, m, sp3, n_boot, '拡張 225件')
    dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    rho = pd.Series(np.nanmean(out['S'], (0, 1))).corr(pd.Series(np.nanmean(ref['S'], (0, 1))), method='spearman')
    rho3 = pd.Series(np.nanmean(out3['S'], (0, 1))).corr(pd.Series(np.nanmean(Snp3, (0, 1))), method='spearman')
    log(f'\n[OOF スコアの相関(Spearman、記述)] 主 HY と NP {rho:.3f}、拡張 HY_x と NP_x {rho3:.3f}')
    pd.DataFrame([{'set': '主 120件', 'rho_HY_NP': rho}, {'set': '拡張 225件', 'rho_HY_NP': rho3}]).to_csv(
        os.path.join(out_dir, 'score_corr_spearman.csv'), index=False, encoding='utf-8-sig')

    r0 = rows[0]
    d0 = dd[dd.set == '主 120件'].iloc[0]
    if r0['p'] < 0.05 and d0.boot_q025 > 0:
        msg = '読み方1: Hydra の数え上げで NP より良い'
    elif r0['p'] < 0.05:
        msg = '読み方2: 信号はあるが NP との順位は決まらない'
    else:
        msg = '読み方3: 既定値の Hydra 単体では偶然以上と言えない'
    log(f'\n[判定] {msg}(HY_NP p {r0["p"]:.4f}、HY − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}])')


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
    log(f'A132({args.part})  numpy {np.__version__}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-155')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
