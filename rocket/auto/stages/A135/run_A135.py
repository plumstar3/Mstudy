"""
A135(AEXP-135): 器の切り分け。A133 の ESN_rm と A132 の Hydra を、学習 fold の中で主成分20個に縮めて LR に
(Q-157、事前に決定。設定と読み方は計算の前に plan_queue.md の Q-157 に記入)。

  器 PCA20-LR  学習 fold で StandardScaler(中心化あり)→ PCA(20、svd_solver='full')→ StandardScaler
               → LogisticRegression(L2、C = 1、切片は罰則なし)。スコアは決定関数
  ESN_pca      A133 の ESN_rm_NP(5,700特徴、リザバーの乱数0〜9)→ PCA20-LR
  HY_pca       A132 の HY_NP(3,072特徴、カーネルの乱数0〜9)→ PCA20-LR
  主           make_splits(y, muniCd, 5, 20, 0)、置換1000回は Ridge 版と同じ並べ方(ESN [156, i]、HY [155, i])
  拡張         225件(A092)、make_splits(y225, muniCd225, 5, 20, 0)、置換1000回(ESN [1156, i]、HY [1155, i])
  記述         器の対照 NP_pca(段階39 と同じ fold ごとの MiniRocket → PCA20-LR、観測のみ)、
               依頼以降の高次元 → Ridge の設定の alpha の張り付きと AUC の表(保存済みの summary.csv から)
LR は観測と置換のラベルをまとめて Newton 法で解き、sklearn と照合する。変換はラベルを使わない。
実行(rocket/ から、venv_rocket):
  venv_rocket/Scripts/python auto/stages/A135/run_A135.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A135/run_A135.py --part main
出力: rocket/auto/outputs/A135/(試運転は trial/)
"""
import os
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import glob  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A132', 'A133'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A132 as a132  # noqa: E402
import run_A133 as a133  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s6, s13 = a39.s39, a39.s6, a39.s13
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A135')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
NPC, C_LR = 20, 1.0
# 表現の名前 → (Ridge 版の名前, 段階, 置換の乱数 主, 拡張)
CONFIGS = {'ESN_pca': ('ESN_rm_NP', 'A133', 156, 1156), 'HY_pca': ('HY_NP', 'A132', 155, 1155)}


def newton_lr(Z, Y, C=C_LR, tol=1e-10, max_iter=100):
    """L2 ロジスティック回帰(切片は罰則なし)を全ラベルまとめて Newton 法で。Z: (n, d)、Y: (M, n)。戻り値 W: (M, d + 1)。"""
    n, d = Z.shape
    Za = np.c_[Z, np.ones(n)]
    r = np.r_[np.ones(d), 0.0]
    W = np.zeros((Y.shape[0], d + 1))
    for it in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(W @ Za.T)))
        g = C * (p - Y) @ Za + W * r
        H = C * np.einsum('mn,ni,nj->mij', p * (1 - p), Za, Za) + np.diag(r)[None]
        step = np.linalg.solve(H, g[..., None])[..., 0]
        W -= step
        if np.abs(step).max() < tol:
            return W, it + 1
    raise SystemExit(f'Newton 法が {max_iter} 回で収束しない。止めて報告する')


def device(Ftr, Fte):
    sc = StandardScaler().fit(Ftr)
    pca = PCA(n_components=NPC, svd_solver='full').fit(sc.transform(Ftr))
    Ttr, Tte = pca.transform(sc.transform(Ftr)), pca.transform(sc.transform(Fte))
    sc2 = StandardScaler().fit(Ttr)
    return sc2.transform(Ttr), sc2.transform(Tte), float(pca.explained_variance_ratio_.sum())


def fold_job(F, tr, te, y, PI, n_check, F_te=None):
    """F_te があれば(fold ごとの変換)F は学習側、F_te はテスト側。"""
    Ftr, Fte = (F[tr], F[te]) if F_te is None else (F, F_te)
    Ztr, Zte, ev = device(Ftr, Fte)
    Yall = np.vstack([y[tr], y[PI][:, tr]]) if len(PI) else y[tr][None]
    W, n_it = newton_lr(Ztr, Yall)
    dec = W[:, :-1] @ Zte.T + W[:, -1:]
    max_dev = 0.0
    for j in range(min(n_check, len(Yall))):
        sk = LogisticRegression(C=C_LR, tol=1e-10, max_iter=10000).fit(Ztr, Yall[j])
        d_sk = sk.decision_function(Zte)
        max_dev = max(max_dev, float(np.abs(d_sk - dec[j]).max() / (np.abs(d_sk).max() + 1e-12)))
    return dec, ev, max_dev, n_it


def collect(nm, res, sp, y, P, seed, si, S):
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    Yall = np.vstack([y, y[PI_cache[nm]]]) if P else y[None]
    for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, res)):
        S[si, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.nan, 'alpha_at_max_perm': np.nan,
           'max_rel_dev_vs_sklearn': max(x_[2] for x_ in res), 'pca_ev_mean': float(np.mean([x_[1] for x_ in res])),
           'newton_iter_max': int(max(x_[3] for x_ in res))}
    null = np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)] if P else np.zeros((0, 2))
    return row, null


PI_cache = {}


def run_config(nm, Fs, meta, sp, seeds, PI, log, out_dir):
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'seeds': seeds, 'P': len(PI), 'n': len(meta)}
    PI_cache[nm] = PI
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, rows = [], []
    for si, (seed, F) in enumerate(zip(seeds, Fs)):
        t0 = time.time()
        n_check = 3 if si == 0 else 1
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(F, tr, te, y, PI, n_check) for r, f, tr, te in sp)
        row, null = collect(nm, res, sp, y, P, seed, si, S)
        if row['max_rel_dev_vs_sklearn'] > 1e-5:
            raise SystemExit(f'{nm} 乱数{seed}: sklearn と一致しない({row["max_rel_dev_vs_sklearn"]:.2e})。止めて報告する')
        rows.append(row)
        nulls.append(null)
        log(f'    {nm} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  主成分20の説明分散 '
            f'{row["pca_ev_mean"]:.3f}  sklearn との最大相対差 {row["max_rel_dev_vs_sklearn"]:.1e}・Newton 最大 '
            f'{row["newton_iter_max"]} 回  [{time.time() - t0:.0f}s]')
    null = np.mean(np.stack(nulls), 0) if P else np.zeros((0, 2))
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    np.save(os.path.join(out_dir, f'scores_{nm}.npy'), S)
    out = {'S': S, 'seed': rows, 'null': null}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def np_pca_control(X, meta, sp, seeds, log, out_dir):
    """器の対照: 段階39 と同じ fold ごとの MiniRocket 特徴 → PCA20-LR(観測のみ)。"""
    part = os.path.join(out_dir, 'partial_NP_pca.pkl')
    tag = {'seeds': seeds, 'n': len(meta)}
    PI_cache['NP_pca'] = np.zeros((0, len(meta)), int)
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log('\n[NP_pca] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    rows = []
    for si, seed in enumerate(seeds):
        t0 = time.time()
        feats = Parallel(n_jobs=s13.N_JOBS)(delayed(s6._one_fold)('minirocket', seed, X, tr, te) for r, f, tr, te in sp)
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(Ftr, tr, te, y, PI_cache['NP_pca'], 1 if si == 0 else 0, Fte)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        row, _ = collect('NP_pca', res, sp, y, 0, seed, si, S)
        rows.append(row)
        log(f'    NP_pca 乱数{seed}: 全体 AUC {row["all_auc"]:.4f}  主成分20の説明分散 {row["pca_ev_mean"]:.3f}  '
            f'sklearn との最大相対差 {row["max_rel_dev_vs_sklearn"]:.1e}  [{time.time() - t0:.0f}s]')
    out = {'S': S, 'seed': rows, 'null': np.zeros((0, 2))}
    np.save(os.path.join(out_dir, 'scores_NP_pca.npy'), S)
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def ridge_check(X, meta, sp, log):
    """確認: 乱数0 の変換を A132・A133 の Ridge の器にかけ、保存済みの乱数0 の観測と一致するか。"""
    y = meta.y.values
    dist = np.ones(len(y))
    PI0 = np.zeros((0, len(y)), int)
    F_esn, _ = a133.esn_features(X, 0)
    F_hy, _ = a132.hydra_features(X, 0)
    for nm, F, st in (('ESN_rm_NP', F_esn['ESN_rm_NP'], 'A133'), ('HY_NP', F_hy, 'A132')):
        feats = []
        for r, f, tr, te in sp:
            sc = StandardScaler(with_mean=False).fit(F[tr])
            feats.append((sc.transform(F[tr]), sc.transform(F[te])))
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, dist, PI0, 0)
                                          for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
        auc = np.nanmean([a39.auc_or_nan(y[te], d[0][0]) for (r, f, tr, te), d in zip(sp, res)])
        saved = pickle.load(open(os.path.join(AO, st, f'partial_{nm}.pkl'), 'rb'))['out']['seed'][0]['all_auc']
        ok = abs(auc - saved) < 1e-9
        log(f'  確認 {nm} 乱数0 を Ridge の器で: {auc:.6f}(保存値 {saved:.6f}) 一致 {ok}')
        if not ok:
            raise SystemExit('Ridge 版の再現が合わない。止めて報告する')


def alpha_table(log, out_dir):
    """依頼(2026-12-17)以降の段階(A091〜A134)の summary.csv から、alpha の張り付きと AUC(計算なし)。"""
    rows = []
    for f in sorted(glob.glob(os.path.join(AO, 'A*', 'summary.csv'))):
        st = os.path.basename(os.path.dirname(f))
        if not (91 <= int(st[1:]) <= 134):
            continue
        d = pd.read_csv(f, encoding='utf-8-sig')
        if not {'alpha_at_max', 'auc'} <= set(d.columns):
            continue
        for _, r in d.iterrows():
            rows.append({'stage': st, 'eval': r.get('eval', '主 120件'), 'config': r.get('config', ''),
                         'auc': r['auc'], 'p': r.get('p', np.nan), 'alpha_at_max': r['alpha_at_max'],
                         'alpha_at_max_perm': r.get('alpha_at_max_perm', np.nan)})
    t = pd.DataFrame(rows)
    # NP の参照行(p が無い保存値)は段階ごとに繰り返し出るので1つにまとめる
    t = t.assign(_k=t.auc.round(4)).drop_duplicates(subset=['eval', 'config', '_k']).drop(columns='_k')
    t.to_csv(os.path.join(out_dir, 'alpha_table.csv'), index=False, encoding='utf-8-sig')
    log('\n[依頼以降の高次元 → Ridge の設定の alpha の張り付きと AUC(保存済みの summary.csv、記述)]\n'
        + t.round(3).to_string(index=False))
    m = t[t['eval'].astype(str).str.startswith('主')].dropna(subset=['alpha_at_max'])
    if len(m) > 2:
        log(f'  主の評価 {len(m)} 設定で alpha 上限の割合と AUC の Spearman: '
            f'{m.alpha_at_max.corr(m.auc, method="spearman"):+.3f}')


def run(log, out_dir, seeds, P, n_boot):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    y = meta.y.values.astype(int)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    a132.overlap_check(meta.muniCd.values, sp, log, '主')
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    if len(m) != 225 or int(m.y.sum()) != 114 or not np.array_equal(X3[:120], X):
        raise SystemExit('拡張の225件が想定と違う。止めて報告する')
    y3 = m.y.values.astype(int)
    sp3 = make_splits(y3, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    a132.overlap_check(m.muniCd.values, sp3, log, '拡張')

    log('\n[確認: 変換の再現]')
    ridge_check(X, meta, sp, log)

    log('\n[変換(ラベルを使わない)]')
    Fs = {'ESN_pca': [], 'HY_pca': []}
    Fs3 = {'ESN_pca': [], 'HY_pca': []}
    for seed in seeds:
        for XX, D in ((X, Fs), (X3, Fs3)):
            F, _ = a133.esn_features(XX, seed)      # ρ と ridge の照合は esn_features の中で確認
            D['ESN_pca'].append(F['ESN_rm_NP'])
            D['HY_pca'].append(a132.hydra_features(XX, seed)[0])
    log(f'  特徴量の数 ESN {Fs["ESN_pca"][0].shape[1]}・HY {Fs["HY_pca"][0].shape[1]}(乱数 {seeds[0]}〜{seeds[-1]})')

    outs, outs3, rows = {}, {}, []
    for c, (rn, st, b1, b2) in CONFIGS.items():
        PI = a132.perms(meta.muniyear.to_numpy(dtype=str), 120, P, b1, log, f'{c} 主')
        PI3 = a132.perms(m.muniyear.to_numpy(dtype=str), 225, P, b2, log, f'{c} 拡張')
        log(f'\n[主 120件] {c}')
        outs[c] = run_config(c, Fs[c], meta, sp, seeds, PI, log, out_dir)
        log(f'\n[拡張 225件] {c}')
        outs3[c] = run_config(c + '_x', Fs3[c], m, sp3, seeds, PI3, log, out_dir)
        rows.append(dict(eval='主 120件', config=c, **a132.judge(outs[c], P)))
        rows.append(dict(eval='拡張 225件', config=c + '_x', **a132.judge(outs3[c], P)))

    log('\n[器の対照 NP_pca(観測のみ)]')
    ctl = np_pca_control(X, meta, sp, seeds, log, out_dir)

    src = m.src.values
    Snp3 = np.load(os.path.join(AO, 'A128', 'scores_NP_ext.npy'))[:len(seeds)]
    for row in rows:
        if row['eval'] != '拡張 225件':
            continue
        SS = outs3[row['config'][:-2]]['S']
        for sub in ('main120', 'hold105'):
            row[f'{sub}_side'] = float(np.mean([np.nanmean(
                [a39.auc_or_nan(y3[te[src[te] == sub]], SS[si, r, te[src[te] == sub]]) for r, f, tr, te in sp3])
                for si in range(len(seeds))]))
    rows.append({'eval': '主 120件', 'config': 'NP_pca(器の対照、置換なし)',
                 'auc': float(np.mean([r['all_auc'] for r in ctl['seed']])),
                 'seed_min': min(r['all_auc'] for r in ctl['seed']), 'seed_max': max(r['all_auc'] for r in ctl['seed'])})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(p は補正前、置換は市町村×年の中)]\n' + sm.round(4).T.to_string())

    ref = a39.load_ref(seeds)
    npx_rows = [{'all_auc': float(np.nanmean([a39.auc_or_nan(y3[te], Snp3[si, r, te]) for r, f, tr, te in sp3]))}
                for si in range(len(seeds))]
    rid, rid3 = {}, {}
    for c, (rn, st, b1, b2) in CONFIGS.items():
        for D, suf in ((rid, ''), (rid3, '_x')):
            o = pickle.load(open(os.path.join(AO, st, f'partial_{rn}{suf}.pkl'), 'rb'))['out']
            D[rn] = {'S': o['S'][:len(seeds)], 'seed': o['seed'][:len(seeds)]}
    pairs = [(c, 'NP') for c in CONFIGS] + [(c, CONFIGS[c][0]) for c in CONFIGS] + [('NP_pca', 'NP')]
    dd, _ = s39.diffs({**outs, **rid, 'NP_pca': ctl, 'NP': ref}, pairs, meta, sp, n_boot, '主 120件')
    pairs3 = [(c, 'NP') for c in CONFIGS] + [(c, CONFIGS[c][0]) for c in CONFIGS]
    ddx, _ = s39.diffs({**outs3, **rid3, 'NP': {'S': Snp3, 'seed': npx_rows}}, pairs3, m, sp3, n_boot, '拡張 225件')
    dd = pd.concat([dd, ddx])
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算。拡張の「NP」は A128 の NP_x)]\n'
        + dd.round(4).to_string(index=False))

    crow = []
    for c, (rn, *_r) in CONFIGS.items():
        sc = pd.Series(np.nanmean(outs[c]['S'], (0, 1)))
        crow.append({'config': c, 'rho_vs_NP': sc.corr(pd.Series(np.nanmean(ref['S'], (0, 1))), method='spearman'),
                     'rho_vs_ridge_version': sc.corr(pd.Series(np.nanmean(rid[rn]['S'], (0, 1))), method='spearman')})
    cr = pd.DataFrame(crow)
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), index=False, encoding='utf-8-sig')
    log('\n[OOF スコアの相関(主、Spearman、記述)]\n' + cr.round(3).to_string(index=False))

    alpha_table(log, out_dir)

    best = 3
    for c in CONFIGS:
        r0 = next(r for r in rows if r['config'] == c)
        d0 = dd[(dd.set == '主 120件') & (dd.comparison == f'{c} − NP')].iloc[0]
        k = 1 if (r0['p'] < 0.05 and d0.boot_q025 > 0) else (2 if r0['p'] < 0.05 else 3)
        best = min(best, k)
        side = '(区間は下側 = NP より低い)' if d0.boot_q975 < 0 else ''
        log(f'[判定] {c}: 読み方{k}(p {r0["p"]:.4f}、{c} − NP の区間 [{d0.boot_q025:+.3f}, {d0.boot_q975:+.3f}]){side}')
    log(f'[判定] まとめ: 読み方{best}。対照 NP_pca {rows[-1]["auc"]:.4f}(0.60 未満なら読み方3 は切り分けにならない)')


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
    log(f'A135({args.part})  numpy {np.__version__}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-157')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
