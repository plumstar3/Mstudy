"""
A113(AEXP-113): ENS3 = NP + MIL_GB + TDA_NP の予測の平均を、新しい分割・同じ置換で3手法とも学習し直して評価する
(Q-134、探索(事後)。計算の前に plan_queue.md に記入)。

  分割      make_splits(y, muniCd, 5, 20, 40)(乱数 40〜59。分割 0〜19・20〜39 は A112 で実現値を見たので使わない)
  置換      1000回、市町村×年の中、default_rng([134, i])。3手法で同じ並べ方
  NP        段階39 と同じ MiniRocket → Ridge(A039 の fold_job に重み1)、カーネルの乱数 0〜9
  MIL_GB    A108 の fold_job のまま
  TDA_NP    A110 の fold_job のまま
  組み合わせ 各テスト fold・各行(観測・置換)で手法ごとに決定関数を z 化(テスト fold の中の平均と SD、ラベルなし)して等しい重みで平均。
            NP の乱数 k ごとに ENS3_k、全体 AUC = 乱数ごとの fold 平均 AUC の平均、帰無 = 置換ごとに乱数の平均
  差        ENS3 − NP(主)、ENS3 − MIL_GB・ENS3 − TDA_NP(参考)。市町村単位のクラスターブートストラップ2000回(ペア合算)
  確認      (a) 120件・多収61 (b) 分割 0〜19・置換なしで NP 乱数0・MIL_GB・TDA_NP が保存値と合い、ENS3 が A112 の実現値 0.68985 と ±0.001
            (c) 置換は市町村×年の中だけ

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A113/run_A113.py --part trial   (置換20・ブートストラップ100・NP は乱数0だけ)
  venv_rocket/Scripts/python auto/stages/A113/run_A113.py --part main    (置換1000・ブートストラップ2000・NP は乱数0〜9)
出力: rocket/auto/outputs/A113/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A108', 'A110'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A108 as a108  # noqa: E402
import run_A110 as a110  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A113')
SPLIT_SEED0 = 40
A112_ENS = 0.6898467942885964
COMPS = ['NP', 'MIL_GB', 'TDA_NP']


def cached(out_dir, name, tag, fn):
    part = os.path.join(out_dir, f'partial_{name}.pkl')
    if os.path.exists(part):
        sv = pickle.load(open(part, 'rb'))
        if sv['tag'] == tag:
            return sv['res'], 0.0
    t0 = time.time()
    res = fn()
    pickle.dump({'tag': tag, 'res': res}, open(part, 'wb'))
    return res, time.time() - t0


def run_np(X3, y, sp, PI, seeds, out_dir, name, log):
    """NP の決定関数。戻り値: 乱数 → fold ごとの (P+1, n_te)。"""
    out = {}
    for seed in seeds:
        def fn():
            feats = s6.fold_features('minirocket', seed, X3, sp)
            res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, np.ones(len(y)), PI, 1)
                                              for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
            dev = max(x[2] for x in res)
            ok = all(x[3] for x in res)
            if dev > 1e-6 or not ok:
                raise SystemExit(f'NP 乱数{seed}: sklearn と一致しない({dev:.2e}, {ok})。止めて報告する')
            return {'dec': [x[0] for x in res], 'alpha_max': float(np.mean([np.isclose(x[1][0], s6.BASE_ALPHAS[-1]) for x in res]))}
        out[seed], t = cached(out_dir, f'{name}_s{seed}', {'seed': seed, 'P': len(PI), 'n': len(y), 'name': name}, fn)
        log(f'    NP 乱数{seed}: {t:.0f} 秒(0 は途中結果の読み込み)、alpha 上限 {out[seed]["alpha_max"]:.2f}')
    return out


def run_simple(job, args_fn, sp, tag, out_dir, name, log):
    res, t = cached(out_dir, name, tag, lambda: Parallel(n_jobs=s13.N_JOBS)(delayed(job)(*args_fn(tr, te)) for r, f, tr, te in sp))
    log(f'    {name}: {t:.0f} 秒(0 は途中結果の読み込み)')
    return res


def zrows(d):
    sd = d.std(axis=1, keepdims=True)
    return np.where(sd > 0, (d - d.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0), 0.0), int((sd == 0).sum())


def fold_aucs(decs, Yall, sp):
    """decs: fold ごとの (P+1, n_te)。戻り値: AUC (n_fold, P+1)、bacc (n_fold, P+1)、観測のスコア (20, 120)。"""
    m = Yall.shape[0]
    A = np.full((len(sp), m), np.nan)
    Bc = np.full((len(sp), m), np.nan)
    S = np.full((s6.N_REPEATS, Yall.shape[1]), np.nan)
    for j, ((r, f, tr, te), d) in enumerate(zip(sp, decs)):
        Yte = Yall[:, te]
        A[j] = [a39.auc_or_nan(Yte[i], d[i]) for i in range(m)]
        Bc[j] = a39.bacc_rows(d, Yte)
        S[r, te] = d[0]
    return A, Bc, S


def ens_decs(parts):
    """parts: 手法ごとの fold ごとの (P+1, n_te)。z 化して平均。"""
    out, nzero = [], 0
    for ds in zip(*parts):
        zs = []
        for d in ds:
            z, k = zrows(np.asarray(d, float))
            zs.append(z)
            nzero += k
        out.append(np.mean(zs, axis=0))
    return out, nzero


def evaluate_split(F_tda, Fm, bag, X3, y, sp, PI, seeds, out_dir, tag, log):
    Yall = np.vstack([y, y[PI]]) if len(PI) else y[None, :]
    log(f'  [{tag}] NP')
    npd = run_np(X3, y, sp, PI, seeds, out_dir, f'NP_{tag}', log)
    log(f'  [{tag}] MIL_GB・TDA_NP')
    mil = run_simple(a108.fold_job, lambda tr, te: ('MIL_GB', Fm, bag, tr, te, Yall), sp,
                     {'P': len(PI), 'n': len(y), 'feats': a108.FEATS, 'n_inst': len(bag)}, out_dir, f'MIL_GB_{tag}', log)
    tda = run_simple(a110.fold_job, lambda tr, te: (F_tda, tr, te, Yall), sp,
                     {'P': len(PI), 'n': len(y), 'feats': a110.FEAT_NAMES}, out_dir, f'TDA_NP_{tag}', log)
    R = {}
    # 部品
    per_np = [fold_aucs(npd[s]['dec'], Yall, sp) for s in seeds]
    R['NP'] = {'A': np.stack([x[0] for x in per_np]), 'B': np.stack([x[1] for x in per_np]),
               'S': np.stack([x[2] for x in per_np]),
               'alpha_max': np.mean([npd[s]['alpha_max'] for s in seeds])}
    for nm, ds in (('MIL_GB', mil), ('TDA_NP', tda)):
        A, Bc, S = fold_aucs(ds, Yall, sp)
        R[nm] = {'A': A[None], 'B': Bc[None], 'S': S[None]}
    # ENS3(NP の乱数ごと)
    per_e, nz = [], 0
    for s in seeds:
        e, k = ens_decs([npd[s]['dec'], mil, tda])
        nz += k
        per_e.append(fold_aucs(e, Yall, sp))
    R['ENS3'] = {'A': np.stack([x[0] for x in per_e]), 'B': np.stack([x[1] for x in per_e]),
                 'S': np.stack([x[2] for x in per_e])}
    log(f'  [{tag}] z 化で SD = 0 だった行(fold × 行 × 手法、z = 0 にした数): {nz}')
    for nm in R:
        A = R[nm]['A']                      # (n_seed, n_fold, P+1)
        R[nm]['auc_seed'] = np.nanmean(A[:, :, 0], axis=1)
        R[nm]['auc'] = float(R[nm]['auc_seed'].mean())
        R[nm]['bacc'] = float(np.nanmean(R[nm]['B'][:, :, 0], axis=1).mean())
        if A.shape[2] > 1:
            R[nm]['null'] = np.nanmean(A[:, :, 1:], axis=1).mean(0)
    return R


def evaluate(log, out_dir, P, n_boot, seeds):
    s6.N_JOBS = s13.N_JOBS
    Fm, bag, E, meta = a108.build_instances(log)
    m39 = pd.read_csv(os.path.join(a110.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok_a = (len(meta) == 120 and int(meta.y.sum()) == 61 and np.array_equal(meta.field_id.values, m39.field_id.values)
            and np.array_equal(meta.year.values, m39.year.values) and np.array_equal(meta.y.values, m39.y.values))
    log(f'  確認 (a) 件数 120・多収 61・MIL の袋の順が段階39 の meta と同じ: {ok_a}')
    if not ok_a:
        raise SystemExit('件数・クラス・順が想定と違う。止めて報告する')
    meta = m39
    y = meta.y.values.astype(int)
    X3 = np.load(os.path.join(a110.D39, 'NP_X.npy'))
    assert X3.shape == (120, 1, 59)
    F_tda = a110.tda_features(X3[:, 0, :].astype(np.float64), log, 'TDA_NP')

    # 確認 (b): 分割 0〜19・置換なし
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    R0 = evaluate_split(F_tda, Fm, bag, X3, y, sp0, np.zeros((0, 120), int), list(range(10)), out_dir, 'sp0', log)
    ref_np0 = a39.load_ref([0])['seed'][0]['all_auc']
    sm108 = pd.read_csv(os.path.join(AO, 'A108', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    sm110 = pd.read_csv(os.path.join(AO, 'A110', 'summary.csv'), encoding='utf-8-sig').set_index('config')
    chk = [('NP 乱数0', R0['NP']['auc_seed'][0], ref_np0, 1e-9),
           ('MIL_GB', R0['MIL_GB']['auc'], float(sm108.loc['MIL_GB', 'auc']), 1e-3),
           ('TDA_NP', R0['TDA_NP']['auc'], float(sm110.loc['TDA_NP', 'auc']), 1e-3),
           ('ENS3(乱数0〜9)', R0['ENS3']['auc'], A112_ENS, 1e-3)]
    ok_b = True
    for nm, v, ref, tol in chk:
        ok = abs(v - ref) <= tol
        ok_b &= ok
        log(f'  確認 (b) 分割 0〜19 の {nm}: {v:.6f}(保存値 {ref:.6f}、差 {v - ref:+.2e}、許容 {tol:g}): {ok}')
    if not ok_b:
        raise SystemExit('保存値を再現できない。止めて記録する')

    # 新しい分割
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'主 120件(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    sp20 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 20)
    allte = lambda s: {tuple(np.sort(x[3])) for x in s}  # noqa: E731
    log(f'  確認 分割 40〜59 のテスト fold のうち、分割 0〜19 / 20〜39 のどこかと同じもの: '
        f'{len(allte(sp) & allte(sp0))} / {len(allte(sp) & allte(sp20))}(全 {len(allte(sp))} 種類)')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(120), g, np.random.default_rng([134, i])) for i in range(P)]).reshape(P, 120)
    ok_c = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    log(f'  確認 (c) 置換は市町村×年の中だけで並べ替える(全 {P} 回): {ok_c}')
    if not ok_c:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')

    t0 = time.time()
    R = evaluate_split(F_tda, Fm, bag, X3, y, sp, PI, seeds, out_dir, 'sp40', log)
    log(f'  本番の計算 {time.time() - t0:.0f} 秒')

    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    nref = len(seeds)
    res_b, rows = {}, []
    for nm in ['ENS3'] + COMPS:
        Sx = R[nm]['S']
        if Sx.shape[0] == 1:
            Sx = np.repeat(Sx, nref, axis=0)
        res_b[nm] = {'S': Sx, 'seed': [{'all_auc': R[nm]['auc']}]}
        C, Nn = s27.pair_sums(Sx, meta, sp)
        null = R[nm]['null']
        p = (int(np.sum(null >= R[nm]['auc'])) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'config': nm, 'role': '主(探索(事後))' if nm == 'ENS3' else '部品(既存の信号の再確認、参考)',
                     'split_seed0': SPLIT_SEED0, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}' if nm in ('ENS3', 'NP') else '-',
                     'auc': R[nm]['auc'], 'seed_min': R[nm]['auc_seed'].min(), 'seed_max': R[nm]['auc_seed'].max(),
                     'bacc': R[nm]['bacc'], 'n_perm': P, 'null_mean': float(np.nanmean(null)),
                     'auc_null_q95': float(np.nanquantile(null, .95)), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                     'p_lt_005': p < 0.05, 'W_pooled': (C * same).sum() / (Nn * same).sum(),
                     'B_pooled': (C * between).sum() / (Nn * between).sum(),
                     'alpha_at_max': R[nm].get('alpha_max', np.nan)})
        np.save(os.path.join(out_dir, f'null_{nm}_sp40.npy'), null)
        np.save(os.path.join(out_dir, f'scores_{nm}_sp40.npy'), R[nm]['S'])
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.drop(columns=['role']).round(4).to_string(index=False))

    pairs = [('ENS3', 'NP'), ('ENS3', 'MIL_GB'), ('ENS3', 'TDA_NP')]
    dd, _ = s39.diffs(res_b, pairs, meta, sp, n_boot, f'主 120件(分割 {SPLIT_SEED0}〜{SPLIT_SEED0 + 19})')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))

    # 記述: 置換の帰無での ENS3 − NP の差の分布(同じ置換どうし)
    dn = R['ENS3']['null'] - R['NP']['null']
    log(f'\n[記述] 置換の帰無での ENS3 − NP の fold 平均 AUC の差: 平均 {dn.mean():+.4f}、SD {dn.std():.4f}、'
        f'観測 {R["ENS3"]["auc"] - R["NP"]["auc"]:+.4f}(帰無の中の上側の割合 {(dn >= R["ENS3"]["auc"] - R["NP"]["auc"]).mean():.3f})')
    Sm = pd.DataFrame({nm: R[nm]['S'].mean(axis=(0, 1)) for nm in ['ENS3'] + COMPS})
    cr = Sm.corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman、乱数・繰り返しの平均のスコア)]\n' + cr.round(3).to_string())
    ps = pd.DataFrame({'seed': seeds, 'ENS3': R['ENS3']['auc_seed'], 'NP': R['NP']['auc_seed']})
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC]\n' + ps.round(4).to_string(index=False))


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
    log(f'A113({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-134')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100, [0])
    else:
        evaluate(log, out_dir, 1000, 2000, list(range(10)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
