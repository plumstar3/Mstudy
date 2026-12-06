"""
A055(AEXP-055): ラベルの無い圃場×年の NP で特徴量の空間を学ぶ(PCA)(Q-075、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120件)と、同じ作り方(AEXP-025 の build_theta・make_inputs)で作ったプールの NP
(field_year_labeled.csv の全件から 515 と120件を除き、開花後60日の窓がそろう件。ラベルは読まない)。
fold ごとに MiniRocket(乱数 s)→ StandardScaler(with_mean=False) を学習 fold の120件側だけで fit し、
  NP_pcU  主成分を「学習 fold の件 + テスト fold の市町村でないプールの件」で求める(主)
  NP_pcL  主成分を学習 fold の件だけで求める(参考、プールの効果を分ける対照)
上位 k 成分(k ∈ {5, 10, 20, 40}、学習 fold の中の内側の CV で選ぶ。置換の行ごとに選び直す)の得点で
RidgeClassifierCV(alphas = logspace(−3, 3, 10) × n_train、GCV)と同じ計算を A053 の核の形で解く。
置換は市町村×年の中の並べ替え default_rng([0, i])(段階13 の perm_sets と同じ)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A055/run_A055.py --part trial   (乱数0〜1・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A055/run_A055.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A055/(試運転は trial/)、プールの入力は rocket/auto/data/A055/
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A053'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A025'))
import run_A053 as a53  # noqa: E402
import run_A025 as a25  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a53.s39, a53.s38, a53.s6, a53.s13, a53.s27
D39 = a53.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A055')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A055')
BASE_ALPHAS = a53.BASE_ALPHAS
KS = [5, 10, 20, 40]
KMAX = max(KS)
VARS = ['U', 'L']
NAME = {'U': 'NP_pcU', 'L': 'NP_pcL'}


# ---------------------------------------------------------------- 入力
def build_pool(meta, log):
    lab = pd.read_csv(a25.LAB, encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ['flower_date', 'harvest_date']:
        lab[c] = pd.to_datetime(lab[c])
    lab['muniyear'] = lab.muniCd + '_' + lab.year.astype(str)
    lab = lab[lab.field_id != 515].reset_index(drop=True)
    # 120件: 保存済みの NP と一致すること
    thm, mm, _ = a25.build_theta(lab, lab[a25.MAIN_LABEL].notna())
    key = dict(zip(zip(mm.field_id, mm.year), range(len(mm))))
    idx = [key[(f, y)] for f, y in zip(meta.field_id, meta.year)]
    NPm, _ = a25.make_inputs(thm[idx])
    ok_np = np.array_equal(NPm, np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :])
    log(f'  確認0 120件の NP を作り直すと段階39 の NP_X.npy と一致: {ok_np}')
    if not ok_np:
        raise SystemExit('段階39 の NP と一致しない。止めて報告する')
    in120 = pd.Series(list(zip(lab.field_id, lab.year))).isin(set(zip(meta.field_id, meta.year))).values
    thp, mp, excl = a25.build_theta(lab, ~in120)
    NPp, _ = a25.make_inputs(thp)
    # 系列(窓の60日)がほかの件と全日同じ件は1つだけ残す(120件と同じものはプールから除く)
    w120 = {tuple(np.round(r, 12)) for r in thm[idx][:, 3:]}
    seen, keep, dup = set(), [], []
    for i, r in enumerate(thp[:, 3:]):
        t = tuple(np.round(r, 12))
        if t in w120 or t in seen:
            dup.append((int(mp.field_id[i]), int(mp.year[i])))
            continue
        seen.add(t)
        keep.append(i)
    mp = mp.loc[keep].reset_index(drop=True)
    NPp = NPp[keep]
    log(f'  プールの候補(120件以外) {int((~in120).sum())} 件 → 窓がそろう {len(thp)} 件(外した {len(excl)} 件: '
        f'{pd.Series([e[2].split(" ")[0] for e in excl]).value_counts().to_dict()})、系列が全日同じで除いた {len(dup)} 件 {dup}')
    lab_cols = ['label_muniyear_median', 'label_muniyear_median_min2', 'label_year_median']
    kind = np.where(mp.muniyear.isin(set(meta.muniyear)), '120件と同じ集団(中央の件など)',
                    np.where(mp['label_muniyear_median_min2'].notna(), '2〜3圃場の集団', 'ほか(1圃場の集団など)'))
    log(f'  プール {len(mp)} 件: 年 {mp.year.value_counts().sort_index().to_dict()}、市町村 {mp.muniCd.nunique()}'
        f'(うち120件と同じ市町村の件 {int(mp.muniCd.isin(set(meta.muniCd)).sum())})、'
        f'内訳(記述、ラベルは学習に使わない) {pd.Series(kind).value_counts().to_dict()}')
    log(f'  NP の0でない日の割合: 120件 {np.mean(NPm != 0):.3f} / プール {np.mean(NPp != 0):.3f}')
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'NP_pool_X.npy'), NPp[:, None, :])
    mp.drop(columns=[c for c in lab_cols if c in mp]).to_csv(os.path.join(NEW_DATA, 'pool_meta.csv'), index=False,
                                                             encoding='utf-8-sig')
    return NPp[:, None, :], mp


# ---------------------------------------------------------------- fold ごとの計算
def _pick(decs_k, best):
    """decs_k: (len(KS), m, n_te) → 行ごとに best の k。"""
    return decs_k[best, np.arange(decs_k.shape[1])]


def fold_job(seed, X, Xp, tr, te, pool_idx, Yall, y, mc, n_check):
    tf = make_pipeline(s6.Panel('minirocket', random_state=seed), StandardScaler(with_mean=False)).fit(X[tr])
    Ftr, Fte, Fp = tf.transform(X[tr]), tf.transform(X[te]), tf.transform(Xp[pool_idx])
    Ytr = Yall[:, tr]
    m = len(Yall)
    inner = make_splits(y[tr], mc[tr], 4, 1, 1)
    out = {}
    for var in VARS:
        B = np.vstack([Ftr, Fp]) if var == 'U' else Ftr
        mu = B.mean(0)
        _, sv, Vt = np.linalg.svd(B - mu, full_matrices=False)
        V = Vt[:KMAX].T
        Ztr, Zte = (Ftr - mu) @ V, (Fte - mu) @ V
        evr = np.cumsum(sv ** 2)[[k - 1 for k in KS]] / (sv ** 2).sum()
        # 内側の CV で k を選ぶ(行ごと)
        score = np.zeros((m, len(KS)))
        for ki, k in enumerate(KS):
            aucs = []
            for _, _, itr, ite in inner:
                dec, _, _ = a53.ridge_batch(Ztr[itr][:, :k], Ztr[ite][:, :k], Ytr[:, itr], BASE_ALPHAS * len(itr))
                aucs.append(a53.fold_auc(dec, Ytr[:, ite]))
            score[:, ki] = np.nanmean(np.stack(aucs, 1), 1)
        best = np.nan_to_num(score, nan=-np.inf).argmax(1)            # 同点は小さい k
        # 外側: 各 k で学習し、行ごとに選んだ k の決定関数
        alphas = BASE_ALPHAS * len(tr)
        decs, als = [], []
        for ki, k in enumerate(KS):
            dec, al, unsure = a53.ridge_batch(Ztr[:, :k], Zte[:, :k], Ytr, alphas)
            for j in np.flatnonzero(unsure):
                dec[j], al[j] = a53.sk_fit(Ztr[:, :k], Zte[:, :k], Ytr[j], alphas)
            decs.append(dec)
            als.append(al)
        decs, als = np.stack(decs), np.stack(als)
        dsel = _pick(decs, best)
        asel = als[best, np.arange(m)]
        max_dev, al_ok = 0.0, True
        for j in range(min(n_check, m)):
            k = KS[best[j]]
            d_sk, a_sk = a53.sk_fit(Ztr[:, :k], Zte[:, :k], Ytr[j], alphas)
            max_dev = max(max_dev, float(np.abs(d_sk - dsel[j]).max() / (np.abs(d_sk).max() + 1e-12)))
            al_ok &= bool(np.isclose(a_sk, asel[j]))
        out[var] = (dsel, best, np.isclose(asel / len(tr), BASE_ALPHAS[-1]), max_dev, al_ok, evr)
    return out, len(pool_idx)


def run_seed(seed, X, Xp, sp, pools, Yall, y, mc, n_check, out_dir, log):
    fs = {v: os.path.join(out_dir, f'{NAME[v]}_seed{seed}_m{len(Yall)}.npz') for v in VARS}
    if all(os.path.exists(f) for f in fs.values()):
        log(f'    乱数{seed}: 途中結果を読み込んだ')
        return {v: dict(np.load(fs[v])) for v in VARS}
    t0 = time.time()
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(seed, X, Xp, tr, te, pools[k], Yall, y, mc, n_check)
                                      for k, (r, _, tr, te) in enumerate(sp))
    out = {}
    for v in VARS:
        max_dev = max(x[0][v][3] for x in res)
        al_ok = all(x[0][v][4] for x in res)
        if max_dev > 1e-6 or not al_ok:
            raise SystemExit(f'乱数{seed} {NAME[v]}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
        dec_all = np.full((s6.N_REPEATS, len(Yall), Yall.shape[1]), np.nan)
        kbest = np.zeros((len(sp), len(Yall)), dtype=int)
        amax = np.zeros((len(sp), len(Yall)), dtype=bool)
        evr = np.zeros((len(sp), len(KS)))
        for k, ((r, _, tr, te), x) in enumerate(zip(sp, res)):
            d, b, a, _, _, e = x[0][v]
            dec_all[r][:, te] = d
            kbest[k], amax[k], evr[k] = b, a, e
        out[v] = {'dec': dec_all, 'kbest': kbest, 'amax': amax, 'evr': evr, 'n_pool': np.array([x[1] for x in res])}
        np.savez(fs[v], **out[v])
        log(f'    乱数{seed} {NAME[v]}: sklearn との最大相対差 {max_dev:.1e}')
    log(f'    乱数{seed}: [{time.time() - t0:.0f}s]')
    return out


# ---------------------------------------------------------------- 本体
def run(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    mc = meta.muniCd.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    Xp, mp = build_pool(meta, log)

    sp = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    pools = [np.flatnonzero(~mp.muniCd.isin(set(mc[te])).values) for (r, _, tr, te) in sp]
    npool = np.array([len(p) for p in pools])
    log(f'  fold ごとに使うプールの件数(テスト fold の市町村を除く): {npool.min()}〜{npool.max()}(平均 {npool.mean():.1f})')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    Ym = s13.perm_sets('median', meta, P)[0]
    ok_perm = np.array_equal(y[PI], Ym)
    log(f'  確認1 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm
    # 内側の分割は y の層化を使うが、市町村×年の中の並べ替えは市町村ごとのクラスの数を変えないので、置換でも同じ分割になる
    ok_inner = all(all(np.array_equal(a[3], b[3]) for a, b in zip(make_splits(y[tr], mc[tr], 4, 1, 1),
                                                                  make_splits(y[PI[0]][tr], mc[tr], 4, 1, 1)))
                   for (_, _, tr, _) in sp[:5])
    log(f'  確認2 内側の分割が置換したラベルでも同じ(先頭5 fold): {ok_inner}')
    assert ok_inner
    Yall = np.vstack([y, y[PI]]).astype(float)
    refs = a53.load_ref(seeds)

    rows, res, per_seed, kdist, evrs = [], {'NP': refs}, [], [], []
    acc = {v: [] for v in VARS}
    t0 = time.time()
    log(f'\n[NP_pcU(主)・NP_pcL(参考)、乱数 {seeds[0]}〜{seeds[-1]}、観測 + 置換 {P} 回]')
    for si, seed in enumerate(seeds):
        o = run_seed(seed, X, Xp, sp, pools, Yall, y, mc, 3 if si == 0 else 1, out_dir, log)
        for v in VARS:
            A, B = a53.fold_aucs(o[v]['dec'], sp, Yall)
            aa, bb = np.nanmean(A, 0), np.nanmean(B, 0)
            acc[v].append((aa, bb, o[v]['dec'][:, 0, :]))
            kb = o[v]['kbest']
            per_seed.append({'config': NAME[v], 'seed': seed, 'all_auc': aa[0], 'all_bacc': bb[0],
                             'alpha_at_max': o[v]['amax'][:, 0].mean(), 'alpha_at_max_perm': o[v]['amax'][:, 1:].mean() if P else np.nan})
            for ki, k in enumerate(KS):
                kdist.append({'config': NAME[v], 'seed': seed, 'k': k, 'frac_obs': (kb[:, 0] == ki).mean(),
                              'frac_perm': (kb[:, 1:] == ki).mean() if P else np.nan})
            evrs.append(pd.DataFrame(o[v]['evr'], columns=[f'cum_evr_k{k}' for k in KS]).mean().to_frame().T.assign(
                config=NAME[v], seed=seed))
            log(f'    {NAME[v]} 乱数{seed}: 全体 AUC {aa[0]:.4f}  alpha 上限 {o[v]["amax"][:, 0].mean():.2f}  '
                f'k の割合(観測) ' + ' '.join(f'{k}:{(kb[:, 0] == ki).mean():.2f}' for ki, k in enumerate(KS)))
    log(f'  [{time.time() - t0:.0f}s]')
    ps = pd.DataFrame(per_seed)
    for v, role in (('U', '主'), ('L', '参考')):
        nm = NAME[v]
        aa = np.mean([d[0] for d in acc[v]], 0)
        bb = np.mean([d[1] for d in acc[v]], 0)
        a, null = aa[0], aa[1:]
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        pb = (int(np.sum(bb[1:] >= bb[0])) + 1) / (P + 1)
        lo, hi = a53.wilson(p, P)
        np.save(os.path.join(out_dir, f'null_{nm}.npy'), np.c_[bb[1:], null])
        q = ps[ps.config == nm]
        rows.append({'role': role, 'config': nm, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'auc_seed_min': q.all_auc.min(), 'auc_seed_max': q.all_auc.max(), 'bacc': bb[0], 'p_bacc': pb,
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'null_sd': np.nanstd(null),
                     'p': p, 'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': q.alpha_at_max.mean(), 'alpha_at_max_perm': q.alpha_at_max_perm.mean()})
        log(f'  {nm}({role}): AUC {a:.4f}(乱数 {q.all_auc.min():.4f}〜{q.all_auc.max():.4f})、帰無の平均 {np.nanmean(null):.4f}・'
            f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、bacc {bb[0]:.4f}(p {pb:.4f})')
        res[nm] = {'S': np.stack([d[2] for d in acc[v]]), 'seed': [{'seed': s, 'all_auc': x} for s, x in zip(seeds, q.all_auc)]}
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    kd = pd.DataFrame(kdist).groupby(['config', 'k'])[['frac_obs', 'frac_perm']].mean().reset_index()
    kd.to_csv(os.path.join(out_dir, 'k_selected.csv'), index=False, encoding='utf-8-sig')
    ev = pd.concat(evrs).groupby('config')[[f'cum_evr_k{k}' for k in KS]].mean().reset_index()
    ev.to_csv(os.path.join(out_dir, 'explained_variance.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log('\n[選ばれた k の割合(fold・乱数の平均、記述)]\n' + kd.round(3).to_string(index=False))
    log('\n[上位 k 成分の累積寄与率(主成分を求めた集合の中、fold・乱数の平均、記述)]\n' + ev.round(3).to_string(index=False))

    pairs = [('NP_pcU', 'NP_pcL'), ('NP_pcU', 'NP'), ('NP_pcL', 'NP')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, N0 = {}, None
    for nm in ['NP_pcU', 'NP_pcL', 'NP']:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    dW = bootW['NP_pcU'] - bootW['NP_pcL']
    dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': 'NP_pcU − NP_pcL',
                                       'point_pooled_pairs': pooledW['NP_pcU'] - pooledW['NP_pcL'], 'boot_q025': dW.quantile(.025),
                                       'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(), 'n_boot': n_boot}])],
                   ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    for nm in ['NP_pcU', 'NP_pcL']:
        c = [np.corrcoef(res[nm]['S'][si, r], refs['S'][si][r])[0, 1] for si in range(len(seeds)) for r in range(s6.N_REPEATS)]
        log(f'  {nm} と NP の OOF スコアの Pearson 相関(記述): 平均 {np.mean(c):.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A055({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-075')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
