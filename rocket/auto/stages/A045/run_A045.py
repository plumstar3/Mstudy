"""
A045(AEXP-045): テスト側のスコアを市町村×年の集団の中で中心化する(Q-065、計算の前に plan_queue.md に記入)。

学習は段階39 の NP のまま(MiniRocket 9,996 → StandardScaler(with_mean=False) → RidgeClassifierCV(logspace(−3, 3, 10) × n_train))。
計算は A039 の fold_job を重みすべて1で使い、観測と置換をまとめて解く(重み1 で段階39 と完全一致を確認済み)。
テスト fold の決定関数に、ラベルを使わない後処理をかける:
  NP     後処理なし(段階39 の再現の確認、累計に入れない)
  NP_tc  市町村×年ごとに集団の平均を引く(主)
  NP_tr  集団の中の正規化順位 (順位 − 0.5)/n_g − 0.5(参考、同点は平均順位)
置換は段階13 の perm_sets と同じ default_rng([0, i]) の市町村×年の中の並べ替え。置換ごとに学習し直し、同じ後処理をかける。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A045/run_A045.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A045/run_A045.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A045/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A045')
VARIANTS = {'NP': '再現の確認(後処理なし)', 'NP_tc': '主', 'NP_tr': '参考'}


def post(dec, gid):
    """dec: (m, n_te)、gid: テスト件の集団番号 (n_te,)。後処理した決定関数を名前ごとに返す。"""
    tc = dec.copy()
    tr = np.zeros_like(dec)
    for g in np.unique(gid):
        c = gid == g
        tc[:, c] = dec[:, c] - dec[:, c].mean(1, keepdims=True)
        tr[:, c] = (rankdata(dec[:, c], axis=1) - 0.5) / c.sum() - 0.5
    return {'NP': dec, 'NP_tc': tc, 'NP_tr': tr}


def auc_rows(Y, D):
    """行ごとの AUC(平均順位による Mann–Whitney)。Y: (m, n) の {0, 1}、D: (m, n)。"""
    R = rankdata(D, axis=1)
    n1 = Y.sum(1)
    n0 = Y.shape[1] - n1
    with np.errstate(invalid='ignore', divide='ignore'):
        a = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def run_seed(seed, X, meta, sp, PI, log, out_dir):
    part = os.path.join(out_dir, f'partial_seed{seed}.pkl')
    tag = {'seed': seed, 'P': len(PI), 'n': len(meta)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'  乱数{seed}: 途中結果を読み込んだ')
            return saved['out']
    t0 = time.time()
    y = meta.y.values
    gid = pd.factorize(meta.muniyear)[0]
    P = len(PI)
    ones = np.ones(len(y))
    feats = s6.fold_features('minirocket', seed, X, sp)
    n_check = 3 if seed == 0 else 1
    res = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(Ftr, Fte, tr, y, ones, PI, n_check)
                                      for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats))
    del feats
    max_dev = max(x[2] for x in res)
    al_ok = all(x[3] for x in res)
    if max_dev > 1e-6 or not al_ok:
        raise SystemExit(f'乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})。止めて報告する')
    Yall = np.vstack([y, y[PI]])
    S = {v: np.full((s6.N_REPEATS, len(y)), np.nan) for v in VARIANTS}
    A = {v: np.full((len(sp), P + 1), np.nan) for v in VARIANTS}
    Bc = {v: np.full((len(sp), P + 1), np.nan) for v in VARIANTS}
    sk_dev = 0.0
    for k, ((r, f, tr, te), (dec, aon, *_)) in enumerate(zip(sp, res)):
        pp = post(dec, gid[te])
        Yte = Yall[:, te]
        for v, D in pp.items():
            S[v][r, te] = D[0]
            A[v][k] = auc_rows(Yte, D)
            Bc[v][k] = a39.bacc_rows(D, Yte)
            if len(np.unique(Yte[0])) == 2:
                sk_dev = max(sk_dev, abs(roc_auc_score(Yte[0], D[0]) - A[v][k, 0]))
    if sk_dev > 1e-12:
        raise SystemExit(f'乱数{seed}: 順位による AUC が roc_auc_score と一致しない(差 {sk_dev:.1e})。止めて報告する')
    alpha_max = np.mean([np.isclose(x[1][0], a39.BASE_ALPHAS[-1]) for x in res])
    out = {'S': S, 'rows': [], 'null': {}}
    for v in VARIANTS:
        out['rows'].append({'config': v, 'seed': seed, 'all_auc': np.nanmean(A[v][:, 0]),
                            'all_bacc': np.nanmean(Bc[v][:, 0]), 'alpha_at_max': alpha_max})
        out['null'][v] = np.c_[np.nanmean(Bc[v][:, 1:], 0), np.nanmean(A[v][:, 1:], 0)]
    log(f'  乱数{seed}: ' + '  '.join(f'{x["config"]} {x["all_auc"]:.4f}' for x in out['rows'])
        + f'  alpha 上限 {alpha_max:.2f}  sklearn との最大相対差 {max_dev:.1e}  [{time.time() - t0:.0f}s]')
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def run(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    my = meta.muniyear.to_numpy(dtype=str)
    ok_fold = all(not (set(my[te]) & set(my[tr])) for r, f, tr, te in sp)
    log(f'  確認1 同じ市町村×年の件が1つのテスト fold に収まる: {ok_fold}')
    if not ok_fold:
        raise SystemExit('集団がテストと学習にまたがる。止めて報告する')

    # 集団の中のクラスの釣り合い(記述)
    gt = meta.groupby('muniyear').y.agg(['size', 'sum'])
    gt['n_low'] = gt['size'] - gt['sum']
    unb = gt[gt['sum'] != gt.n_low]
    log(f'  集団 {len(gt)} 個、圃場数 {gt["size"].min()}〜{gt["size"].max()}。多収と低収が同数でない集団 {len(unb)} 個: '
        + ', '.join(f'{i}({int(r["sum"])}/{int(r.n_low)})' for i, r in unb.iterrows()))

    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    ok_perm = np.array_equal(y[PI], s13.perm_sets('median', meta, P)[0])
    log(f'  確認2 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm

    refs = a39.load_ref(seeds)
    t0 = time.time()
    outs = [run_seed(seed, X, meta, sp, PI, log, out_dir) for seed in seeds]
    per = pd.DataFrame([row for o in outs for row in o['rows']])
    # 確認3: 後処理なしが段階39 の保存値と一致
    ref_auc = pd.DataFrame(refs['seed']).set_index('seed').all_auc
    mine = per[per.config == 'NP'].set_index('seed').all_auc
    dev = float((mine - ref_auc.loc[mine.index]).abs().max())
    log(f'  確認3 後処理なしの乱数ごとの全体 AUC と段階39 の保存値の最大の差 {dev:.1e}')
    if dev > 1e-9:
        raise SystemExit('段階39 の保存値と一致しない。止めて報告する')

    res, rows = {}, []
    for v, role in VARIANTS.items():
        Sv = np.stack([o['S'][v] for o in outs])
        null = np.mean(np.stack([o['null'][v] for o in outs]), 0)
        np.save(os.path.join(out_dir, f'null_{v}.npy'), null)
        pv = per[per.config == v]
        res[v] = {'S': Sv, 'seed': pv.to_dict('records')}
        a = pv.all_auc.mean()
        p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
        pb = (int(np.sum(null[:, 0] >= pv.all_bacc.mean())) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'role': role, 'config': v, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': pv.all_auc.min(), 'seed_max': pv.all_auc.max(), 'bacc': pv.all_bacc.mean(),
                     'p_bacc': pb, 'null_mean': np.nanmean(null[:, 1]), 'null_sd': np.nanstd(null[:, 1]),
                     'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p, 'mc_se': np.sqrt(p * (1 - p) / P),
                     'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'alpha_at_max': pv.alpha_at_max.mean()})
        log(f'  {v}({role}): AUC {a:.4f}(乱数 {pv.all_auc.min():.4f}〜{pv.all_auc.max():.4f})、帰無の平均 {rows[-1]["null_mean"]:.4f}・'
            f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    pairs = [('NP_tc', 'NP'), ('NP_tr', 'NP'), ('NP_tc', 'NP_tr')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    same = my[:, None] == my[None, :]
    # W・B の合算 AUC(記述)と、B の差の区間
    Cs_b, N_b, pooled = {}, None, []
    bal = ~meta.muniyear.isin(unb.index).values
    bb = bal[:, None] & bal[None, :]
    for v in VARIANTS:
        C, Nn = s27.pair_sums(res[v]['S'], meta, sp)
        N_b = Nn * ~same if N_b is None else N_b
        Cs_b[v] = C * ~same
        pooled.append({'config': v, 'W_pooled': (C * same).sum() / (Nn * same).sum(),
                       'B_pooled': (C * ~same).sum() / (Nn * ~same).sum(),
                       'B_balanced_only': (C * ~same * bb).sum() / (Nn * ~same * bb).sum(),
                       'W_pairs': (Nn * same).sum() / len(seeds), 'B_pairs': (Nn * ~same).sum() / len(seeds)})
    bootB, pooledB = s27.boot_diff(Cs_b, N_b, meta, n_boot)
    for a_, b_ in pairs[:2]:
        dB = bootB[a_] - bootB[b_]
        dd = pd.concat([dd, pd.DataFrame([{'set': '地域間 B のペアだけ', 'comparison': f'{a_} − {b_}',
                                           'point_pooled_pairs': pooledB[a_] - pooledB[b_], 'boot_q025': dB.quantile(.025),
                                           'boot_q975': dB.quantile(.975), 'boot_frac_pos': (dB > 0).mean(),
                                           'n_boot': n_boot}])], ignore_index=True)
    pw = pd.DataFrame(pooled)
    pw.to_csv(os.path.join(out_dir, 'pooled_WB.csv'), index=False, encoding='utf-8-sig')
    log('\n[W・B の合算 AUC(記述)。B_balanced_only は多収と低収が同数の集団どうしのペアだけ]\n' + pw.round(4).to_string(index=False))
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))

    # 記述: 集団の平均スコアと集団の多収の割合・集団の水準のばらつき
    sc = np.nanmean(res['NP']['S'], axis=(0, 1))
    df = pd.DataFrame({'g': my, 's': sc, 'y': y})
    ga = df.groupby('g').agg(mean_s=('s', 'mean'), frac_high=('y', 'mean'), n=('y', 'size'))
    between_var = np.average((ga.mean_s - np.average(ga.mean_s, weights=ga.n)) ** 2, weights=ga.n)
    within_var = df.groupby('g').s.transform(lambda x: x - x.mean()).pow(2).mean()
    log(f'\n[記述] OOF スコア(乱数・繰り返しの平均)の集団の間の分散 {between_var:.4g}・集団の中の分散 {within_var:.4g}'
        f'(集団の間の割合 {between_var / (between_var + within_var):.3f})。集団の平均スコアと多収の割合の Spearman '
        f'{ga.mean_s.rank().corr(ga.frac_high.rank()):+.3f}({len(ga)} 集団)')
    ga.to_csv(os.path.join(out_dir, 'group_scores.csv'), encoding='utf-8-sig')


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
    log(f'A045({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-065')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
