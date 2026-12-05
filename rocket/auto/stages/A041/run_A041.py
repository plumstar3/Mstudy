"""
A041(AEXP-041): MiniRocket の PPV を時期の区間ごとに数えて時期の情報を持たせる(Q-060、設定・読み方は計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)。各 fold で学習側に sktime 1.2.0 の MiniRocket(num_kernels = 3332)を fit し、
A013 の conv_maps と同じ手順で畳み込みを再計算して、指示関数 1[C(t) > b] を
  NP_seg3(主)  段階40 の窓 W1(開花後1〜14日)・W2(15〜34日)・W3(35〜59日)ごとに平均(カーネルの中心の位置で分ける)
  NP_g3k(参考) 全位置で平均(= sktime の出力そのもの)
にする。padding なしの特徴量は有効な位置だけで数え、区間に有効な位置が無ければ0。
→ StandardScaler(with_mean=False)(学習側で fit)→ RidgeClassifierCV(logspace(−3, 3, 10) × n_train)
(A039 の核の形の解き方を重み1で使う。sklearn と照合)。参照は段階39 の NP(9,996、保存済みの OOF スコア)。
置換は市町村×年の中の並べ替え default_rng([41, i])。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A041/run_A041.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A041/run_A041.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A041/(試運転は trial/)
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
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A013'))
import run_A039 as a39  # noqa: E402
import run_A013 as a13  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A041')
N_KERNELS = 3332
SEGS = {'W1': (0, 14), 'W2': (14, 34), 'W3': (34, 59)}   # 列 c = 開花後の日 − 1(段階40 の窓)
BASE_ALPHAS = a39.BASE_ALPHAS
CONFIGS = {'NP_seg3': '主', 'NP_g3k': '参考'}


# ---------------------------------------------------------------- 特徴量
def seg_features(X, params):
    """全体の PPV (n, F) と区間ごとの PPV (n, 3, F)、区間の有効な位置の数 (3, F)、全体の有効な位置の数 (F,)。"""
    dilations, nfpd, biases = params
    X32 = X[:, 0, :].astype(np.float32)
    n, T = X32.shape
    maps = a13.conv_maps(X32, dilations)
    F = len(biases)
    G = np.zeros((n, F))
    S = np.zeros((n, len(SEGS), F))
    cnt = np.zeros((len(SEGS), F))
    tot = np.zeros(F)
    fi = 0
    for di, d in enumerate(dilations):
        padding = ((9 - 1) * int(d)) // 2
        nf = int(nfpd[di])
        for k in range(84):
            b = biases[fi:fi + nf]
            valid = np.ones(T, dtype=bool)
            if (di % 2 + k) % 2 == 1:   # padding なし: 有効な位置だけ(sktime と同じ規則、A013)
                valid[:padding] = False
                valid[T - padding:] = False
            ind = (maps[di][k][:, :, None] > b[None, None, :]) & valid[None, :, None]   # (n, T, nf)
            tot[fi:fi + nf] = valid.sum()
            G[:, fi:fi + nf] = ind.sum(axis=1) / valid.sum()
            for si, (a, e) in enumerate(SEGS.values()):
                c = valid[a:e].sum()
                cnt[si, fi:fi + nf] = c
                if c > 0:
                    S[:, si, fi:fi + nf] = ind[:, a:e].sum(axis=1) / c
            fi += nf
    return G, S, cnt, tot


def fold_feats(seed, X, tr, te):
    from sktime.transformations.panel.rocket import MiniRocket
    mr = MiniRocket(num_kernels=N_KERNELS, random_state=seed).fit(X[tr])
    out = {}
    sk = {'tr': np.asarray(mr.transform(X[tr]), dtype=float), 'te': np.asarray(mr.transform(X[te]), dtype=float)}
    mine = {}
    mism, back = 0.0, 0.0
    for side, idx in (('tr', tr), ('te', te)):
        G, S, cnt, tot = seg_features(X[idx], mr.parameters)
        mism = max(mism, float(np.mean(np.abs(G - sk[side]) > 1e-6)))
        back = max(back, float(np.abs((S * cnt[None]).sum(axis=1) / tot[None] - G).max()))
        mine[side] = (G, S)
    out['mismatch'], out['back'] = mism, back
    F = sk['tr'].shape[1]
    out['F'] = F
    out['n_empty'] = None
    # 全体の PPV(sktime の出力)
    sc = StandardScaler(with_mean=False).fit(sk['tr'])
    out['NP_g3k'] = (sc.transform(sk['tr']), sc.transform(sk['te']))
    # 区間ごとの PPV(列は [W1 の F 列, W2 の F 列, W3 の F 列])
    Str = mine['tr'][1].reshape(len(tr), -1)
    Ste = mine['te'][1].reshape(len(te), -1)
    sc2 = StandardScaler(with_mean=False).fit(Str)
    out['NP_seg3'] = (sc2.transform(Str), sc2.transform(Ste))
    out['n_const'] = int((Str.std(axis=0) == 0).sum())
    return out


def seg_only_auc(Ftr, Fte, ytr, yte, F):
    """記述: 区間ごとの列だけで学習した AUC(観測のみ、sklearn)。"""
    r = []
    for si in range(len(SEGS)):
        cols = slice(si * F, (si + 1) * F)
        clf = RidgeClassifierCV(alphas=BASE_ALPHAS * len(ytr)).fit(Ftr[:, cols], ytr)
        r.append(a39.auc_or_nan(yte, clf.decision_function(Fte[:, cols])))
    return r


# ---------------------------------------------------------------- 評価
def run_all(log, out_dir, seeds, P, n_boot):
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
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([41, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    part = os.path.join(out_dir, 'partial.pkl')
    tag = {'seeds': seeds, 'P': P, 'n': len(y)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log('  途中結果を読み込んだ')
            res, segauc = saved['res'], saved['segauc']
        else:
            saved = None
    else:
        saved = None
    if saved is None:
        res = {cn: {'S': np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan), 'seed': [], 'nulls': []} for cn in CONFIGS}
        segauc = []
        Yall = np.vstack([y, y[PI]])
        for si, seed in enumerate(seeds):
            t0 = time.time()
            feats = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_feats)(seed, X, tr, te) for r, f, tr, te in sp)
            mism = max(o['mismatch'] for o in feats)
            back = max(o['back'] for o in feats)
            F = feats[0]['F']
            n_const = np.mean([o['n_const'] for o in feats])
            log(f'  乱数{seed}: 特徴量 F = {F}(区間ごと {3 * F} 列、学習側で定数の列 平均 {n_const:.0f})。'
                f'確認1 自前の全体 PPV と sktime の不一致の割合 {mism:.1e}、確認2 区間から全体への戻しの最大誤差 {back:.1e}')
            if mism > 1e-4 or back > 1e-9:
                raise SystemExit('再計算が sktime と合わない。止めて報告する')
            for cn in CONFIGS:
                n_check = 3 if si == 0 else 1
                out = Parallel(n_jobs=s13.N_JOBS)(delayed(a39.fold_job)(o[cn][0], o[cn][1], tr, y, np.ones(len(y)), PI, n_check)
                                                  for (r, f, tr, te), o in zip(sp, feats))
                max_dev = max(x[2] for x in out)
                al_ok = all(x[3] for x in out)
                if max_dev > 1e-6 or not al_ok:
                    raise SystemExit(f'{cn} 乱数{seed}: sklearn と一致しない(最大の相対差 {max_dev:.2e}、alpha 一致 {al_ok})')
                A = np.full((len(sp), P + 1), np.nan)
                for k, ((r, f, tr, te), (dec, *_)) in enumerate(zip(sp, out)):
                    res[cn]['S'][si, r, te] = dec[0]
                    A[k] = [a39.auc_or_nan(Yall[j, te], dec[j]) for j in range(P + 1)]
                am = np.mean([np.isclose(x[1][0], BASE_ALPHAS[-1]) for x in out])
                amp = np.mean([np.isclose(x[1][1:], BASE_ALPHAS[-1]).mean() for x in out]) if P else np.nan
                row = {'config': cn, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'alpha_at_max': am,
                       'alpha_at_max_perm': amp, 'max_rel_dev_vs_sklearn': max_dev, 'n_redo_sklearn': sum(x[4] for x in out)}
                res[cn]['seed'].append(row)
                res[cn]['nulls'].append(np.nanmean(A[:, 1:], 0))
                log(f'    {cn} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f}  alpha 上限 {am:.2f}(置換 {amp:.2f})  '
                    f'sklearn との最大相対差 {max_dev:.1e}')
            sa = Parallel(n_jobs=s13.N_JOBS)(delayed(seg_only_auc)(o['NP_seg3'][0], o['NP_seg3'][1], y[tr], y[te], F)
                                             for (r, f, tr, te), o in zip(sp, feats))
            segauc.append(np.nanmean(np.array(sa), axis=0))
            log(f'    記述 区間の列だけの AUC 乱数{seed}: ' + '  '.join(f'{w} {v:.4f}' for w, v in zip(SEGS, segauc[-1]))
                + f'  [{time.time() - t0:.0f}s]')
            del feats
        for cn in CONFIGS:
            res[cn]['null'] = np.mean(np.stack(res[cn]['nulls']), 0)
            np.save(os.path.join(out_dir, f'null_{cn}.npy'), res[cn]['null'])
        pickle.dump({'tag': tag, 'res': res, 'segauc': segauc}, open(part, 'wb'))

    rows = []
    for cn, role in CONFIGS.items():
        per = pd.DataFrame(res[cn]['seed'])
        a = per.all_auc.mean()
        null = res[cn]['null']
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'role': role, 'config': cn, 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
        log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 {np.nanmean(null):.4f}・'
            f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、alpha 上限 {per.alpha_at_max.mean():.2f}')
    refs = a39.load_ref(seeds)
    per = pd.DataFrame(refs['seed'])
    rows.append({'role': '参照(段階39 の保存済み)', 'config': 'NP', 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                 'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                 'alpha_at_max': per.alpha_at_max.mean()})
    sa = np.array(segauc)
    for si, w in enumerate(SEGS):
        rows.append({'role': '記述(置換なし)', 'config': f'NP_seg3 の {w} の列だけ', 'n': 120,
                     'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'auc': sa[:, si].mean(), 'seed_min': sa[:, si].min(),
                     'seed_max': sa[:, si].max()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    allres = {**{cn: {'S': res[cn]['S'], 'seed': res[cn]['seed']} for cn in CONFIGS}, 'NP': refs}
    pairs = [('NP_seg3', 'NP'), ('NP_seg3', 'NP_g3k'), ('NP_g3k', 'NP')]
    dd, boot = s39.diffs(allres, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, N0 = {}, None
    for nm in ['NP_seg3', 'NP_g3k', 'NP']:
        C, Nn = s27.pair_sums(allres[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    for a_, b_ in pairs[:2]:
        dW = bootW[a_] - bootW[b_]
        dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': f'{a_} − {b_}',
                                           'point_pooled_pairs': pooledW[a_] - pooledW[b_], 'boot_q025': dW.quantile(.025),
                                           'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(),
                                           'n_boot': n_boot}])], ignore_index=True)
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~{b_}': np.nanmean([np.corrcoef(S[a_][si, rr], S[b_][si, rr])[0, 1]
                                      for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_, b_ in pairs}
    log('\n[OOF スコアの Pearson 相関(記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    ps = pd.concat([pd.DataFrame(res[cn]['seed']) for cn in CONFIGS] + [per.assign(config='NP')])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC と alpha 上限の割合]\n'
        + ps.pivot_table(index='seed', columns='config', values=['all_auc', 'alpha_at_max']).round(3).to_string())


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
    log(f'A041({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-060')
    if args.part == 'trial':
        run_all(log, out_dir, [0], 20, 100)
    else:
        run_all(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
