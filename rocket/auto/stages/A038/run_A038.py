"""
A038(AEXP-038): 入れ子の CV の候補を NP の変形まで9つに広げる(Q-056、計算の前に plan_queue.md に記入)。

候補 NP・N_full・D_full・R_full(A036 と同じ4つ)+ NP_apc5・NP_apc1(A030)・NP_rise_robust・NP_resid・RISE(段階39)。
外側・内側の分割・置換・変換・分類器は A036 のまま。置換ごとに内側の選択をやり直す。
主: 9候補の入れ子(NEST9)の全体 AUC の置換 p。参考: 9入力の全体 AUC の最大値の max-T の p。
記述: 同じ計算から先頭4つだけで選んだ NEST4(A036 の再現)、NEST9 − NEST4・NEST9 − NP の差。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A038/run_A038.py --part trial   (乱数0・置換20・先頭20 fold)
  venv_rocket/Scripts/python auto/stages/A038/run_A038.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A038/(試運転は trial/)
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

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A036'))
import run_stage39 as s39  # noqa: E402
import run_A036 as a36  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13 = s39.s38, s39.s6, s39.s13
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
DA30 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
OA30 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A030')
OA36 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A036')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A038')
# 同点のときの優先の順(先頭4つは A036 と同じ)
INPUTS = ['NP', 'N_full', 'D_full', 'R_full', 'NP_apc5', 'NP_apc1', 'NP_rise_robust', 'NP_resid', 'RISE']
K4 = 4
XPATH = {'NP': os.path.join(D39, 'NP_X.npy'), 'RISE': os.path.join(D39, 'RISE_X.npy'),
         'NP_resid': os.path.join(D39, 'NP_resid_X.npy'), 'NP_rise_robust': os.path.join(D39, 'NP_rise_robust_X.npy'),
         'N_full': os.path.join(D41, 'N_full_X.npy'), 'D_full': os.path.join(D41, 'D_full_X.npy'),
         'R_full': os.path.join(D41, 'R_full_X.npy'),
         'NP_apc1': os.path.join(DA30, 'NP_apc1_X.npy'), 'NP_apc5': os.path.join(DA30, 'NP_apc5_X.npy')}
REF = {nm: os.path.join(O39, f'partial_{nm}.pkl') for nm in ('NP', 'RISE', 'NP_resid', 'NP_rise_robust')}
REF.update({nm: os.path.join(O41, f'partial_{nm}.pkl') for nm in ('N_full', 'D_full', 'R_full')})
REF.update({nm: os.path.join(OA30, f'partial_{nm}.pkl') for nm in ('NP_apc1', 'NP_apc5')})
NULL_REF = {nm: p.replace('partial_', 'null_').replace('.pkl', '.npy') for nm, p in REF.items()}
BASE = a36.BASE
N_INNER = a36.N_INNER
ridge_dec, auc_rows, wilson, load_ref = a36.ridge_dec, a36.auc_rows, a36.wilson, a36.load_ref


def fold_job(seed, Xs, Yall, tr, te, inner):
    K, Qn = len(INPUTS), Yall.shape[0]
    out_auc, in_auc = np.zeros((K, Qn)), np.zeros((K, Qn))
    dec0, amax = np.zeros((K, len(te))), np.zeros(K)
    for k, nm in enumerate(INPUTS):
        Ftr, Fte = s6._one_fold('minirocket', seed, Xs[nm], tr, te)
        dec, a = ridge_dec(Ftr, Fte, Yall[:, tr])
        out_auc[k] = auc_rows(dec, Yall[:, te])
        dec0[k] = dec[0]
        amax[k] = np.isclose(a[0], BASE[-1])
        ia = []
        for _, _, itr, iva in inner:
            a_tr, a_va = tr[itr], tr[iva]
            Fi, Fv = s6._one_fold('minirocket', seed, Xs[nm], a_tr, a_va)
            d, _ = ridge_dec(Fi, Fv, Yall[:, a_tr])
            ia.append(auc_rows(d, Yall[:, a_va]))
        in_auc[k] = np.nanmean(np.array(ia), axis=0)
    filled = np.where(np.isnan(in_auc), -np.inf, in_auc)
    sel9 = np.argmax(filled, axis=0)        # 同点は INPUTS の順で先のもの
    sel4 = np.argmax(filled[:K4], axis=0)   # 先頭4つだけ(A036 と同じ)
    return out_auc, in_auc, sel9, sel4, dec0, amax


def p_of(obs, null):
    return (int(np.sum(null >= obs)) + 1) / (len(null) + 1)


def run(log, out_dir, seeds, P, n_boot, n_folds_limit=None):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    for path in (os.path.join(D41, 'meta.csv'), os.path.join(DA30, 'meta.csv')):
        mo = pd.read_csv(path, encoding='utf-8-sig', dtype={'muniCd': str})
        same = all((meta[c].values == mo[c].values).all() for c in ('field_id', 'year', 'y'))
        log(f'  確認 meta の並び(field_id・year・y)が一致 {os.path.relpath(path, ROCKET_DIR)}: {same}')
        if not same:
            raise SystemExit('meta が一致しない。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    mc = meta.muniCd.values
    Xs = {nm: np.load(XPATH[nm]) for nm in INPUTS}
    for nm, X in Xs.items():
        assert X.shape == (120, 1, 59) and np.isfinite(X).all(), nm
    sp = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価(外側)')
    Ym = s13.perm_sets('median', meta, P)[0]
    Yall = np.vstack([y, Ym])
    inner = [make_splits(y[tr], mc[tr], N_INNER, 1, 0) for r, f, tr, te in sp]

    ok3 = True
    for j in range(3):
        tr = sp[j][2]
        for i in range(min(20, P)):
            alt = make_splits(Ym[i][tr], mc[tr], N_INNER, 1, 0)
            ok3 &= all(np.array_equal(a[3], b[3]) for a, b in zip(alt, inner[j]))
    log(f'  確認3 置換したラベル(20個)で内側の分割が変わらない(先頭3 fold): {ok3}')
    if not ok3:
        raise SystemExit('内側の分割が置換で変わる。止めて報告する')

    tr, te = sp[0][2], sp[0][3]
    Ftr, Fte = s6._one_fold('minirocket', 0, Xs['NP'], tr, te)
    d, a = ridge_dec(Ftr, Fte, y[tr][None, :])
    ref = s6.RidgeNTrain().fit(Ftr, y[tr])
    ok4 = np.isclose(a[0] * len(tr), ref.alpha_) and np.allclose(d[0], ref.decision_function(Fte), rtol=1e-7, atol=1e-10)
    log(f'  確認4 双対の Ridge が RidgeNTrain と同じ alpha・決定関数(先頭 fold): {ok4}')
    if not ok4:
        raise SystemExit('Ridge が一致しない。止めて報告する')

    use = sp if n_folds_limit is None else sp[:n_folds_limit]
    refs = {nm: load_ref(REF[nm], seeds) for nm in INPUTS}
    K, R = len(INPUTS), s6.N_REPEATS
    n9_seed, n4_seed, inp_seed, sel9_all, rows = [], [], [], [], []
    S9, S4 = np.full((len(seeds), R, 120), np.nan), np.full((len(seeds), R, 120), np.nan)
    sel9_null_frac = np.zeros(K)
    t0 = time.time()
    for si, seed in enumerate(seeds):
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(seed, Xs, Yall, tr, te, inner[j])
                                          for j, (r, f, tr, te) in enumerate(use))
        out_auc = np.stack([x[0] for x in res])  # (F, K, Q)
        sel9 = np.stack([x[2] for x in res])     # (F, Q)
        sel4 = np.stack([x[3] for x in res])
        n9 = np.take_along_axis(out_auc, sel9[:, None, :], axis=1)[:, 0, :]
        n4 = np.take_along_axis(out_auc, sel4[:, None, :], axis=1)[:, 0, :]
        n9_seed.append(np.nanmean(n9, axis=0))
        n4_seed.append(np.nanmean(n4, axis=0))
        inp_seed.append(np.nanmean(out_auc, axis=0))
        sel9_all.append(sel9[:, 0])
        sel9_null_frac += np.array([np.mean(sel9[:, 1:] == k) for k in range(K)]) / len(seeds)
        for (r, f, tr, te), x in zip(use, res):
            S9[si, r, te] = x[4][x[2][0]]
            S4[si, r, te] = x[4][x[3][0]]
        amax = np.mean([x[5] for x in res], axis=0)
        in0 = np.stack([x[1][:, 0] for x in res])
        row = {'seed': seed, 'nest9_auc': n9_seed[-1][0], 'nest4_auc': n4_seed[-1][0],
               **{f'auc_{nm}': inp_seed[-1][k, 0] for k, nm in enumerate(INPUTS)},
               **{f'sel9_{nm}': np.mean(sel9[:, 0] == k) for k, nm in enumerate(INPUTS)},
               **{f'inner_{nm}': np.nanmean(in0[:, k]) for k, nm in enumerate(INPUTS)},
               **{f'alpha_max_{nm}': amax[k] for k, nm in enumerate(INPUTS)}}
        rows.append(row)
        log(f'  乱数{seed}: NEST9 {row["nest9_auc"]:.4f}  NEST4 {row["nest4_auc"]:.4f}  '
            + ' '.join(f'{nm} {row["auc_" + nm]:.3f}' for nm in INPUTS) + f'  [{time.time() - t0:.0f}s]')
        log('          選択(9) ' + ' '.join(f'{nm} {row["sel9_" + nm]:.2f}' for nm in INPUTS))
        if n_folds_limit is None:
            for k, nm in enumerate(INPUTS):
                sv = [x['all_auc'] for x in refs[nm]['seed'] if x['seed'] == seed][0]
                if not np.isclose(row['auc_' + nm], sv, rtol=0, atol=1e-9):
                    log(f'  確認1 失敗: {nm} 乱数{seed} {row["auc_" + nm]:.10f} 対 保存値 {sv:.10f}')
                    raise SystemExit('保存値と一致しない。止めて報告する')
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    n9m = np.mean(np.stack(n9_seed), axis=0)
    n4m = np.mean(np.stack(n4_seed), axis=0)
    inp = np.mean(np.stack(inp_seed), axis=0)
    np.save(os.path.join(out_dir, 'null_nest9.npy'), n9m[1:])
    np.save(os.path.join(out_dir, 'null_nest4.npy'), n4m[1:])
    np.save(os.path.join(out_dir, 'null_inputs.npy'), inp[:, 1:])
    np.save(os.path.join(out_dir, 'sel9_obs.npy'), np.stack(sel9_all))

    if n_folds_limit is None:
        log('  確認1 9入力の観測の全体 AUC(全乱数)が保存値と一致: True')
        for k, nm in enumerate(INPUTS):
            sv = np.load(NULL_REF[nm])
            sv = sv[:, 1] if sv.ndim == 2 else sv
            m = min(len(sv), P)
            log(f'  確認2 {nm}: 置換の全体 AUC と保存値の差の最大 {np.max(np.abs(inp[k, 1:m + 1] - sv[:m])):.2e}(置換 {m} 個)')
        p36 = pd.read_csv(os.path.join(OA36, 'per_seed.csv'), encoding='utf-8-sig')
        n36 = np.load(os.path.join(OA36, 'null_nest.npy'))
        ok5 = np.allclose(per.nest4_auc.values, p36.nest_auc.values[:len(seeds)], rtol=0, atol=1e-9) and \
            np.allclose(n4m[1:], n36, rtol=0, atol=1e-9)
        log(f'  確認5 NEST4 の乱数ごとの AUC と帰無が A036 と一致: {ok5}')
        if not ok5:
            raise SystemExit('NEST4 が A036 と一致しない。止めて報告する')

    out = []
    for role, nm_, arr, smin, smax in [('主', 'NEST9(内側の CV で9入力から選択)', n9m, per.nest9_auc.min(), per.nest9_auc.max()),
                                      ('記述(A036 の再現)', 'NEST4(先頭4入力から選択)', n4m, per.nest4_auc.min(), per.nest4_auc.max())]:
        p = p_of(arr[0], arr[1:])
        lo, hi = wilson(p, P)
        out.append({'role': role, 'config': nm_, 'auc': arr[0], 'null_mean': arr[1:].mean(),
                    'auc_null_q95': np.quantile(arr[1:], .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P,
                    'seed_min': smin, 'seed_max': smax})
    mx_obs = inp[:, 0].max()
    mx_null = inp[:, 1:].max(axis=0)
    pm = p_of(mx_obs, mx_null)
    lo, hi = wilson(pm, P)
    out.append({'role': '参考', 'config': f'MAXT9(テストの AUC で9入力の最大 = {INPUTS[int(np.argmax(inp[:, 0]))]})',
                'auc': mx_obs, 'null_mean': mx_null.mean(), 'auc_null_q95': np.quantile(mx_null, .95), 'p': pm,
                'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P})
    for k, nm in enumerate(INPUTS):
        nl = inp[k, 1:]
        out.append({'role': '記述(保存値の再計算)', 'config': nm, 'auc': inp[k, 0], 'null_mean': nl.mean(),
                    'auc_null_q95': np.quantile(nl, .95), 'p': p_of(inp[k, 0], nl), 'n_perm': P,
                    'seed_min': per['auc_' + nm].min(), 'seed_max': per['auc_' + nm].max(),
                    'sel_frac': per['sel9_' + nm].mean(), 'sel_frac_null': sel9_null_frac[k],
                    'inner_auc': per['inner_' + nm].mean(), 'alpha_at_max': per['alpha_max_' + nm].mean()})
    sm = pd.DataFrame(out)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    if n_folds_limit is None:
        allres = {'NEST9': {'S': S9, 'seed': [{'all_auc': r_['nest9_auc']} for r_ in rows]},
                  'NEST4': {'S': S4, 'seed': [{'all_auc': r_['nest4_auc']} for r_ in rows]},
                  'NP': refs['NP']}
        dd, boot = s39.diffs(allres, [('NEST9', 'NEST4'), ('NEST9', 'NP'), ('NEST4', 'NP')], meta, sp, n_boot,
                             '主の評価・乱数0〜9')
        dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
        boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
        log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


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
    log(f'A038({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-056')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100, n_folds_limit=20)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
