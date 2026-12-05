"""
A037(AEXP-037): 入れ子の CV の手順(A036)を乱数・分割を変えて確かめる(Q-055、計算の前に plan_queue.md に記入)。

A036 の手順(候補 NP・N_full・D_full・R_full、内側の CV で選んで外側のテストを採点、置換ごとに選択もやり直す)は
そのままにして、次の4つだけを変える:
  - カーネルの乱数: 0〜9 → 10〜19
  - 外側の分割: make_splits(y, muniCd, 5, 20, 0) → make_splits(y, muniCd, 5, 20, 20)
  - 内側の分割: make_splits(y_tr, muniCd_tr, 4, 1, 0) → make_splits(y_tr, muniCd_tr, 4, 1, 1)
  - 置換の乱数: 段階13 の perm_sets(default_rng([0, i]))→ default_rng([37, i])。市町村×年の中で1000回
主: 入れ子の手順の全体 AUC の置換 p。参考: 4入力の全体 AUC の最大値の max-T の p。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A037/run_A037.py --part trial   (乱数10・置換20・先頭20 fold)
  venv_rocket/Scripts/python auto/stages/A037/run_A037.py --part main    (乱数10〜19・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A037/(試運転は trial/)
"""
import argparse
import os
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A036'))
import run_A036 as a36  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13 = a36.s39, a36.s38, a36.s6, a36.s13
INPUTS = a36.INPUTS
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A037')
SPLIT_SEED0 = 20
INNER_SEED = 1
PERM_BASE = 37
SEEDS = list(range(10, 20))


def perm_new(meta, P):
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).reshape(P, len(y))
    for gg in np.unique(g):
        assert (Ym[:, g == gg].sum(1) == y[g == gg].sum()).all()
    return Ym


def run(log, out_dir, seeds, P, n_boot, n_folds_limit=None):
    meta = pd.read_csv(os.path.join(a36.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(a36.D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    same = all((meta[c].values == m41[c].values).all() for c in ('field_id', 'year', 'y'))
    log(f'  確認 段階39 と段階41 の meta の並び(field_id・year・y)が一致: {same}')
    if not same:
        raise SystemExit('meta が一致しない。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    mc = meta.muniCd.values
    Xs = {'NP': np.load(os.path.join(a36.D39, 'NP_X.npy'))}
    for nm in INPUTS[1:]:
        Xs[nm] = np.load(os.path.join(a36.D41, f'{nm}_X.npy'))
    for nm, X in Xs.items():
        assert X.shape == (120, 1, 59) and np.isfinite(X).all(), nm

    sp0 = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    sp = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'外側(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    nsame = sum(np.array_equal(a[3], b[3]) for a, b in zip(sp, sp0))
    log(f'  A036 の外側の分割とテストの件が同じ fold: {nsame} / {len(sp)}')
    Ym = perm_new(meta, P)
    Ym0 = s13.perm_sets('median', meta, min(P, 50))[0]
    nsame_p = sum(any(np.array_equal(a, b) for b in Ym0) for a in Ym[:min(P, 50)])
    log(f'  置換(先頭 {min(P, 50)} 個)のうち A036 の置換(先頭 {min(P, 50)} 個)と同じもの: {nsame_p}')
    Yall = np.vstack([y, Ym])
    inner = [make_splits(y[tr], mc[tr], a36.N_INNER, 1, INNER_SEED) for r, f, tr, te in sp]

    # ---- 確認3: 置換したラベルで内側の分割が変わらない
    ok3 = True
    for j in range(3):
        tr = sp[j][2]
        for i in range(min(20, P)):
            alt = make_splits(Ym[i][tr], mc[tr], a36.N_INNER, 1, INNER_SEED)
            ok3 &= all(np.array_equal(a[3], b[3]) for a, b in zip(alt, inner[j]))
    log(f'  確認3 置換したラベル(20個)で内側の分割が変わらない(先頭3 fold): {ok3}')
    if not ok3:
        raise SystemExit('内側の分割が置換で変わる。止めて報告する')
    nin = [len(x) for x in inner]
    log(f'  内側の分割: 外側の各 fold で {min(nin)}〜{max(nin)} 分割、内側の学習件数 '
        f'{min(len(i[2]) for x in inner for i in x)}〜{max(len(i[2]) for x in inner for i in x)}')

    # ---- 確認4: 双対の Ridge = RidgeNTrain(先頭 fold、観測ラベル、NP、乱数10)
    tr, te = sp[0][2], sp[0][3]
    Ftr, Fte = s6._one_fold('minirocket', seeds[0], Xs['NP'], tr, te)
    d, a = a36.ridge_dec(Ftr, Fte, y[tr][None, :])
    ref = s6.RidgeNTrain().fit(Ftr, y[tr])
    ok4 = np.isclose(a[0] * len(tr), ref.alpha_) and np.allclose(d[0], ref.decision_function(Fte), rtol=1e-7, atol=1e-10)
    log(f'  確認4 双対の Ridge が RidgeNTrain と同じ alpha・決定関数(先頭 fold): {ok4}')
    if not ok4:
        raise SystemExit('Ridge が一致しない。止めて報告する')

    use = sp if n_folds_limit is None else sp[:n_folds_limit]
    R = s6.N_REPEATS
    nest_seed, inp_seed, sel_all, rows = [], [], [], []
    S_nest = np.full((len(seeds), R, 120), np.nan)
    S_inp = {nm: np.full((len(seeds), R, 120), np.nan) for nm in INPUTS}
    t0 = time.time()
    for si, seed in enumerate(seeds):
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(a36.fold_job)(seed, Xs, Yall, tr, te, inner[j])
                                          for j, (r, f, tr, te) in enumerate(use))
        out_auc = np.stack([x[0] for x in res])
        sel = np.stack([x[2] for x in res])
        nest = np.take_along_axis(out_auc, sel[:, None, :], axis=1)[:, 0, :]
        nest_seed.append(np.nanmean(nest, axis=0))
        inp_seed.append(np.nanmean(out_auc, axis=0))
        sel_all.append(sel[:, 0])
        for (r, f, tr, te), x in zip(use, res):
            S_nest[si, r, te] = x[3][x[2][0]]
            for k, nm in enumerate(INPUTS):
                S_inp[nm][si, r, te] = x[3][k]
        amax = np.mean([x[4] for x in res], axis=0)
        in0 = np.stack([x[1][:, 0] for x in res])
        row = {'seed': seed, 'nest_auc': nest_seed[-1][0], **{f'auc_{nm}': inp_seed[-1][k, 0] for k, nm in enumerate(INPUTS)},
               **{f'sel_{nm}': np.mean(sel[:, 0] == k) for k, nm in enumerate(INPUTS)},
               **{f'inner_{nm}': np.nanmean(in0[:, k]) for k, nm in enumerate(INPUTS)},
               **{f'alpha_max_{nm}': amax[k] for k, nm in enumerate(INPUTS)}}
        rows.append(row)
        log(f'  乱数{seed}: 入れ子 {row["nest_auc"]:.4f}  ' + '  '.join(f'{nm} {row["auc_" + nm]:.4f}' for nm in INPUTS)
            + '  選択 ' + ' '.join(f'{nm} {row["sel_" + nm]:.2f}' for nm in INPUTS) + f'  [{time.time() - t0:.0f}s]')
        # ---- 確認1: NP の観測の全体 AUC を段階6 の別の経路(fold_features → eval_cached)で計算し直して一致(先頭の乱数だけ)
        if si == 0 and n_folds_limit is None:
            chk = s6.eval_cached(s6.fold_features('minirocket', seed, Xs['NP'], sp), y, sp).auc.mean()
            ok1 = np.isclose(chk, row['auc_NP'], rtol=0, atol=1e-9)
            log(f'  確認1 NP 乱数{seed} の全体 AUC {row["auc_NP"]:.6f} が段階6 の経路の値 {chk:.6f} と一致: {ok1}')
            if not ok1:
                raise SystemExit('別の経路の値と一致しない。止めて報告する')
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    nest_mean = np.mean(np.stack(nest_seed), axis=0)
    inp_mean = np.mean(np.stack(inp_seed), axis=0)
    np.save(os.path.join(out_dir, 'null_nest.npy'), nest_mean[1:])
    np.save(os.path.join(out_dir, 'null_inputs.npy'), inp_mean[:, 1:])
    np.save(os.path.join(out_dir, 'sel_obs.npy'), np.stack(sel_all))

    out = []
    obs, null = nest_mean[0], nest_mean[1:]
    p = (int(np.sum(null >= obs)) + 1) / (P + 1)
    lo, hi = a36.wilson(p, P)
    out.append({'role': '主', 'config': 'NEST(内側の CV で4入力から選択)', 'auc': obs, 'null_mean': null.mean(),
                'auc_null_q95': np.quantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P,
                'seed_min': per.nest_auc.min(), 'seed_max': per.nest_auc.max()})
    mx_obs = inp_mean[:, 0].max()
    mx_null = inp_mean[:, 1:].max(axis=0)
    pm = (int(np.sum(mx_null >= mx_obs)) + 1) / (P + 1)
    lo, hi = a36.wilson(pm, P)
    out.append({'role': '参考', 'config': f'MAXT(テストの AUC で4入力の最大 = {INPUTS[int(np.argmax(inp_mean[:, 0]))]})',
                'auc': mx_obs, 'null_mean': mx_null.mean(), 'auc_null_q95': np.quantile(mx_null, .95), 'p': pm,
                'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P})
    for k, nm in enumerate(INPUTS):
        nl = inp_mean[k, 1:]
        out.append({'role': '記述(新しい乱数・分割での各入力)', 'config': nm, 'auc': inp_mean[k, 0], 'null_mean': nl.mean(),
                    'auc_null_q95': np.quantile(nl, .95), 'p': (int(np.sum(nl >= inp_mean[k, 0])) + 1) / (P + 1),
                    'n_perm': P, 'seed_min': per['auc_' + nm].min(), 'seed_max': per['auc_' + nm].max(),
                    'sel_frac': per['sel_' + nm].mean(), 'inner_auc': per['inner_' + nm].mean(),
                    'alpha_at_max': per['alpha_max_' + nm].mean()})
    sm = pd.DataFrame(out)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    if n_folds_limit is None:
        cor = {nm: np.corrcoef(nest_mean[1:], inp_mean[k, 1:])[0, 1] for k, nm in enumerate(INPUTS)}
        log('\n[帰無の入れ子の AUC と各入力の帰無 AUC の相関(記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cor.items()))
        allres = {'NEST': {'S': S_nest, 'seed': [{'all_auc': r_['nest_auc']} for r_ in rows]}}
        for nm in ('NP', 'D_full'):
            allres[nm] = {'S': S_inp[nm], 'seed': [{'all_auc': r_['auc_' + nm]} for r_ in rows]}
        dd, boot = s39.diffs(allres, [('NEST', 'NP'), ('NEST', 'D_full')], meta, sp, n_boot,
                             f'分割 {SPLIT_SEED0}〜・乱数10〜19')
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
    log(f'A037({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-055')
    if args.part == 'trial':
        run(log, out_dir, SEEDS[:1], 20, 100, n_folds_limit=20)
    else:
        run(log, out_dir, SEEDS, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
