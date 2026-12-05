"""
A036(AEXP-036): 入力の選択を入れ子の CV に含めた精度(Q-054、計算の前に plan_queue.md に記入)。

候補 R_full・D_full・N_full(段階41)・NP(段階39)。外側は主の評価 make_splits(y, muniCd, 5, 20, 0)、
外側の各学習データの中で make_splits(y_tr, muniCd_tr, 4, 1, 0) の内側の CV を行い、内側の検証の AUC の平均が
最も高い候補を選ぶ(同点は NP → N_full → D_full → R_full)。選んだ候補で外側のテストを採点する。
置換(市町村×年の中、段階39・41 と同じ1000回)ごとに内側の選択もやり直す。
主: 入れ子の手順の全体 AUC の置換 p。参考: 4入力の全体 AUC の最大値の max-T の p。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A036/run_A036.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A036/run_A036.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A036/(試運転は trial/)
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
from scipy import linalg
from scipy.stats import rankdata

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A036')
INPUTS = ['NP', 'N_full', 'D_full', 'R_full']  # 同点のときの優先の順
REF = {'NP': os.path.join(O39, 'partial_NP.pkl'), 'N_full': os.path.join(O41, 'partial_N_full.pkl'),
       'D_full': os.path.join(O41, 'partial_D_full.pkl'), 'R_full': os.path.join(O41, 'partial_R_full.pkl')}
NULL_REF = {'NP': os.path.join(O39, 'null_NP.npy'), 'N_full': os.path.join(O41, 'null_N_full.npy'),
            'D_full': os.path.join(O41, 'null_D_full.npy'), 'R_full': os.path.join(O41, 'null_R_full.npy')}
BASE = np.asarray(s6.BASE_ALPHAS)
N_INNER = 4


# ---------------------------------------------------------------- Ridge(置換をまとめて解く、双対の形)
def ridge_dec(Ftr, Fte, Ytr):
    """RidgeNTrain を Ytr の各行で学習したときのテストの決定関数 (Q, n_te) と alpha / n_train (Q,)。
    段階6 の _batched_ridge と同じ式。テストの決定関数を (Fte − 平均) Xcᵀ cᵀ + y 平均 の順に計算する。"""
    n = len(Ftr)
    alphas = BASE * n
    mu = Ftr.mean(axis=0)
    Xc = Ftr - mu
    eigvals, Q = linalg.eigh(Xc @ Xc.T + 1.0)
    intercept_dim = np.argmax(np.abs(np.full(n, 1 / np.sqrt(n)) @ Q))
    Y = (2.0 * Ytr - 1.0).T
    yo = Y.mean(axis=0)
    QTy = Q.T @ (Y - yo)
    scores, cs = [], []
    for a in alphas:
        w = 1.0 / (eigvals + float(a))
        w[intercept_dim] = 0
        c = Q @ (w[:, None] * QTy)
        gdiag = (w * Q ** 2).sum(axis=-1)
        scores.append(-((c / gdiag[:, None]) ** 2).mean(axis=0))
        cs.append(c)
    scores = np.array(scores)
    best = np.argmax(scores, axis=0)
    P = Ytr.shape[0]
    c_best = np.stack(cs)[best, :, np.arange(P)]  # (P, n)
    Kte = (Fte - mu) @ Xc.T
    dec = Kte @ c_best.T + yo
    return dec.T, BASE[best]


def auc_rows(dec, Y):
    """行ごとの AUC(同点は 0.5)。片方のクラスだけの行は NaN。"""
    r = rankdata(dec, axis=1)
    Yf = Y.astype(float)
    n1 = Yf.sum(axis=1)
    n0 = Y.shape[1] - n1
    with np.errstate(invalid='ignore', divide='ignore'):
        a = ((r * Yf).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.where((n1 > 0) & (n0 > 0), a, np.nan)


# ---------------------------------------------------------------- 1つの外側の fold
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
    sel = np.argmax(filled, axis=0)  # 同点は INPUTS の順で先のもの
    return out_auc, in_auc, sel, dec0, amax


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def load_ref(path, seeds):
    saved = pickle.load(open(path, 'rb'))
    assert saved['tag']['n'] == 120 and list(saved['tag']['seeds'][:len(seeds)]) == list(seeds)
    out = saved['out']
    return {'S': out['S'][:len(seeds)], 'seed': [r for r in out['seed'] if r['seed'] in seeds]}


def run(log, out_dir, seeds, P, n_boot, n_folds_limit=None):
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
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
    Xs = {'NP': np.load(os.path.join(D39, 'NP_X.npy'))}
    for nm in INPUTS[1:]:
        Xs[nm] = np.load(os.path.join(D41, f'{nm}_X.npy'))
    for nm, X in Xs.items():
        assert X.shape == (120, 1, 59) and np.isfinite(X).all(), nm
    sp = make_splits(y, mc, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価(外側)')
    Ym = s13.perm_sets('median', meta, P)[0]
    Yall = np.vstack([y, Ym])
    inner = [make_splits(y[tr], mc[tr], N_INNER, 1, 0) for r, f, tr, te in sp]

    # ---- 確認3: 置換したラベルで内側の分割が変わらない
    ok3 = True
    for j in range(3):
        tr = sp[j][2]
        for i in range(min(20, P)):
            alt = make_splits(Ym[i][tr], mc[tr], N_INNER, 1, 0)
            ok3 &= all(np.array_equal(a[3], b[3]) for a, b in zip(alt, inner[j]))
    log(f'  確認3 置換したラベル(20個)で内側の分割が変わらない(先頭3 fold): {ok3}')
    if not ok3:
        raise SystemExit('内側の分割が置換で変わる。止めて報告する')
    nin = [len(x) for x in inner]
    log(f'  内側の分割: 外側の各 fold で {min(nin)}〜{max(nin)} 分割、内側の学習件数 '
        f'{min(len(i[2]) for x in inner for i in x)}〜{max(len(i[2]) for x in inner for i in x)}')

    # ---- 確認4: 双対の Ridge = RidgeNTrain(先頭 fold、観測ラベル、NP、乱数0)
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
    K, Qn, R = len(INPUTS), P + 1, s6.N_REPEATS
    nest_seed, inp_seed, sel_all, S_nest, S_inp, rows = [], [], [], np.full((len(seeds), R, 120), np.nan), {}, []
    for nm in INPUTS:
        S_inp[nm] = np.full((len(seeds), R, 120), np.nan)
    t0 = time.time()
    for si, seed in enumerate(seeds):
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(seed, Xs, Yall, tr, te, inner[j])
                                          for j, (r, f, tr, te) in enumerate(use))
        out_auc = np.stack([x[0] for x in res])  # (F, K, Q)
        sel = np.stack([x[2] for x in res])      # (F, Q)
        nest = np.take_along_axis(out_auc, sel[:, None, :], axis=1)[:, 0, :]  # (F, Q)
        nest_seed.append(np.nanmean(nest, axis=0))
        inp_seed.append(np.nanmean(out_auc, axis=0))  # (K, Q)
        sel_all.append(sel[:, 0])
        for j, ((r, f, tr, te), x) in enumerate(zip(use, res)):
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
        # ---- 確認1: 4入力の観測の全体 AUC が保存値と一致(全 fold のときだけ)
        if n_folds_limit is None:
            for k, nm in enumerate(INPUTS):
                sv = [x['all_auc'] for x in refs[nm]['seed'] if x['seed'] == seed][0]
                if not np.isclose(row['auc_' + nm], sv, rtol=0, atol=1e-9):
                    log(f'  確認1 失敗: {nm} 乱数{seed} {row["auc_" + nm]:.10f} 対 保存値 {sv:.10f}')
                    raise SystemExit('保存値と一致しない。止めて報告する')
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    if n_folds_limit is None:
        log('  確認1 4入力の観測の全体 AUC(全乱数)が段階39・41 の保存値と一致: True')
    nest_mean = np.mean(np.stack(nest_seed), axis=0)  # (Q,)
    inp_mean = np.mean(np.stack(inp_seed), axis=0)     # (K, Q)
    np.save(os.path.join(out_dir, 'null_nest.npy'), nest_mean[1:])
    np.save(os.path.join(out_dir, 'null_inputs.npy'), inp_mean[:, 1:])
    np.save(os.path.join(out_dir, 'sel_obs.npy'), np.stack(sel_all))

    # ---- 確認2: 入力ごとの帰無分布と保存値
    if n_folds_limit is None:
        for k, nm in enumerate(INPUTS):
            sv = np.load(NULL_REF[nm])
            sv = sv[:, 1] if sv.ndim == 2 else sv
            m = min(len(sv), P)
            log(f'  確認2 {nm}: 置換の全体 AUC と保存値の差の最大 {np.max(np.abs(inp_mean[k, 1:m + 1] - sv[:m])):.2e}(置換 {m} 個)')

    # ---- 主: 入れ子の p、参考: max-T の p
    out = []
    obs = nest_mean[0]
    null = nest_mean[1:]
    p = (int(np.sum(null >= obs)) + 1) / (P + 1)
    lo, hi = wilson(p, P)
    out.append({'role': '主', 'config': 'NEST(内側の CV で4入力から選択)', 'auc': obs, 'null_mean': null.mean(),
                'auc_null_q95': np.quantile(null, .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P,
                'seed_min': per.nest_auc.min(), 'seed_max': per.nest_auc.max()})
    mx_obs = inp_mean[:, 0].max()
    mx_null = inp_mean[:, 1:].max(axis=0)
    pm = (int(np.sum(mx_null >= mx_obs)) + 1) / (P + 1)
    lo, hi = wilson(pm, P)
    out.append({'role': '参考', 'config': f'MAXT(テストの AUC で4入力の最大 = {INPUTS[int(np.argmax(inp_mean[:, 0]))]})',
                'auc': mx_obs, 'null_mean': mx_null.mean(), 'auc_null_q95': np.quantile(mx_null, .95), 'p': pm,
                'wilson_lo': lo, 'wilson_hi': hi, 'n_perm': P})
    for k, nm in enumerate(INPUTS):
        nl = inp_mean[k, 1:]
        out.append({'role': '記述(段階39・41 の再計算)', 'config': nm, 'auc': inp_mean[k, 0], 'null_mean': nl.mean(),
                    'auc_null_q95': np.quantile(nl, .95), 'p': (int(np.sum(nl >= inp_mean[k, 0])) + 1) / (P + 1),
                    'n_perm': P, 'seed_min': per['auc_' + nm].min(), 'seed_max': per['auc_' + nm].max(),
                    'sel_frac': per['sel_' + nm].mean(), 'inner_auc': per['inner_' + nm].mean(),
                    'alpha_at_max': per['alpha_max_' + nm].mean()})
    sm = pd.DataFrame(out)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    # ---- 置換の中で選ばれた入力の割合(記述)
    if n_folds_limit is None:
        # 置換ごとの選択は保存していないので、帰無の入れ子の AUC と各入力の帰無 AUC の相関で記述
        cor = {nm: np.corrcoef(nest_mean[1:], inp_mean[k, 1:])[0, 1] for k, nm in enumerate(INPUTS)}
        log('\n[帰無の入れ子の AUC と各入力の帰無 AUC の相関(記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cor.items()))

    # ---- 差(市町村単位のクラスターブートストラップ)
    if n_folds_limit is None:
        allres = {'NEST': {'S': S_nest, 'seed': [{'all_auc': r_['nest_auc']} for r_ in rows]},
                  'NP': refs['NP'], 'D_full': refs['D_full']}
        assert np.allclose(np.nan_to_num(S_inp['NP']), np.nan_to_num(refs['NP']['S']), rtol=1e-6, atol=1e-9)
        dd, boot = s39.diffs(allres, [('NEST', 'NP'), ('NEST', 'D_full')], meta, sp, n_boot, '主の評価・乱数0〜9')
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
    log(f'A036({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-054')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100, n_folds_limit=20)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
