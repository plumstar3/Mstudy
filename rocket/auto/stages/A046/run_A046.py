"""
A046(AEXP-046): 開花日をずらした系列で学習データを増やす(時間シフトのデータ拡張、Q-066、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件。学習 fold の各圃場について、開花日を s 日ずらした窓(開花後 s+1〜s+59 日)の N_post を
段階38・A040 と同じ np_input で作り、コピーとして学習の行に加える(ラベルは元の圃場のもの)。テストは s = 0(= 段階39 の NP)。
  NP_sh3  s ∈ {−3, …, +3}(主)
  NP_sh1  s ∈ {−1, 0, +1}(参考)
  NP_sh0  s = 0 だけ(確認用。段階39 の乱数0 の保存値と一致すること)
θ(s)〜θ(s+59) に欠けがある、または 開花日 + s + 59 日 > 収穫日 のコピーは作らない。
MiniRocket(sktime、10000 → 9,996)と StandardScaler(with_mean=False)は学習 fold の s = 0 の系列だけで fit。
Ridge は alpha 候補 logspace(−3, 3, 10) × 学習の行数で、alpha は圃場単位の leave-one-out(同じ圃場のコピーをまとめて抜く)
の残差の2乗平均で選ぶ(sklearn の _RidgeGCV の eigen の式を圃場のブロックに広げたもの。コピー1つなら sklearn と同じ)。
置換は段階13 の perm_sets と同じ default_rng([0, i]) の市町村×年の中の並べ替え(圃場単位、コピーは引き継ぐ)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A046/run_A046.py --part prep    (入力を作る・確認)
  venv_rocket/Scripts/python auto/stages/A046/run_A046.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A046/run_A046.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A046/(試運転は trial/)、入力は rocket/auto/data/A046/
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A040'))
import run_A039 as a39  # noqa: E402
import run_A040 as a40  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A046')
DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A046')
SHIFTS = list(range(-3, 4))
CONFIGS = {'NP_sh3': ('主', [-3, -2, -1, 0, 1, 2, 3]), 'NP_sh1': ('参考', [-1, 0, 1])}
BASE_ALPHAS = np.asarray(s6.BASE_ALPHAS)
LO, HI = -6, 62          # θ(−6)〜θ(62)


# ---------------------------------------------------------------- 入力
def theta_range(meta):
    ts = pd.read_csv(s38.TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515]
    ts['date'] = pd.to_datetime(ts.date)
    ser = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    th = np.full((len(meta), HI - LO + 1), np.nan)
    for i, r in meta.iterrows():
        dates = pd.date_range(r.flower_date + pd.Timedelta(days=LO), periods=HI - LO + 1)
        th[i] = ser[(r.field_id, r.year)].reindex(dates).values
    return th


def part_prep(log):
    meta = a40.load_meta()
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    np39 = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    th = theta_range(meta)
    X = np.zeros((len(SHIFTS), len(meta), 59))
    ok = np.zeros((len(SHIFTS), len(meta)), bool)
    for k, s in enumerate(SHIFTS):
        a = s - 3 - LO                                    # θ(s−3) の列
        ths = th[:, a:a + 63]
        valid = np.isfinite(ths[:, 3:]).all(1) & (meta.flower_date + pd.Timedelta(days=s + 59) <= meta.harvest_date).values
        X[k, valid] = a40.np_input(ths[valid])
        ok[k] = valid
        log(f'  s = {s:+d}: コピーを作れる件 {valid.sum()} / 120(多収 {int(meta.y[valid].sum())} / 低収 '
            f'{int((1 - meta.y[valid]).sum())})、0でない日の割合 {np.mean(X[k, valid] != 0):.3f}')
    k0 = SHIFTS.index(0)
    same0 = ok[k0].all() and np.array_equal(X[k0], np39)
    log(f'  確認1 s = 0 の系列が段階39 の NP_X.npy と全120件で一致: {same0}')
    if not same0:
        raise SystemExit('段階39 の NP と一致しない。止めて報告する')
    for nm, (role, sh) in CONFIGS.items():
        idx = [SHIFTS.index(s) for s in sh]
        nc = ok[idx].sum(0)
        log(f'  [{nm}]({role}) 圃場あたりのコピー数: 平均 {nc.mean():.2f}、最小 {nc.min()}、最大 {nc.max()}、'
            f'多収 {nc[meta.y == 1].mean():.2f} / 低収 {nc[meta.y == 0].mean():.2f}、行の合計 {nc.sum()}')
    os.makedirs(DATA, exist_ok=True)
    np.save(os.path.join(DATA, 'NP_shift_X.npy'), X)
    np.save(os.path.join(DATA, 'NP_shift_ok.npy'), ok)
    # 記述: ずらしたコピーと s = 0 の相関(0でない日の位置の重なり)
    for s in SHIFTS:
        k = SHIFTS.index(s)
        both = ok[k]
        ov = np.mean([np.mean((X[k, i] != 0) & (X[k0, i] != 0)) / max(np.mean(X[k0, i] != 0), 1e-9) for i in np.flatnonzero(both)])
        log(f'    s = {s:+d}: s = 0 の雨の直後の日のうち同じ「窓の中の位置」でも0でない割合 {ov:.3f}')


# ---------------------------------------------------------------- 圃場単位の LOO で alpha を選ぶ Ridge
def group_ridge(Ftr, Fte, groups, Y, alphas):
    """Y: (n_rows, m) の ±1。戻り値: 決定関数 (m, n_te)、選んだ alpha の位置 (m,)。
    sklearn 1.5.1 の _RidgeGCV(eigen、切片は K + 1 と intercept_dim の重み0)と同じ式で、
    LOO の残差 c_i / G_ii を圃場のブロックの (G_gg)^−1 c_g に置き換えたもの。"""
    n = len(Ftr)
    X_offset = Ftr.mean(0)
    Xc = Ftr - X_offset
    ev, Q = linalg.eigh(Xc @ Xc.T + 1.0)
    idim = np.argmax(np.abs(np.full(n, 1 / np.sqrt(n)) @ Q))
    y_off = Y.mean(0)
    QTy = Q.T @ (Y - y_off)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    best_s = np.full(Y.shape[1], -np.inf)
    best_c = np.zeros_like(Y)
    best_a = np.zeros(Y.shape[1], int)
    for ai, a in enumerate(alphas):
        w = 1.0 / (ev + float(a))
        w[idim] = 0
        c = Q @ (w[:, None] * QTy)
        sse = np.zeros(Y.shape[1])
        for b in blocks:
            if len(b) == 1:
                e = c[b] / (w * Q[b] ** 2).sum()
            else:
                Gb = (Q[b] * w) @ Q[b].T
                e = np.linalg.solve(Gb, c[b])
            sse += (e ** 2).sum(0)
        sc = -sse / n
        upd = sc > best_s                     # 同点は先の alpha(sklearn と同じ)
        best_s[upd], best_a[upd] = sc[upd], ai
        best_c[:, upd] = c[:, upd]
    dec = ((Fte - X_offset) @ Xc.T) @ best_c + y_off
    return dec.T, best_a


def fold_job(seed, X0, Xs, oks, tr, te, Yall):
    """1つの fold。Xs: (コピーの種類, 120, 59)、oks: 同じ形の bool。Yall: (m, 120) の {0, 1}(行0 = 観測)。"""
    tf = make_pipeline(s6.Panel('minirocket', random_state=seed), StandardScaler(with_mean=False)).fit(X0[tr])
    rows, grp = [], []
    for Xk, ok in zip(Xs, oks):
        sel = tr[ok[tr]]
        rows.append(Xk[sel])
        grp.append(sel)
    grp = np.concatenate(grp)
    Ftr = tf.transform(np.concatenate(rows)[:, None, :])
    Fte = tf.transform(X0[te])
    Y = (2.0 * Yall[:, grp] - 1.0).T
    dec, ai = group_ridge(np.asarray(Ftr), np.asarray(Fte), grp, Y, BASE_ALPHAS * len(grp))
    return dec, ai, len(grp)


def auc_rows(dec, Yte):
    """行ごとの ROC-AUC(同点は平均順位 = roc_auc_score と同じ)。片方のクラスしかない行は NaN。"""
    r = rankdata(dec, axis=1)
    n1 = Yte.sum(1)
    n0 = Yte.shape[1] - n1
    with np.errstate(invalid='ignore', divide='ignore'):
        a = ((r * Yte).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a[(n1 == 0) | (n0 == 0)] = np.nan
    return a


def run_config(nm, shifts, X0, XS, OK, meta, sp, seeds, PI, log, out_dir):
    part = os.path.join(out_dir, f'partial_{nm}.pkl')
    tag = {'seeds': seeds, 'P': len(PI), 'n': len(meta), 'shifts': shifts}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'\n[{nm}] 途中結果を読み込んだ')
            return saved['out']
    y = meta.y.values
    P = len(PI)
    idx = [SHIFTS.index(s) for s in shifts]
    Xs, oks = XS[idx], OK[idx]
    Yall = np.vstack([y, y[PI]]).astype(float)
    S = np.full((len(seeds), s6.N_REPEATS, len(y)), np.nan)
    nulls, seed_rows = [], []
    for si, seed in enumerate(seeds):
        t0 = time.time()
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(fold_job)(seed, X0, Xs, oks, tr, te, Yall) for r, f, tr, te in sp)
        A = np.full((len(sp), P + 1), np.nan)
        Bc = np.full((len(sp), P + 1), np.nan)
        for k, ((r, f, tr, te), (dec, ai, nr)) in enumerate(zip(sp, res)):
            S[si, r, te] = dec[0]
            Yte = Yall[:, te]
            A[k] = auc_rows(dec, Yte)
            Bc[k] = a39.bacc_rows(dec, Yte)
        amax = len(BASE_ALPHAS) - 1
        row = {'config': nm, 'seed': seed, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
               'alpha_at_max': np.mean([x[1][0] == amax for x in res]),
               'alpha_at_max_perm': np.mean([(x[1][1:] == amax).mean() for x in res]) if P else np.nan,
               'alpha_at_min': np.mean([x[1][0] == 0 for x in res]),
               'rows_mean': np.mean([x[2] for x in res])}
        seed_rows.append(row)
        nulls.append(np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)])
        log(f'    {nm} 乱数{seed}: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}  alpha 上限 {row["alpha_at_max"]:.2f}'
            f'(置換 {row["alpha_at_max_perm"]:.2f})・下限 {row["alpha_at_min"]:.2f}  学習の行 {row["rows_mean"]:.0f}  '
            f'[{time.time() - t0:.0f}s]')
    null = np.mean(np.stack(nulls), 0)
    np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
    out = {'S': S, 'seed': seed_rows, 'null': null}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    return out


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values
    X0 = np.load(os.path.join(D39, 'NP_X.npy'))
    XS = np.load(os.path.join(DATA, 'NP_shift_X.npy'))
    OK = np.load(os.path.join(DATA, 'NP_shift_ok.npy'))
    assert np.array_equal(XS[SHIFTS.index(0)], X0[:, 0, :]) and OK[SHIFTS.index(0)].all()
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([0, i])) for i in range(P)]).reshape(P, len(y))
    ok_perm = np.array_equal(y[PI], s13.perm_sets('median', meta, P)[0])
    log(f'  確認2 置換の並べ方が段階13 の perm_sets のラベルと一致: {ok_perm}')
    assert ok_perm
    refs = a39.load_ref(seeds)

    # 確認3: コピー1つ(s = 0 だけ)で段階39 の乱数0 の全体 AUC と一致
    chk = run_config('NP_sh0', [0], X0, XS, OK, meta, sp, [0], PI[:0], log, out_dir)
    a0, sv = chk['seed'][0]['all_auc'], refs['seed'][0]['all_auc']
    ok3 = np.isclose(a0, sv, rtol=0, atol=1e-9)
    log(f'  確認3 s = 0 だけの経路の乱数0 の全体 AUC {a0:.6f} が段階39 の保存値 {sv:.6f} と一致: {ok3}')
    if not ok3:
        raise SystemExit('段階39 の保存値と一致しない。止めて報告する')

    t0 = time.time()
    res, rows = {}, []
    for nm, (role, sh) in CONFIGS.items():
        log(f'\n[{nm}]({role}、s = {sh})')
        res[nm] = run_config(nm, sh, X0, XS, OK, meta, sp, seeds, PI, log, out_dir)
        per = pd.DataFrame(res[nm]['seed'])
        a = per.all_auc.mean()
        null = res[nm]['null'][:, 1]
        p = (int(np.sum(null >= a)) + 1) / (P + 1)
        pb = (int(np.sum(res[nm]['null'][:, 0] >= per.all_bacc.mean())) + 1) / (P + 1)
        lo, hi = a39.wilson(p, P)
        rows.append({'role': role, 'config': nm, 'shifts': str(sh), 'n': 120, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                     'n_perm': P, 'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
                     'bacc': per.all_bacc.mean(), 'p_bacc': pb, 'null_mean': np.nanmean(null),
                     'null_sd': np.nanstd(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean(),
                     'alpha_at_min': per.alpha_at_min.mean(), 'rows_mean': per.rows_mean.mean()})
        log(f'  {nm}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 {np.nanmean(null):.4f}・'
            f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
    per = pd.DataFrame(refs['seed'])
    rows.append({'role': '参照(段階39 の保存済み)', 'config': 'NP', 'shifts': '[0]', 'n': 120,
                 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(),
                 'seed_max': per.all_auc.max(), 'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    allres = {**res, 'NP': refs}
    pairs = [('NP_sh3', 'NP'), ('NP_sh1', 'NP'), ('NP_sh3', 'NP_sh1')]
    dd, boot = s39.diffs(allres, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    Cs, Cb, N0, Nb = {}, {}, None, None
    for nm in ['NP_sh3', 'NP_sh1', 'NP']:
        C, Nn = s27.pair_sums(allres[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Nb = Nn * ~same if Nb is None else Nb
        Cs[nm], Cb[nm] = C * same, C * ~same
    bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
    for a_, b_ in pairs[:2]:
        dW = bootW[a_] - bootW[b_]
        dd = pd.concat([dd, pd.DataFrame([{'set': '地域内 W のペアだけ', 'comparison': f'{a_} − {b_}',
                                           'point_pooled_pairs': pooledW[a_] - pooledW[b_], 'boot_q025': dW.quantile(.025),
                                           'boot_q975': dW.quantile(.975), 'boot_frac_pos': (dW > 0).mean(),
                                           'n_boot': n_boot}])], ignore_index=True)
    log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    log('  集団をまたぐペアの合算 AUC(記述): ' + '  '.join(f'{k} {Cb[k].sum() / Nb.sum():.4f}' for k in Cb))
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~NP': np.nanmean([np.corrcoef(S[a_][si, rr], S['NP'][si, rr])[0, 1]
                                    for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_ in ('NP_sh3', 'NP_sh1')}
    log('\n[OOF スコアの Pearson 相関(記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    ps = pd.concat([pd.DataFrame(res[nm]['seed']) for nm in CONFIGS] + [per.assign(config='NP')])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC と alpha 上限の割合]\n'
        + ps.pivot_table(index='seed', columns='config', values=['all_auc', 'alpha_at_max']).round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A046({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-066')
    if args.part == 'prep':
        part_prep(log)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
