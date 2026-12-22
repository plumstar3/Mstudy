"""
A128(AEXP-128): これまでの上位5つ(NP・MIL_GB・MIL_GBC・TDA_NP・ENS3)を拡張の評価(120 + 105 = 225件)で、
同じ分割・同じ置換で比べ直す(Q-149、事前に決定。計算の前に plan_queue.md と leaderboard.md に記入)。

  件        A092 の meta225.csv・NP_X225.npy(120件 = 段階39、105件 = 段階47 の確認用。ラベルはそれぞれの定義)
  分割      make_splits(y225, muniCd225, 5, 20, 0)
  置換      1000回、225件の市町村×年の中、default_rng([149, i])。5設定で同じ並べ方
  NP_x      段階39 と同じ MiniRocket → Ridge(A039 の fold_job、A113 の run_np)、カーネルの乱数 0〜9
  MIL_GB_x  A108 の fold_job(イベントの特徴量7個)
  MIL_GBC_x A120 の fold_job(7個 + 文脈の4個)
  TDA_NP_x  A110 の fold_job
  ENS3_x    A113 の ens_decs(テスト fold の中で手法ごとに z 化して平均、NP の乱数ごと)
  105件のイベントは A114 の events / holdout_theta(段階47 の X_NP_holdout と完全一致を確認)
  差        各手法 − NP_x(段階39 の diffs、市町村単位のクラスターブートストラップ、ペア合算)
  記述      拡張の fold の中のテストの120件側・105件側の AUC、W / B、OOF スコアの相関
  確認      (a) 225件・多収114 (b) NP_x の乱数ごとの AUC が A092 の NP_ext と 1e-6 で一致(置換なしの観測)
            (c) 120件側のイベント・袋が A108 と、文脈の4列が A120 の build と一致 (d) 置換は市町村×年の中だけ

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A128/run_A128.py --part trial   (置換20・NP は乱数0・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A128/run_A128.py --part main    (置換1000・NP は乱数0〜9・ブートストラップ2000)
出力: rocket/auto/outputs/A128/(試運転は trial/)
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys  # noqa: E402
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A108', 'A110', 'A113', 'A114', 'A120'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A108 as a108  # noqa: E402
import run_A110 as a110  # noqa: E402
import run_A113 as a113  # noqa: E402
import run_A114 as a114  # noqa: E402
import run_A120 as a120  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AO, 'A128')
D92 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A092')
NAMES = ['NP', 'MIL_GB', 'MIL_GBC', 'TDA_NP', 'ENS3']
MAIN120 = {'NP': (0.652, '段階39'), 'MIL_GB': (0.646, 'A108'), 'MIL_GBC': (0.654, 'A120'),
           'TDA_NP': (0.646, 'A110'), 'ENS3': (0.687, 'A113、分割 40〜59')}


def build(log):
    m = pd.read_csv(os.path.join(D92, 'meta225.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X3 = np.load(os.path.join(D92, 'NP_X225.npy'))
    ok_a = len(m) == 225 and int(m.y.sum()) == 114 and X3.shape == (225, 1, 59) and \
        (m.src.values[:120] == 'main120').all() and (m.src.values[120:] == 'hold105').all()
    log(f'  確認 (a) 225件・多収114・形 {X3.shape}・120件 → 105件の順: {ok_a}(多収 {int(m.y.sum())})')
    if not ok_a:
        raise SystemExit('件数・クラスの数が想定と違う。止めて報告する')

    # 120件のイベント(A114 の書き写し = A108 と一致を確認)
    F108, bag108, E108, meta108 = a108.build_instances(log)
    ok_o = np.array_equal(meta108.field_id.values, m.field_id.values[:120]) and \
        np.array_equal(meta108.year.values, m.year.values[:120])
    TH, m38 = s38.load_cases()
    th120, ok_t = s38.theta_ext(TH, m38)
    F120, bag120, NP120 = a114.events(th120)
    ok_ev = np.array_equal(F120, F108) and np.array_equal(bag120, bag108) and np.array_equal(NP120, X3[:120, 0, :])
    # 105件
    th, hmeta = a114.holdout_theta(log)
    Fh, bagh, NPh = a114.events(th)
    ok_h = np.array_equal(hmeta.field_id.values, m.field_id.values[120:]) and \
        np.array_equal(hmeta.year.values, m.year.values[120:]) and np.array_equal(NPh, X3[120:, 0, :])
    F7 = np.vstack([F120, Fh])
    bag = np.concatenate([bag120, bagh + 120])
    E = pd.DataFrame({'t_end': F7[:, 5].astype(int), 't_start': (F7[:, 5] - F7[:, 6] + 1).astype(int)})
    ok_e = np.array_equal(E.t_end.values[:len(F120)], E108.t_end.values) and \
        np.array_equal(E.t_start.values[:len(F120)], E108.t_start.values)
    C = a120.context_vec(F7, bag, E)
    C2 = a120.context_loop(F7, bag, E)
    F11_120 = a120.build(log)[0]
    ok_c = np.allclose(C, C2, rtol=0, atol=1e-12) and np.allclose(C[:len(F120)], F11_120[:, 7:], rtol=0, atol=1e-12)
    log(f'  確認 (c) 120件の順が段階39 と同じ {ok_o}、theta {ok_t}、イベント・袋・NP が A108 と一致 {ok_ev}、105件の順・NP が A092 と一致 {ok_h}、'
        f't_start / t_end が A108 と一致 {ok_e}、文脈の4列が2つの実装・A120 と一致 {ok_c}')
    if not (ok_o and ok_t and ok_ev and ok_h and ok_e and ok_c):
        raise SystemExit('入力の組み立てが既存と合わない。止めて報告する')
    nev = np.bincount(bag, minlength=225)
    log(f'  イベント 120件側 {len(F120)} 個・105件側 {len(Fh)} 個、イベント0個の件 {int((nev == 0).sum())}')
    F11 = np.c_[F7, C]
    F_tda = a110.tda_features(X3[:, 0, :].astype(np.float64), log, 'TDA_NP 225件')
    return m, X3, F7, F11, bag, F_tda


def sub_aucs(S, y, src, sp):
    """拡張の fold の中のテストの120件側・105件側の AUC(fold 平均、乱数の平均)"""
    out = {}
    for sub in ('main120', 'hold105'):
        v = []
        for k in range(S.shape[0]):
            a = []
            for r, f, tr, te in sp:
                t = te[src[te] == sub]
                a.append(a39.auc_or_nan(y[t], S[k, r, t]) if len(np.unique(y[t])) == 2 else np.nan)
            v.append(np.nanmean(a))
        out[sub] = float(np.mean(v))
    return out


def evaluate(log, out_dir, P, n_boot, seeds):
    s6.N_JOBS = s13.N_JOBS
    m, X3, F7, F11, bag, F_tda = build(log)
    y = m.y.values.astype(int)
    src = m.src.values
    sp = make_splits(y, m.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    mu = m.muniCd.values
    leak = sum(len(set(mu[tr]) & set(mu[te])) for r, f, tr, te in sp)
    nte = np.array([len(te) for r, f, tr, te in sp])
    n1 = np.array([(src[te] == 'main120').sum() for r, f, tr, te in sp])
    log(f'  分割: {len(sp)} fold、テストの件数 平均 {nte.mean():.1f}(うち120件側 {n1.mean():.1f})、学習とテストで重なる市町村 {leak}')
    assert leak == 0
    g = m.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(225), g, np.random.default_rng([149, i])) for i in range(P)]).reshape(P, 225)
    ok_d = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
    nmov = int((PI != np.arange(225)).any(axis=0).sum()) if P else 0
    log(f'  確認 (d) 置換は市町村×年の中だけ(全 {P} 回): {ok_d}。一度でも動く件 {nmov} / 225')
    if not ok_d:
        raise SystemExit('置換が市町村×年の中に収まっていない。止めて報告する')

    t0 = time.time()
    R = a113.evaluate_split(F_tda, F7, bag, X3, y, sp, PI, seeds, out_dir, 'ext', log)
    Yall = np.vstack([y, y[PI]]) if P else y[None, :]
    mgc = a113.run_simple(a120.fold_job, lambda tr, te: (F11, bag, tr, te, Yall), sp,
                          {'P': P, 'n': 225, 'feats': a120.FEATS, 'n_inst': len(bag)}, out_dir, 'MIL_GBC_ext', log)
    A, Bc, S = a113.fold_aucs(mgc, Yall, sp)
    R['MIL_GBC'] = {'A': A[None], 'B': Bc[None], 'S': S[None]}
    R['MIL_GBC']['auc_seed'] = np.nanmean(A[None][:, :, 0], axis=1)
    R['MIL_GBC']['auc'] = float(R['MIL_GBC']['auc_seed'].mean())
    R['MIL_GBC']['bacc'] = float(np.nanmean(Bc[:, 0]))
    if P:
        R['MIL_GBC']['null'] = np.nanmean(A[:, 1:], axis=0)
    log(f'  計算 {time.time() - t0:.0f} 秒')

    # 確認 (b): NP_x の乱数ごとの AUC = A092 の NP_ext
    ext92 = pd.read_csv(os.path.join(AO, 'A092', 'ext_per_seed.csv'), encoding='utf-8-sig').set_index('seed')
    dev = max(abs(R['NP']['auc_seed'][k] - ext92.loc[s, 'auc_ext_all']) for k, s in enumerate(seeds))
    ok_b = dev < 1e-6
    log(f'  確認 (b) NP_x の乱数ごとの AUC が A092 の NP_ext と一致: {ok_b}(差の最大 {dev:.2e})')
    if not ok_b:
        raise SystemExit('A092 の NP_ext を再現できない。止めて報告する')

    yr = m.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    nref = len(seeds)
    rows, res_b = [], {}
    for nm in NAMES:
        Sx = R[nm]['S']
        if Sx.shape[0] == 1:
            Sx = np.repeat(Sx, nref, axis=0)
        res_b[nm] = {'S': Sx, 'seed': [{'all_auc': R[nm]['auc']}]}
        C, Nn = s27.pair_sums(Sx, m, sp)
        sa = sub_aucs(R[nm]['S'], y, src, sp)
        row = {'config': f'{nm}_x', 'main120_auc_saved': MAIN120[nm][0], 'main120_src': MAIN120[nm][1],
               'ext_auc': R[nm]['auc'], 'seed_min': R[nm]['auc_seed'].min(), 'seed_max': R[nm]['auc_seed'].max(),
               'ext_bacc': R[nm]['bacc'], 'ext_test_main120_side': sa['main120'], 'ext_test_hold105_side': sa['hold105'],
               'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum(),
               'alpha_at_max': R[nm].get('alpha_max', np.nan), 'n_perm': P}
        if P:
            null = R[nm]['null']
            p = (int(np.sum(null >= R[nm]['auc'])) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            row.update({'null_mean': float(np.nanmean(null)), 'auc_null_q95': float(np.nanquantile(null, .95)),
                        'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}_ext.npy'), null)
        np.save(os.path.join(out_dir, f'scores_{nm}_ext.npy'), R[nm]['S'])
        rows.append(row)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ(拡張の評価 225件)]\n' + sm.round(4).to_string(index=False))

    if P:
        NL = np.stack([R[nm]['null'] for nm in NAMES], axis=1)
        mx = NL.max(axis=1)
        best = sm.ext_auc.max()
        log(f'\n[参考] 5設定の同じ置換の帰無の最大値による single-step max-T: 最高 {sm.config[sm.ext_auc.idxmax()]} {best:.4f} → '
            f'p {(int(np.sum(mx >= best)) + 1) / (P + 1):.4f}。帰無の AUC の相関\n'
            + pd.DataFrame(NL, columns=NAMES).corr().round(3).to_string())

    pairs = [(nm, 'NP') for nm in NAMES if nm != 'NP']
    dd, _ = s39.diffs(res_b, pairs, m, sp, n_boot, '拡張 225件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({nm: R[nm]['S'].mean(axis=(0, 1)) for nm in NAMES})
    cr = Sm.corr(method='spearman')
    cr.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + cr.round(3).to_string())
    pd.DataFrame({'seed': seeds, 'NP_x': R['NP']['auc_seed'], 'ENS3_x': R['ENS3']['auc_seed']}).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')

    # 判定(事前に決めた読み方)
    if P:
        sig = sm[sm.p < 0.05]
        better = [r.comparison for r in dd.itertuples() if r.boot_q025 > 0 and
                  float(sm.set_index('config').loc[r.comparison.split(' − ')[0] + '_x', 'p']) < 0.05]
        if better:
            msg = f'読み方1: {better} は拡張の評価で NP より良い'
        elif len(sig):
            msg = f'読み方2: p < 0.05 は {list(sig.config)}、NP との差の区間はどれも0を含む → 順位は決まらない'
        else:
            msg = '読み方3: どれも p ≥ 0.05 → 拡張の評価では偶然以上と言えない'
        log(f'\n[判定] {msg}')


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
    log(f'A128({args.part})  並列数 {s13.N_JOBS}  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-149')
    if args.part == 'trial':
        evaluate(log, out_dir, 20, 100, [0])
    else:
        evaluate(log, out_dir, 1000, 2000, list(range(10)))
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
