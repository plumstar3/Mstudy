"""
A035(AEXP-035): 学習時だけ MiniRocket の特徴量を市町村×年の中で中心化する NP(Q-052、計算の前に plan_queue.md に記入)。

入力は段階39 の NP(120, 1, 59)。各 fold で段階39 と同じ MiniRocket(9,996)→ StandardScaler(with_mean=False) を
学習データの生の特徴量で fit したあと:
  NP_wc   学習側の特徴量から、学習側の市町村×年の集団ごとの平均を引く。テスト側はそのまま(主)
  NP_wc2  学習側に加え、テスト側もテスト fold の市町村×年の集団ごとの平均を引く(ラベルなし、transductive、参考)
その後 RidgeNTrain(段階39 と同じ)。中心化した X では Ridge の係数は集団ダミーを入れた固定効果モデルと同じになる。
段階27 の fold_features をこの実行の中だけ差し替え、評価は段階38 の run_mr(= 段階27 の run_input)をそのまま使う。
主: NP_wc の全体 AUC(置換1000回)と NP_wc − NP(段階39 の保存済み OOF スコア)の差。地域内 W の差は記述。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A035/run_A035.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A035/run_A035.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A035/(試運転は trial/)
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
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A035')
REF_NP = os.path.join(O39, 'partial_NP.pkl')
MODE = {'NP_wc': 'train', 'NP_wc2': 'both', 'NP_nocenter_chk': 'none'}
ROLE = {'NP_wc': '主', 'NP_wc2': '参考'}
s38.NAMES['NP_wc'] = 'NP の MiniRocket 特徴量を学習側だけ市町村×年の中で中心化'
s38.NAMES['NP_wc2'] = 'NP の MiniRocket 特徴量を学習側・テスト側とも市町村×年の中で中心化'
s38.NAMES['NP_nocenter_chk'] = '確認用(中心化なし)'

_orig_ff = s27.fold_features
GROUPS = None  # 市町村×年(meta.muniyear)の配列。run の中で設定


def center_by(F, g):
    """F の行を集団 g ごとに平均0にする(ラベルは使わない)。"""
    out = F.copy()
    for u in np.unique(g):
        m = g == u
        out[m] -= F[m].mean(axis=0)
    return out


def fold_features_wc(name, seed, X, sp):
    if name not in MODE:
        return _orig_ff(name, seed, X, sp)
    base = Parallel(n_jobs=s13.N_JOBS)(delayed(s6._one_fold)('minirocket', seed, X, tr, te) for r, f, tr, te in sp)
    mode = MODE[name]
    if mode == 'none':
        return base
    out = []
    for (r, f, tr, te), (Ftr, Fte) in zip(sp, base):
        Ftr_c = center_by(Ftr, GROUPS[tr])
        Fte_c = center_by(Fte, GROUPS[te]) if mode == 'both' else Fte
        out.append((Ftr_c, Fte_c))
    return out


def wilson(p, n, z=1.959964):
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def load_ref(path, seeds):
    saved = pickle.load(open(path, 'rb'))
    assert saved['tag']['n'] == 120 and saved['tag']['seeds'][:len(seeds)] == seeds
    out = saved['out']
    per = pd.DataFrame(out['seed'])
    return {'S': out['S'][:len(seeds)], 'seed': [r for r in out['seed'] if r['seed'] in seeds], 'per': per[per.seed.isin(seeds)]}


def diffs_W(res, pairs, meta, sp, n_boot):
    """同じ市町村×年のペア(地域内 W)だけに絞った差のクラスターブートストラップ(記述)。"""
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    names = sorted({x for p in pairs for x in p})
    Cs, N0 = {}, None
    for nm in names:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn * same if N0 is None else N0
        Cs[nm] = C * same
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        rows.append({'set': '地域内 W のペアだけ', 'comparison': f'{a} − {b}', 'point_pooled_pairs': pooled[a] - pooled[b],
                     'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(),
                     'n_boot': n_boot, 'n_pairs_per_scoring': N0.sum() / (res[a]['S'].shape[0] * s6.N_REPEATS)})
    return pd.DataFrame(rows), pooled


def run(log, out_dir, seeds, P, n_boot):
    global GROUPS
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団・'
        f'{meta.muniCd.nunique()} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    GROUPS = meta.muniyear.to_numpy(dtype=str)
    y = meta.y.values
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    assert X.shape == (120, 1, 59)
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主の評価')
    # 集団が学習かテストの片方にまるごと入ること
    ok_grp = all(len(set(GROUPS[tr]) & set(GROUPS[te])) == 0 for r, f, tr, te in sp)
    log(f'  確認0 市町村×年の集団が学習とテストにまたがらない: {ok_grp}')
    assert ok_grp
    s27.fold_features = fold_features_wc

    # ---- 確認1: 中心化を切った経路で段階39 の乱数0 の全体 AUC と一致
    refs = load_ref(REF_NP, seeds)
    chk = s6.eval_cached(fold_features_wc('NP_nocenter_chk', 0, X, sp), y, sp).auc.mean()
    sv = refs['per'].query('seed == 0').all_auc.iloc[0]
    ok = np.isclose(chk, sv, rtol=0, atol=1e-12)
    log(f'  確認1 中心化なしの経路の乱数0 の全体 AUC {chk:.6f} が段階39 の保存値 {sv:.6f} と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')
    # ---- 確認2・3: 中心化の中身
    base0 = fold_features_wc('NP_nocenter_chk', 0, X, sp[:3])
    for nm in ROLE:
        ff = fold_features_wc(nm, 0, X, sp[:3])
        mx_tr, te_same, mx_te = 0.0, True, 0.0
        for (r, f, tr, te), (Ftr, Fte), (Btr, Bte) in zip(sp[:3], ff, base0):
            for u in np.unique(GROUPS[tr]):
                mx_tr = max(mx_tr, np.abs(Ftr[GROUPS[tr] == u].mean(axis=0)).max())
            if MODE[nm] == 'train':
                te_same &= np.array_equal(Fte, Bte)
            else:
                for u in np.unique(GROUPS[te]):
                    mx_te = max(mx_te, np.abs(Fte[GROUPS[te] == u].mean(axis=0)).max())
        log(f'  確認2 {nm}: 学習側の集団平均の最大の絶対値 {mx_tr:.2e}' +
            (f'、テスト側は元の特徴量のまま: {te_same}' if MODE[nm] == 'train' else f'、テスト側の集団平均の最大 {mx_te:.2e}'))
        if mx_tr > 1e-8 or not te_same or mx_te > 1e-8:
            raise SystemExit('中心化が想定どおりでない。止めて報告する')

    # ---- 本体
    t0 = time.time()
    res, rows = {}, []
    for nm in ROLE:
        res[nm] = s38.run_mr(nm, X, meta, sp, seeds, P, log, out_dir)
        r = {x['metric']: x for x in res[nm]['summary']}
        a = r['all_auc']
        null = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        p = (int(np.sum(null >= a['mean'])) + 1) / (P + 1)
        assert np.isclose(p, a['p'])
        lo, hi = wilson(p, P)
        rows.append({'role': ROLE[nm], 'config': nm, 'n': 120,
                     'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P,
                     'auc': a['mean'], 'seed_min': a['seed_min'], 'seed_max': a['seed_max'],
                     'bacc': r['all_bacc']['mean'], 'p_bacc': r['all_bacc']['p'],
                     'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                     'mc_se': np.sqrt(p * (1 - p) / P), 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                     'alpha_at_max': a.get('alpha_at_max'), 'W': r['W']['mean'], 'p_W': r['W'].get('p', np.nan),
                     'B': r['B']['mean'], 'p_B': r['B'].get('p', np.nan)})
        log(f'  {nm}: AUC {a["mean"]:.4f}、95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]')
    per = refs['per']
    rows.append({'role': '参照(段階39 の保存済み)', 'config': 'NP', 'n': 120,
                 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'auc': per.all_auc.mean(), 'seed_min': per.all_auc.min(),
                 'seed_max': per.all_auc.max(), 'bacc': per.all_bacc.mean(), 'alpha_at_max': per.alpha_at_max.mean(),
                 'W': per.W.mean(), 'B': per.B.mean()})
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[まとめ]  [{time.time() - t0:.0f}s]\n' + sm.round(4).to_string(index=False))

    # ---- 差(市町村単位のクラスターブートストラップ)
    allres = {**res, 'NP': refs}
    pairs = [('NP_wc', 'NP'), ('NP_wc2', 'NP'), ('NP_wc2', 'NP_wc')]
    dd, boot = s39.diffs(allres, pairs, meta, sp, n_boot, '主の評価・乱数0〜9(全ペア)')
    ddW, pooledW = diffs_W(allres, pairs[:1], meta, sp, n_boot)
    log(f'  確認 地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
    dd = pd.concat([dd, ddW], ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))

    # ---- 記述: OOF スコアの相関、乱数ごとの値
    S = {nm: allres[nm]['S'] for nm in allres}
    cors = {f'{a_}~{b_}': np.nanmean([np.corrcoef(S[a_][si, rr], S[b_][si, rr])[0, 1]
                                      for si in range(len(seeds)) for rr in range(S[a_].shape[1])])
            for a_, b_ in (('NP_wc', 'NP'), ('NP_wc2', 'NP'), ('NP_wc', 'NP_wc2'))}
    log('\n[OOF スコアの Pearson 相関(乱数・繰り返しの平均、記述)] ' + '  '.join(f'{k_} {v:.3f}' for k_, v in cors.items()))
    pd.DataFrame([cors]).to_csv(os.path.join(out_dir, 'score_corr.csv'), index=False, encoding='utf-8-sig')
    ps = pd.concat([pd.DataFrame(res[nm]['seed']) for nm in ROLE] + [per.assign(config='NP')])
    ps.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[乱数ごとの全体 AUC・W・B と alpha 上限の割合]\n'
        + ps.pivot_table(index='seed', columns='config', values=['all_auc', 'W', 'B', 'alpha_at_max']).round(3).to_string())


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
    log(f'A035({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-052')
    if args.part == 'trial':
        run(log, out_dir, [0], 20, 100)
    else:
        run(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
