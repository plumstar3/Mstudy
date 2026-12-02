"""
A012(AEXP-012): 市町村×年の中で中心化した圃場スカラーの LR(Q-016、AEXP-009 の続き)。

AEXP-009 で圃場スカラー(S_np・S_rise・S_both)の LR は AUC 0.40〜0.42 で、帰無分布の5%点を下回った。
これが集団の間の関係の向きの不一致によるのか、係数がほぼ0のモデルの CV の負の偏りによるのかを区別するため、
各圃場の値から同じ市町村×年(120件の中、自分を含む)の平均を引いた特徴量で同じ評価をする。
  C_np    [NP − 集団平均]
  C_rise  [rise_ev − 集団平均]
  C_both  [両方]
muniyear は muniCd の中に入れ子で、CV の groups は muniCd なので、中心化が学習側とテスト側をまたぐことはない(ラベルは使わない)。
評価は AEXP-009 と同じ(run_A009 の run_lr を使う)。上側の p(判定)に加えて下側の p と帰無分布の平均を出す。
差: C_* − NP(段階39)、C_* − S_*(AEXP-009 と同じ LR を計算し直したスコア)を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A012/run_A012.py --part trial   (置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A012/run_A012.py --part main    (本番)
出力: rocket/auto/outputs/A012/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27, s12, s5 = a9.s38, a9.s6, a9.s13, a9.s27, a9.s12, a9.s5
A009_OUT = a9.OUT_MAIN
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A012')
CFEATS = {'C_np': ['NP_c'], 'C_rise': ['rise_ev_c'], 'C_both': ['NP_c', 'rise_ev_c']}
MAIN = list(CFEATS)
a9.FEATS.update(CFEATS)


def lr_scores(F, y, sp):
    S = np.full((s6.N_REPEATS, len(y)), np.nan)
    for r, f, tr, te in sp:
        S[r, te] = s5.lr().fit(F[tr], y[tr]).decision_function(F[te])
    return np.repeat(S[None], 10, axis=0)


def low_side(null, v):
    return (1 + np.sum(null <= v)) / (1 + len(null))


def part_eval(log, out_dir, P, n_boot):
    log(f'\n==== 評価(置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s12.N_JOBS = s13.N_JOBS
    meta, f = a9.load_data(log)
    g = meta.muniyear.values
    for c in ['NP', 'rise_ev']:
        f[f'{c}_c'] = f[c] - f[c].groupby(g).transform('mean')
    # 入れ子の確認: 1つの muniyear は1つの muniCd だけ
    assert meta.groupby('muniyear').muniCd.nunique().max() == 1
    sizes = meta.groupby('muniyear').size()
    log(f'  集団の大きさ: {sizes.min()}〜{sizes.max()}(中央値 {sizes.median():.0f})。中心化後の集団平均の最大の絶対値 '
        f'{f.groupby(g)[["NP_c", "rise_ev_c"]].mean().abs().max().max():.2e}')
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    y = meta.y.values
    log('  [記述] 中心化した特徴量と y(学習なしの AUC / 多収・低収の平均 / 集団の間の分散の割合(中心化前))')
    for c in ['NP', 'rise_ev']:
        tot = f[c].var(ddof=0)
        within = f[f'{c}_c'].var(ddof=0)
        log(f'    {c}_c: AUC {roc_auc_score(y, f[c + "_c"]):.3f}(中心化前 {roc_auc_score(y, f[c]):.3f})  '
            f'多収 {f[c + "_c"][y == 1].mean():+.5f} / 低収 {f[c + "_c"][y == 0].mean():+.5f}  '
            f'集団の間の割合 {1 - within / tot:.3f}')
    log(f'    NP_c と rise_ev_c の Spearman: {stats.spearmanr(f.NP_c, f.rise_ev_c)[0]:+.3f}')
    res = {'NP': a9.load_np(meta, sp, log)}
    rows = []
    for nm, cols in CFEATS.items():
        row, out = a9.run_lr(nm, f[cols].to_numpy(float), meta, sp, P, log, out_dir)
        nl = np.load(os.path.join(out_dir, f'null_{nm}.npy'))[:, 1]
        row.update({'p_auc_low': low_side(nl, row['auc']), 'auc_null_mean': np.nanmean(nl),
                    'auc_null_q05': np.nanquantile(nl, .05)})
        log(f'    {nm}: 下側 p {row["p_auc_low"]:.4f}、帰無の平均 {row["auc_null_mean"]:.3f}、5%点 {row["auc_null_q05"]:.3f}')
        rows.append(row)
        res[nm] = out
    # AEXP-009 の S_*: 保存済みの帰無分布から下側の p と帰無の平均(記述)
    s9 = pd.read_csv(os.path.join(A009_OUT, 'auc_summary.csv'), encoding='utf-8-sig')
    srows = []
    for nm, cols in a9.FEATS.items():
        if nm in CFEATS:
            continue
        v = float(s9.loc[s9.config == nm, 'auc'].iloc[0])
        nl = np.load(os.path.join(A009_OUT, f'null_{nm}.npy'))[:, 1]
        S = lr_scores(f[cols].to_numpy(float), y, sp)
        v2 = np.nanmean([roc_auc_score(y[te], S[0, r, te]) for r, fo, tr, te in sp])
        assert abs(v - v2) < 1e-9, (nm, v, v2)
        res[nm] = {'S': S}
        srows.append({'config': f'{nm}(AEXP-009)', 'features': '+'.join(cols), 'auc': v, 'auc_null_q95': np.nanquantile(nl, .95),
                      'p_auc': (1 + np.sum(nl >= v)) / (1 + len(nl)), 'p_auc_low': low_side(nl, v),
                      'auc_null_mean': np.nanmean(nl), 'auc_null_q05': np.nanquantile(nl, .05), 'n_perm': len(nl)})
    log('  AEXP-009 の S_* のスコアを計算し直し、保存済みの AUC と一致を確認した')
    sm = pd.DataFrame(rows + srows)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    # 差
    Cs, N0 = {}, None
    names = ['NP'] + MAIN + ['S_np', 'S_rise', 'S_both']
    for nm in names:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn if N0 is None else N0
        assert np.array_equal(Nn, N0)
        Cs[nm] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    r = {x['metric']: x for x in res['NP']['summary']}
    fm = {'NP': r['all_auc']['mean'], **{rw['config']: rw['auc'] for rw in rows},
          **{rw['config'].split('(')[0]: rw['auc'] for rw in srows}}
    pairs = [(c, 'NP') for c in MAIN] + [('C_np', 'S_np'), ('C_rise', 'S_rise'), ('C_both', 'S_both')]
    drows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        drows.append({'comparison': f'{a} − {b}', 'point_fold_mean': fm[a] - fm[b], 'point_pooled_pairs': pooled[a] - pooled[b],
                      'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(),
                      'n_boot': n_boot})
    dd = pd.DataFrame(drows)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ]')
    cols = ['config', 'auc', 'auc_null_q95', 'p_auc', 'p_auc_low', 'auc_null_mean', 'auc_null_q05', 'bacc', 'W', 'p_W', 'B', 'p_B',
            'coef_NP_c', 'coef_rise_ev_c']
    log(sm[[c for c in cols if c in sm]].round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A012({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        part_eval(log, out_dir, 20, 100)
    else:
        part_eval(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
