"""
A009(AEXP-009): 圃場ごとのスカラーだけの LR で NP の識別力を説明できるか(Q-015、AEXP-008 の続き)。

AEXP-008 で、日ごとに上昇量を除いても圃場単位では上昇量との相関が残った。
NP(MiniRocket、段階39 の 0.652)の識別力のうち、圃場ごとの1つの数で説明できる部分を見る。
特徴量は auto/outputs/A008/field_summaries.csv(雨の直後の日の NP の平均、イベントの上昇量の平均 rise_ev)。
  S_np    [NP の平均]
  S_rise  [rise_ev]
  S_both  [NP の平均, rise_ev]
評価: StandardScaler → LogisticRegression(C = 1、段階2・38 の基準線と同じ)、make_splits(y, muniCd, 5, 20, 0)、
置換は市町村×年の中で1000回(段階13 の perm_sets、先頭200回は段階39 の NP と同じ置換)。
差: S_* − NP(段階39 の保存済みのスコア、乱数0〜9)を市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A009\\run_A009.py --part trial   (置換20・ブートストラップ100、確認だけ)
  venv_rocket\\Scripts\\python auto\\stages\\A009\\run_A009.py --part main    (本番)
出力: rocket/auto/outputs/A009/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import evaluate, make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
s12, s5 = s13.s12, s13.s5
D39 = s39.NEW_DATA
O39 = s39.OUT_MAIN
A008_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A008')
A008_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A008')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A009')
FEATS = {'S_np': ['NP'], 'S_rise': ['rise_ev'], 'S_both': ['NP', 'rise_ev']}
MAIN = list(FEATS)


def load_data(log):
    meta = pd.read_csv(os.path.join(A008_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    f = pd.read_csv(os.path.join(A008_OUT, 'field_summaries.csv'), encoding='utf-8-sig')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    ok = (f.field_id.values == meta.field_id.values).all() and (f.year.values == meta.year.values).all()
    log(f'  {len(meta)} 件(多収 {int(meta.y.sum())})・{meta.muniyear.nunique()} 集団・{meta.muniCd.nunique()} 市町村。'
        f'field_summaries と meta の並びが一致 {ok}、欠測 {int(f[["NP", "rise_ev"]].isna().sum().sum())}')
    assert ok and f[['NP', 'rise_ev']].notna().all().all()
    return meta, f


def load_np(meta, sp, log):
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)
    assert saved['tag']['seeds'] == list(range(10)) and saved['tag']['P'] == 200 and saved['tag']['n'] == len(meta)
    out = saved['out']
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    re = s6.eval_cached(s6.fold_features('minirocket', 0, X, sp[:10]), meta.y.values, sp[:10])
    ok = np.allclose(re.auc.values, out['folds'][0].auc.values[:10], rtol=0, atol=1e-12)
    log(f'  段階39 の NP: 保存済みの結果を使う。乱数0の先頭10 fold の計算し直しが一致 {ok}')
    assert ok
    return out


def run_lr(name, F, meta, sp, P, log, out_dir):
    """段階38 の run_baseline と同じ計算に、W・B(記述)を足したもの。"""
    y = meta.y.values
    ps = s13.perm_sets('median', meta, P)
    t0 = time.time()
    decs = s12.lr_decisions(F, y, sp, ps[0])
    obs, null = s13.analyse(decs, meta, sp, ps)
    ref = evaluate(s5.lr(), F, y, sp)
    s13.check_obs(name, obs, ref, log)
    np.save(os.path.join(out_dir, f'null_{name}.npy'), null['all'])
    S = np.full((s6.N_REPEATS, len(y)), np.nan)
    for (r, f, tr, te), d in zip(sp, decs):
        S[r, te] = d[0]
    row = {'config': name, 'features': '+'.join(FEATS[name]), 'n': len(y), 'n_perm': P}
    for met, j, v in [('auc', 1, ref.auc.mean()), ('bacc', 0, ref.bacc.mean())]:
        nl = null['all'][:, j]
        row.update({met: v, f'{met}_null_q95': np.nanquantile(nl, .95), f'p_{met}': (1 + np.sum(nl >= v)) / (1 + P)})
    for t in ('W', 'B'):
        v = np.nanmean(obs[t][0])
        nl = null[t]
        row.update({t: v, f'{t}_null_q95': np.nanquantile(nl, .95), f'p_{t}': (1 + np.sum(nl >= v)) / (1 + P)})
    # 学習した係数の向き(全 fold の平均、標準化後)
    coefs = []
    for r, f, tr, te in sp:
        m = s5.lr().fit(F[tr], y[tr])
        coefs.append(m[-1].coef_[0])
    for k, c in zip(FEATS[name], np.mean(coefs, axis=0)):
        row[f'coef_{k}'] = c
    log(f'  {name}: 全体 AUC {row["auc"]:.3f}(q95 {row["auc_null_q95"]:.3f}、p = {row["p_auc"]:.4f})  bacc {row["bacc"]:.3f}  '
        f'W {row["W"]:.3f} / B {row["B"]:.3f}  [{time.time() - t0:.0f}s]')
    # LR は乱数を使わないので、NP(乱数10通り)とペアの採点回数をそろえるため10通りに複製する(段階38 と同じ)
    return row, {'S': np.repeat(S[None], 10, axis=0), 'folds': ref.assign(config=name)}


def part_eval(log, out_dir, P, n_boot):
    log(f'\n==== 評価(置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s12.N_JOBS = s13.N_JOBS
    meta, f = load_data(log)
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    y = meta.y.values
    log('  [記述] 特徴量と y の関係(Spearman 120件 / 層内の正規化順位の Pearson)')
    for c in ['NP', 'rise_ev']:
        u = f[c].groupby(meta.muniyear.values).transform(lambda s: (s.rank() - 0.5) / len(s))
        uy = pd.Series(y.astype(float)).groupby(meta.muniyear.values).transform(lambda s: (s.rank() - 0.5) / len(s))
        log(f'    {c}: {stats.spearmanr(f[c], y)[0]:+.3f} / {np.corrcoef(u, uy)[0, 1]:+.3f}  '
            f'(多収の平均 {f[c][y == 1].mean():+.4f}、低収 {f[c][y == 0].mean():+.4f})')
    log(f'    NP と rise_ev の Spearman: {stats.spearmanr(f.NP, f.rise_ev)[0]:+.3f}')
    res = {'NP': load_np(meta, sp, log)}
    rows, folds = [], []
    for nm, cols in FEATS.items():
        row, out = run_lr(nm, f[cols].to_numpy(float), meta, sp, P, log, out_dir)
        rows.append(row)
        res[nm] = out
        folds.append(out['folds'])
    sm = pd.DataFrame(rows)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    # NP の参照値(段階39 の保存値)
    r = {x['metric']: x for x in res['NP']['summary']}
    np_row = {'config': 'NP(段階39、MiniRocket)', 'auc': r['all_auc']['mean'], 'auc_null_q95': r['all_auc']['null_q95'],
              'p_auc': r['all_auc']['p'], 'n_perm': 200, 'W': r['W']['mean'], 'B': r['B']['mean']}
    sm = pd.concat([pd.DataFrame([np_row]), sm], ignore_index=True)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(folds).to_csv(os.path.join(out_dir, 'folds.csv'), index=False, encoding='utf-8-sig')
    # 差
    Cs, N0 = {}, None
    for nm in ['NP'] + MAIN:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        N0 = Nn if N0 is None else N0
        assert np.array_equal(Nn, N0)
        Cs[nm] = C
    boot, pooled = s27.boot_diff(Cs, N0, meta, n_boot)
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    fm = {'NP': np_row['auc'], **{rw['config']: rw['auc'] for rw in rows}}
    pairs = [(nm, 'NP') for nm in MAIN] + [('S_both', 'S_np'), ('S_both', 'S_rise')]
    drows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        drows.append({'comparison': f'{a} − {b}', 'point_fold_mean': fm[a] - fm[b], 'point_pooled_pairs': pooled[a] - pooled[b],
                      'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975), 'boot_frac_pos': (d > 0).mean(),
                      'n_boot': n_boot, 'note': '主' if b == 'NP' else '記述'})
    dd = pd.DataFrame(drows)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値)')
    log(sm.round(4).to_string(index=False))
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
    log(f'A009({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        part_eval(log, out_dir, 20, 100)
    else:
        part_eval(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
