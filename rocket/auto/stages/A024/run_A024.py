"""
A024(AEXP-024): 反応の大きさの群ごとに NP の OOF の AUC を集計する(Q-038)。

段階39 と同じ評価(120件、make_splits(y, muniCd, 5, 20, 0)、MiniRocket 乱数0〜9 → RidgeNTrain)を全120件で行い、
テスト fold の中で「両方とも群 g に入る多収 × 低収のペア」だけの AUC を群ごとに集計する(学習は変えない)。
群は圃場ごとのイベントの上昇量の平均 rise_ev(ラベルなし、A008 の field_summaries.csv)の中央値で、反応大 H / 反応小 L。
置換は市町村×年の中で1000回(段階13 の perm_sets)。群の差は市町村単位のクラスターブートストラップ2000回。
設定と読み方は plan_queue.md の Q-038 のメモ(計算の前に記入)。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A024\\run_A024.py --part trial   (乱数0だけ・置換50回、確認)
  venv_rocket\\Scripts\\python auto\\stages\\A024\\run_A024.py --part main    (本番)
出力: rocket/auto/outputs/A024/(試運転は trial/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
s12 = s13.s12
D39 = a8.D39
O39 = a8.O39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A024')
SUMM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A008', 'field_summaries.csv')
N_BOOT = 2000


def group_masks(grp, te):
    """テスト件 i・j の組を、群の組み合わせごとに (n_te, n_te) の bool で。i が多収側、j が低収側として数える。"""
    g = grp[te]
    out = {}
    for a in np.unique(grp):
        out[f'{a}'] = (g[:, None] == a) & (g[None, :] == a)
    out['ALL'] = np.ones((len(te), len(te)), bool)
    if set(np.unique(grp)) == {'H', 'L'}:
        out['HxL'] = (g[:, None] == 'H') & (g[None, :] == 'L')  # 多収が H、低収が L
        out['LxH'] = (g[:, None] == 'L') & (g[None, :] == 'H')
    return out


def seed_counts(decs, meta, sp, Ym, grp):
    """1つの乱数の観測と置換の、群ごとの繰り返しの AUC と、ブートストラップ用の (市町村 i, j) の表。"""
    y = meta.y.values
    mc = meta.muniCd.values
    munis = np.unique(mc)
    mi = np.searchsorted(munis, mc)
    keys = list(group_masks(grp, sp[0][3]).keys())
    obs_c, null_c = [], []
    M = len(munis)
    tabC = {k: np.zeros((M, M)) for k in keys}
    tabN = {k: np.zeros((M, M)) for k in keys}
    for (r, f, tr, te), dec in zip(sp, decs):
        masks = group_masks(grp, te)
        obs_c.append(s12.pair_counts(dec[0], y[te], masks))
        null_c.append(s12.pair_counts(dec[1:], Ym[:, te], masks))
        d = dec[0]
        yy = y[te].astype(float)
        cmp = (d[:, None] > d[None, :]) + 0.5 * (d[:, None] == d[None, :])
        pn = yy[:, None] * (1 - yy[None, :])
        a_i, a_j = np.meshgrid(mi[te], mi[te], indexing='ij')
        for k in keys:
            w = pn * masks[k]
            np.add.at(tabC[k], (a_i, a_j), cmp * w)
            np.add.at(tabN[k], (a_i, a_j), w)
    obs, null = {}, {}
    for k in keys:
        a, n = s12.repeat_auc(obs_c, sp, k)
        obs[k] = (np.nanmean(a[:, 0]), np.nanmean(n[:, 0]))
        an, _ = s12.repeat_auc(null_c, sp, k)
        null[k] = np.nanmean(an, axis=0)
    return obs, null, tabC, tabN, munis


def boot_diff(tabC, tabN, n_munis, B, log):
    """市町村を復元抽出し、引いた回数の積で重みづけた比の AUC。H − L の区間。"""
    rng = np.random.default_rng(24)
    res = {k: np.empty(B) for k in tabC}
    for b in range(B):
        w = np.bincount(rng.integers(0, n_munis, n_munis), minlength=n_munis).astype(float)
        W = np.outer(w, w)
        for k in tabC:
            nn = (W * tabN[k]).sum()
            res[k][b] = (W * tabC[k]).sum() / nn if nn > 0 else np.nan
    pt = {k: tabC[k].sum() / tabN[k].sum() for k in tabC}
    d = res['H'] - res['L']
    ok = np.isfinite(d)
    lo, hi = np.quantile(d[ok], [0.025, 0.975])
    log(f'  ブートストラップ({B} 回、有効 {int(ok.sum())}): 比の和の AUC  H {pt["H"]:.4f}・L {pt["L"]:.4f}、'
        f'H − L {pt["H"] - pt["L"]:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    rows = [{'stat': k, 'ratio_auc': pt[k], 'boot_lo': np.nanquantile(res[k], .025), 'boot_hi': np.nanquantile(res[k], .975)}
            for k in tabC]
    rows.append({'stat': 'H-L', 'ratio_auc': pt['H'] - pt['L'], 'boot_lo': lo, 'boot_hi': hi})
    return pd.DataFrame(rows)


def run_groups(X, meta, sp, seeds, ps, grp, log, with_null=True):
    Ym = ps[0]
    keys = None
    O, N, TC, TN = [], [], None, None
    Yuse = Ym if with_null else Ym[:1]  # 置換なしの記述でも形をそろえるため1行だけ渡す(集計は使わない)
    for seed in seeds:
        t0 = time.time()
        feats = s6.fold_features('minirocket', seed, X, sp)
        decs, n_redo = s12.m_decisions(feats, meta.y.values, sp, Yuse)
        del feats
        obs, null, tc, tn, munis = seed_counts(decs, meta, sp, Yuse, grp)
        keys = list(obs)
        if seed == seeds[0]:
            fa = []
            for (r, f, tr, te), dec in zip(sp, decs):
                yt = meta.y.values[te]
                fa.append(np.nan if len(np.unique(yt)) < 2 else
                          s12.pair_counts(dec[0], yt, {'A': np.ones((len(te), len(te)), bool)})['A'][0][0]
                          / s12.pair_counts(dec[0], yt, {'A': np.ones((len(te), len(te)), bool)})['A'][1][0])
            first_fold_auc = np.array(fa)
        if TC is None:
            TC, TN = tc, tn
        else:
            for k in keys:
                TC[k] += tc[k]
                TN[k] += tn[k]
        O.append(obs)
        N.append(null)
        log(f'    乱数{seed}: ' + '  '.join(f'{k} {obs[k][0]:.3f}' for k in keys)
            + f'(学習し直した組 {n_redo}、{time.time() - t0:.0f} 秒)')
    obs_mean = {k: np.mean([o[k][0] for o in O]) for k in keys}
    pairs = {k: np.mean([o[k][1] for o in O]) for k in keys}
    null_mean = {k: np.mean([n[k] for n in N], axis=0) for k in keys} if with_null else None
    per_seed = pd.DataFrame([{'seed': s, **{k: o[k][0] for k in keys}} for s, o in zip(seeds, O)])
    return obs_mean, pairs, null_mean, per_seed, TC, TN, munis, first_fold_auc


def part_run(log, out_dir, seeds, P, seeds_alt, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    fs = pd.read_csv(SUMM, encoding='utf-8-sig')
    meta = meta.merge(fs[['field_id', 'year', 'rise_ev']], on=['field_id', 'year'], how='left', validate='1:1')
    assert meta.rise_ev.notna().all() and len(meta) == 120
    med = meta.rise_ev.median()
    grp = np.where(meta.rise_ev.values > med, 'H', 'L')
    if (grp == 'H').sum() != 60:
        raise SystemExit(f'群の件数が 60 / 60 にならない(H {(grp == "H").sum()})。止めて報告する')
    meta['grp'] = grp
    tab = meta.groupby('grp').agg(n=('y', 'size'), n_high=('y', 'sum'), rise_mean=('rise_ev', 'mean'),
                                  n_muniyear=('muniyear', 'nunique')).reset_index()
    log(f'  rise_ev の中央値 {med:.4f}。群ごとの件数')
    log(tab.round(4).to_string(index=False))
    X = np.load(os.path.join(D39, 'NP_X.npy'))
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    ps = s13.perm_sets('median', meta, P)

    log(f'\n[主] 乱数 {seeds[0]}〜{seeds[-1]}、置換 {P} 回')
    obs, pairs, null, per_seed, TC, TN, munis, ffa = run_groups(X, meta, sp, seeds, ps, grp, log)
    with open(os.path.join(O39, 'partial_NP.pkl'), 'rb') as fh:
        saved = pickle.load(fh)['out']
    ok = np.allclose(ffa, saved['folds'][0].auc.values, equal_nan=True, rtol=0, atol=1e-12)
    log(f'  確認 乱数{seeds[0]}の fold の AUC が段階39 の保存値と一致: {ok}')
    if not ok:
        raise SystemExit('保存済みの値と合わない。止めて報告する')
    rows = []
    for k in obs:
        nl = null[k]
        p = (1 + np.sum(nl >= obs[k])) / (1 + P)
        rows.append({'stat': k, 'auc': obs[k], 'pairs_per_repeat': pairs[k], 'null_mean': np.nanmean(nl),
                     'null_q95': np.nanquantile(nl, .95), 'p': p, 'n_perm': P})
        log(f'  {k}: AUC {obs[k]:.4f}(繰り返しあたりのペア {pairs[k]:.1f})、帰無の平均 {np.nanmean(nl):.4f}・'
            f'95%点 {np.nanquantile(nl, .95):.4f}、p = {p:.4f}')
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    per_seed.to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    for k in ('H', 'L', 'ALL'):
        np.save(os.path.join(out_dir, f'null_{k}.npy'), null[k])
    bd = boot_diff(TC, TN, len(munis), n_boot, log)
    bd.to_csv(os.path.join(out_dir, 'boot_diff.csv'), index=False, encoding='utf-8-sig')
    tab.to_csv(os.path.join(out_dir, 'group_table.csv'), index=False, encoding='utf-8-sig')

    # ---- 記述(置換なし)
    if seeds_alt:
        log(f'\n[記述] カーネルの乱数 {seeds_alt[0]}〜{seeds_alt[-1]}(置換なし)')
        oa, _, _, psa, *_ = run_groups(X, meta, sp, seeds_alt, ps, grp, log, with_null=False)
        psa.to_csv(os.path.join(out_dir, 'per_seed_alt.csv'), index=False, encoding='utf-8-sig')
        log('  平均  ' + '  '.join(f'{k} {v:.4f}' for k, v in oa.items()))
    log('\n[記述] rise_ev の三分位の3群(置換なし、乱数は主と同じ)')
    q = np.quantile(meta.rise_ev.values, [1 / 3, 2 / 3])
    g3 = np.where(meta.rise_ev.values <= q[0], 'T1', np.where(meta.rise_ev.values <= q[1], 'T2', 'T3'))
    o3, p3, _, ps3, *_ = run_groups(X, meta, sp, seeds, ps, g3, log, with_null=False)
    t3 = pd.DataFrame([{'stat': k, 'auc': o3[k], 'pairs_per_repeat': p3[k],
                        'n': int((g3 == k).sum()) if k.startswith('T') else 120,
                        'n_high': int(meta.y.values[g3 == k].sum()) if k.startswith('T') else 61} for k in o3])
    t3.to_csv(os.path.join(out_dir, 'tertile_auc.csv'), index=False, encoding='utf-8-sig')
    log(t3.round(4).to_string(index=False))
    meta.assign(grp3=g3).to_csv(os.path.join(out_dir, 'groups.csv'), index=False, encoding='utf-8-sig')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial' if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A024({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'trial':
        part_run(log, out_dir, [0], 50, [], 200)
    else:
        part_run(log, out_dir, list(range(10)), 1000, list(range(10, 20)), N_BOOT)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
