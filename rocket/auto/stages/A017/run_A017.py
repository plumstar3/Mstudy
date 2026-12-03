"""
A017(AEXP-017): SortR を判定を固定して確かめる(Q-028)。

AEXP-016 の参考の SortR(NP を各圃場で小さい順に並べた59個 → StandardScaler(with_mean=False) → RidgeNTrain、
MiniRocket なし、決定的)は 0.631(p = 0.010)だった。判定を SortR に固定して:
  ①(主)分割 make_splits(y, muniCd, 5, 20, 20)(分割の乱数 20〜39)、置換は市町村×年の中で1000回、乱数 default_rng([17, i])
  ②(副)LOYO の2016年テスト(79件、2017・2018年の41件で学習。AEXP-010 と同じ形)。置換は①と同じ置換ラベル。
       2017年テスト・W・B は記述
探索(事後、置換なし): 25位以降を0にした SortR_t24 の AUC を①②で。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A017/run_A017.py --part trial   (置換20、確認だけ)
  venv_rocket/Scripts/python auto/stages/A017/run_A017.py --part main    (本番)
出力: rocket/auto/outputs/A017/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A010'))
import run_A009 as a9  # noqa: E402
import run_A010 as a10  # noqa: E402
from src.evaluation import evaluate, make_splits, permute_within  # noqa: E402

s38, s6, s13, s12 = a9.s38, a9.s6, a9.s13, a9.s12
D39 = a9.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A017')
SPLIT_SEED0 = 20
PERM_BASE = 17
TEST_YEARS = [2016, 2017]
A016_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A016', 'auc_summary.csv')
A010_SUM = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A010', 'summary.csv')


def load(log):
    meta, _ = a9.load_data(log)
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて記録する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    srt = np.sort(NP, axis=1)
    s14 = np.load(os.path.join(ROCKET_DIR, 'auto', 'data', 'A014', 'NP_sort_X.npy')).reshape(len(NP), -1)
    assert np.array_equal(srt, s14), 'NP_sort が AEXP-014 の入力と一致しない'
    log(f'  NP_sort: 形 {srt.shape}、AEXP-014 の入力と一致')
    return meta, srt


def perm_labels(meta, P):
    y = meta.y.values
    g = meta.muniyear.to_numpy(dtype=str)
    Ym = np.array([permute_within(y, g, np.random.default_rng([PERM_BASE, i])) for i in range(P)]).reshape(P, len(y))
    for gg in np.unique(g):
        assert (Ym[:, g == gg].sum(1) == y[g == gg].sum()).all()
    return Ym


def part_cv(name, F, meta, sp, Ym, log, out_dir, with_perm=True):
    """①: 分割の乱数 20〜39 の CV。置換は段階13 の analyse の形(ps を自前の置換で作る)。"""
    y = meta.y.values
    P = len(Ym)
    rows = np.arange(1, P + 1)
    ps = (Ym, Ym, Ym, rows, rows, 'muniyear')
    feats = []
    for r, f, tr, te in sp:
        sc = StandardScaler(with_mean=False).fit(F[tr])
        feats.append((sc.transform(F[tr]), sc.transform(F[te])))
    ref = evaluate(make_pipeline(StandardScaler(with_mean=False), s6.RidgeNTrain()), F, y, sp)
    alphas = np.array([s6.RidgeNTrain().fit(Ftr, y[tr]).alpha_ / len(tr) for (r, f, tr, te), (Ftr, Fte) in zip(sp, feats)])
    row = {'eval': '① CV 分割20〜39', 'config': name, 'auc': ref.auc.mean(), 'bacc': ref.bacc.mean(),
           'alpha_top_frac': float(np.mean(np.isclose(alphas, 1000)))}
    if not with_perm:
        log(f'  ① {name}: AUC {row["auc"]:.4f}  bacc {row["bacc"]:.3f}  alpha 上限 {row["alpha_top_frac"]:.2f}(置換なし)')
        return row
    t0 = time.time()
    decs, n_redo = s12.m_decisions(feats, y, sp, Ym)
    obs, null = s13.analyse(decs, meta, sp, ps)
    s13.check_obs(name, obs, ref, log)
    np.save(os.path.join(out_dir, f'null_cv_{name}.npy'), null['all'])
    for met, j, v in [('auc', 1, row['auc']), ('bacc', 0, row['bacc'])]:
        nl = null['all'][:, j]
        row.update({f'{met}_null_mean': np.nanmean(nl), f'{met}_null_q95': np.nanquantile(nl, .95),
                    f'p_{met}': (1 + np.sum(nl >= v)) / (1 + P)})
    row['p_auc_low'] = (1 + np.sum(null['all'][:, 1] <= row['auc'])) / (1 + P)
    for t in ('W', 'B'):
        v = np.nanmean(obs[t][0])
        nl = null[t]
        row.update({t: v, f'{t}_null_q95': np.nanquantile(nl, .95), f'p_{t}': (1 + np.sum(nl >= v)) / (1 + P)})
    row['n_perm'] = P
    log(f'  ① {name}: AUC {row["auc"]:.4f}(帰無の平均 {row["auc_null_mean"]:.3f}、95%点 {row["auc_null_q95"]:.4f}、'
        f'p {row["p_auc"]:.4f})  bacc {row["bacc"]:.3f}(p {row["p_bacc"]:.4f})  W {row["W"]:.3f}(p {row["p_W"]:.3f})'
        f' / B {row["B"]:.3f}(p {row["p_B"]:.3f})  alpha 上限 {row["alpha_top_frac"]:.2f}  学習し直し {n_redo}  [{time.time() - t0:.0f}s]')
    return row


def part_loyo(name, F, meta, Ym, log, out_dir, with_perm=True):
    """②: LOYO。主は2016年テストの AUC。2017年・W・B は記述。"""
    y = meta.y.values.astype(int)
    yr = meta.year.values
    Yall = np.vstack([y, Ym]).astype(int) if with_perm else y[None]
    P = len(Yall) - 1
    out_rows = []
    for Y in TEST_YEARS:
        te = np.flatnonzero(yr == Y)
        tr = np.flatnonzero(yr != Y)
        sc = StandardScaler(with_mean=False).fit(F[tr])
        Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
        mdl = s6.RidgeNTrain().fit(Ftr, y[tr])
        top = float(np.isclose(mdl.alpha_ / len(tr), 1000))
        if with_perm:
            dec, ok, n_redo = s12._m_fold(Ftr, Fte, y[tr], Yall[1:, tr])
            assert ok, '観測ラベルでの alpha・決定関数が sklearn と一致しない'
        else:
            dec = mdl.decision_function(Fte)[None]
        pa = a10.pair_auc(dec, Yall[:, te], a10.pair_masks(meta, te))
        assert np.isclose(roc_auc_score(y[te], dec[0]), pa['ALL'][0][0], rtol=0, atol=1e-12)
        r = {'eval': f'② LOYO テスト{Y}', 'config': name, 'n_train': len(tr), 'n_test': len(te),
             'auc': pa['ALL'][0][0], 'bacc': balanced_accuracy_score(y[te], (dec[0] > 0).astype(int)),
             'alpha_top_frac': top, 'alpha_over_n': mdl.alpha_ / len(tr)}
        for t in ('W', 'B'):
            r[t] = pa[t][0][0]
            r[f'n_pairs_{t}'] = int(pa[t][1][0])
        if with_perm:
            for t in ('ALL', 'W', 'B'):
                nl = pa[t][0][1:]
                key = 'auc' if t == 'ALL' else t
                np.save(os.path.join(out_dir, f'null_loyo{Y}_{name}_{t}.npy'), nl)
                r.update({f'{key}_null_mean': np.nanmean(nl), f'{key}_null_q95': np.nanquantile(nl, .95),
                          f'p_{key}': (1 + np.sum(nl >= r[key])) / (1 + P)})
            r['p_auc_low'] = (1 + np.sum(pa['ALL'][0][1:] <= r['auc'])) / (1 + P)
            r['n_perm'] = P
            log(f'  ② {name} テスト{Y}: AUC {r["auc"]:.4f}(帰無の平均 {r["auc_null_mean"]:.3f}、95%点 {r["auc_null_q95"]:.4f}、'
                f'p {r["p_auc"]:.4f})  bacc {r["bacc"]:.3f}  W {r["W"]:.3f}(p {r["p_W"]:.3f}、{r["n_pairs_W"]}組) / '
                f'B {r["B"]:.3f}(p {r["p_B"]:.3f})  alpha/n {r["alpha_over_n"]:.3g}  学習し直し {n_redo}')
        else:
            log(f'  ② {name} テスト{Y}: AUC {r["auc"]:.4f}  bacc {r["bacc"]:.3f}  W {r["W"]:.3f} / B {r["B"]:.3f}  '
                f'alpha/n {r["alpha_over_n"]:.3g}(置換なし)')
        out_rows.append(r)
    return out_rows


def run(log, out_dir, P):
    s6.N_JOBS = s13.N_JOBS
    s12.N_JOBS = s13.N_JOBS
    meta, srt = load(log)
    y = meta.y.values
    # 確認: AEXP-016 の分割(乱数0〜19)で SortR の AUC が保存値と一致
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    chk = evaluate(make_pipeline(StandardScaler(with_mean=False), s6.RidgeNTrain()), srt, y, sp0).auc.mean()
    s16 = pd.read_csv(A016_SUM, encoding='utf-8-sig').set_index('config')
    ok = np.isclose(chk, s16.loc['SortR', 'auc'], rtol=0, atol=1e-12)
    log(f'  確認: 分割0〜19 の SortR の AUC {chk:.6f}、AEXP-016 の保存値 {s16.loc["SortR", "auc"]:.6f}、一致 {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて記録する')
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1}')
    same = sum(np.array_equal(a[3], b[3]) for a, b in zip(sp, sp0))
    log(f'  主の評価の分割とテストの件が同じ fold: {same} / {len(sp)}')
    Ym = perm_labels(meta, P)
    rows = [part_cv('SortR', srt, meta, sp, Ym, log, out_dir)]
    rows += part_loyo('SortR', srt, meta, Ym, log, out_dir)
    # 探索(事後、置換なし): 25位以降を0に
    t24 = srt.copy()
    t24[:, 24:] = 0.0
    log('\n[探索(事後、置換なし)] SortR_t24(25位以降を0)')
    rows.append(part_cv('SortR_t24', t24, meta, sp, Ym, log, out_dir, with_perm=False))
    r0 = evaluate(make_pipeline(StandardScaler(with_mean=False), s6.RidgeNTrain()), t24, y, sp0).auc.mean()
    rows.append({'eval': '参考 CV 分割0〜19', 'config': 'SortR_t24', 'auc': r0})
    log(f'  参考 分割0〜19 の SortR_t24: AUC {r0:.4f}')
    rows += part_loyo('SortR_t24', t24, meta, Ym, log, out_dir, with_perm=False)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    if os.path.exists(A010_SUM):
        a = pd.read_csv(A010_SUM, encoding='utf-8-sig')
        log('\n[参考: AEXP-010 の NP_full(MiniRocket)の LOYO]\n' +
            a[a.metric.isin(['ALL_2016', 'ALL_2017', 'W', 'B'])][['metric', 'mean', 'null_q95', 'p']].round(4).to_string(index=False))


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
    log(f'A017({args.part})  並列数 {s13.N_JOBS}')
    run(log, out_dir, 20 if args.part == 'trial' else 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
