"""
A010(AEXP-010): NP_full を年をまたいで確かめる(Q-017、leave-one-year-out)。

AEXP-003(A003)と同じ形で、入力だけを NP_full(段階39・40、保存済み、120件)に替える。
テストの年 Y(2016・2017)の件を、年が Y でない件だけで学習したモデルで評価する。
2018年は件数が少ないので学習にだけ使う(段階21 と同じ)。ラベルは120件のときのまま。分類器は段階41 と同じ。
  - カーネルの乱数 0〜9
  - 置換: ラベルを市町村×年の中で120件すべてについて並べ替え(学習側もテスト側も)、1000回、乱数 default_rng([13, i])
    置換ごとに学習し直す(段階20 の一括 Ridge `_fold_m`。観測ラベルは sklearn と照合)
  - **主の指標: 2016年テストの AUC(79件の全ペア)**(レビュー 2026-12-02 の提案2)。2017年テスト・2年平均・W・B は記述
    帰無分布は置換ごとにカーネルの乱数10通りで平均

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A010\\run_A010.py --part trial   (確認と所要時間の見積もり)
  venv_rocket\\Scripts\\python auto\\stages\\A010\\run_A010.py --part main    (本番)
出力: rocket/auto/outputs/A010/(試運転は trial/)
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
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage20'))
import run_stage20 as s20  # noqa: E402
from run_stage19 import BASE_ALPHAS, N_JOBS  # noqa: E402
from src.evaluation import permute_within  # noqa: E402

D40 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage40')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A010')
A003_SUMMARY = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A003', 'summary.csv')
TEST_YEARS = [2016, 2017]
PERM_BASE = 13
TARGETS = {'NP_full': '主'}
MAIN_METRIC = 'ALL_2016'
MAIN_EVAL = os.path.join(ROCKET_DIR, 'outputs', 'stage42', 'perm1000_summary.csv')
TYPES = ['ALL', 'W', 'B']


def load(log):
    meta = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m40 = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert meta.equals(m40), 'stage40 と stage41 の meta の並びが違う'
    if len(meta) != 120:
        raise SystemExit('件数が120件でない。止めて記録する')
    assert not (meta.field_id == 515).any()
    for Y, g in meta.groupby('year'):
        ng = g.groupby('muniyear').y.agg(['size', 'sum'])
        log(f'  {Y}年: {len(g)} 件(多収 {int(g.y.sum())} / 低収 {int((1 - g.y).sum())})・{g.muniyear.nunique()} 集団・'
            f'{g.muniCd.nunique()} 市町村、両クラスがある集団 {int(((ng["sum"] > 0) & (ng["sum"] < ng["size"])).sum())}')
    return meta


def pair_masks(meta, te):
    my = meta.muniyear.to_numpy(dtype=str)[te]
    same = my[:, None] == my[None, :]
    return {'ALL': np.ones_like(same), 'W': same, 'B': ~same}  # テストは1つの年なので、集団が違う = 市町村が違う


def pair_auc(dec, L, masks):
    """dec, L: (R, n)。種類ごとに (AUC (R,), ペア数 (R,))。同点は0.5。"""
    g = (dec[:, :, None] > dec[:, None, :]) + 0.5 * (dec[:, :, None] == dec[:, None, :])
    pn = (L[:, :, None] == 1) & (L[:, None, :] == 0)
    out = {}
    for t, m in masks.items():
        w = pn & m[None]
        n = w.sum(axis=(1, 2))
        with np.errstate(invalid='ignore', divide='ignore'):
            out[t] = (np.where(n > 0, (g * w).sum(axis=(1, 2)) / n, np.nan), n)
    return out


def run(log, out_dir, seeds, P):
    meta = load(log)
    y = meta.y.values.astype(int)
    yr = meta.year.values
    Ym = np.array([permute_within(y, meta.muniyear.to_numpy(dtype=str), np.random.default_rng([PERM_BASE, i]))
                   for i in range(P)]).reshape(P, len(y))
    Yall = np.vstack([y, Ym]).astype(int)
    assert all((Yall[:, meta.muniyear.values == g].sum(axis=1) == y[meta.muniyear.values == g].sum()).all()
               for g in meta.muniyear.unique())
    folds = []
    for Y in TEST_YEARS:
        te = np.flatnonzero(yr == Y)
        tr = np.flatnonzero(yr != Y)
        assert not (yr[tr] == Y).any()
        folds.append((Y, tr, te))
        n_same_fid = int(np.isin(meta.field_id.values[tr], meta.field_id.values[te]).sum())
        log(f'  テスト {Y}年: 学習 {len(tr)} 件(多収 {int(y[tr].sum())})、テスト {len(te)} 件、学習に同じ field_id {n_same_fid} 件、'
            f'テストの市町村のうち学習にも出る市町村 {len(set(meta.muniCd.values[te]) & set(meta.muniCd.values[tr]))}')
    main_ev = pd.read_csv(MAIN_EVAL, encoding='utf-8-sig').set_index('config')
    rows, seed_rows = [], []
    for nm, role in TARGETS.items():
        part = os.path.join(out_dir, f'partial_{nm}.pkl')
        X = np.load(os.path.join(D40, f'{nm}_X.npy'))
        assert X.shape[0] == 120
        log(f'  {nm}: 形 {X.shape}')
        t0 = time.time()
        if os.path.exists(part):
            with open(part, 'rb') as fh:
                saved = pickle.load(fh)
            assert saved['tag'] == (seeds, P)
            res = saved['res']
            log(f'\n[{nm}] 途中結果を読み込んだ')
        else:
            jobs = [(s, k) for s in seeds for k in range(len(folds))]
            out = Parallel(n_jobs=N_JOBS)(delayed(s20._fold_m)(s, X, folds[k][1], folds[k][2], Yall[:, folds[k][1]])
                                          for s, k in jobs)
            assert all(o[2] for o in out), '観測ラベルで、まとめて解いた結果が sklearn と一致しない'
            res = {j: o for j, o in zip(jobs, out)}
            with open(part, 'wb') as fh:
                pickle.dump({'tag': (seeds, P), 'res': res}, fh)
            log(f'\n[{nm}] 学習と置換 {time.time() - t0:.0f}s、学習し直した組 {sum(o[3] for o in out)}')
        stat = {s: {} for s in seeds}
        for s in seeds:
            for k, (Y, tr, te) in enumerate(folds):
                alpha, dec, ok, nr = res[(s, k)]
                pa = pair_auc(dec, Yall[:, te], pair_masks(meta, te))
                a_sk = roc_auc_score(y[te], dec[0])
                assert np.isclose(a_sk, pa['ALL'][0][0], rtol=0, atol=1e-12)
                for t in TYPES:
                    stat[s][(t, Y)] = pa[t]
                stat[s][('bacc', Y)] = balanced_accuracy_score(y[te], (dec[0] > 0).astype(int))
                stat[s][('alpha_at_max', Y)] = float(np.isclose(alpha / len(tr), BASE_ALPHAS[-1]))
                pd.DataFrame({'config': nm, 'seed': s, 'test_year': Y, 'field_id': meta.field_id.values[te],
                              'muniyear': meta.muniyear.values[te], 'y': y[te], 'score': dec[0]}).to_csv(
                    os.path.join(out_dir, 'oof_scores.csv'), mode='a', index=False, encoding='utf-8-sig',
                    header=not os.path.exists(os.path.join(out_dir, 'oof_scores.csv')))

        def metric(s, name):
            if name == 'mean2':
                return np.mean([stat[s][('ALL', Y)][0] for Y in TEST_YEARS], axis=0)
            if name in ('W', 'B'):  # 2年合わせ(ペア数で重み付け)
                C = sum(np.nan_to_num(stat[s][(name, Y)][0]) * stat[s][(name, Y)][1] for Y in TEST_YEARS)
                N = sum(stat[s][(name, Y)][1] for Y in TEST_YEARS)
                return C / N
            t, Y = name.rsplit('_', 1)
            return stat[s][(t, int(Y))][0]
        mets = ['ALL_2016', 'ALL_2017', 'mean2', 'W', 'B', 'W_2016', 'W_2017', 'B_2016', 'B_2017']
        for s in seeds:
            seed_rows.append({'config': nm, 'seed': s, **{m: metric(s, m)[0] for m in mets},
                              **{f'bacc_{Y}': stat[s][('bacc', Y)] for Y in TEST_YEARS},
                              **{f'alpha_at_max_{Y}': stat[s][('alpha_at_max', Y)] for Y in TEST_YEARS}})
        for m in mets:
            v = np.array([metric(s, m)[0] for s in seeds])
            nl = np.nanmean(np.stack([metric(s, m)[1:] for s in seeds]), axis=0)
            np.save(os.path.join(out_dir, f'null_{nm}_{m}.npy'), nl)
            p = (1 + int(np.sum(nl >= v.mean()))) / (1 + P)
            p_low = (1 + int(np.sum(nl <= v.mean()))) / (1 + P)
            rows.append({'role': role if m == MAIN_METRIC else '記述', 'config': nm, 'metric': m, 'mean': v.mean(),
                         'seed_min': v.min(), 'seed_max': v.max(), 'null_mean': np.nanmean(nl),
                         'null_sd': np.nanstd(nl), 'null_q95': np.nanquantile(nl, .95), 'p': p, 'p_lower': p_low,
                         'n_perm': P, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}',
                         'main_auc_120': main_ev.loc[nm].auc if m == MAIN_METRIC else np.nan,
                         'main_p_120': main_ev.loc[nm].p if m == MAIN_METRIC else np.nan})
            log(f'  {nm} {m:9s}: {v.mean():.4f}(乱数 {v.min():.3f}〜{v.max():.3f})、帰無の平均 {np.nanmean(nl):.3f}・'
                f'SD {np.nanstd(nl):.3f}・95%点 {np.nanquantile(nl, .95):.4f}、p {p:.4f}')
        log(f'  {nm}: ペア数 ' + '、'.join(f'{t} {Y} {int(stat[seeds[0]][(t, Y)][1][0])}' for t in TYPES
                                         for Y in TEST_YEARS) + f'  [{time.time() - t0:.0f}s]')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(seed_rows).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.drop(columns=['kernel_seeds']).round(4).to_string(index=False))
    log('\n[乱数ごと]\n' + pd.DataFrame(seed_rows).round(3).to_string(index=False))
    if os.path.exists(A003_SUMMARY):
        a3 = pd.read_csv(A003_SUMMARY, encoding='utf-8-sig')
        log('\n[参考: AEXP-003(D_A_W3・D_full)の同じ指標]\n' + a3[a3.metric.isin(['ALL_2016', 'ALL_2017', 'mean2', 'W', 'B'])][
            ['config', 'metric', 'mean', 'null_q95', 'p']].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part != 'main' else '')
    os.makedirs(out_dir, exist_ok=True)
    sc = os.path.join(out_dir, 'oof_scores.csv')
    if os.path.exists(sc):
        os.remove(sc)
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A010({args.part})  並列数 {N_JOBS}')
    if args.part == 'trial':
        run(log, out_dir, [0, 1], 20)
    else:
        run(log, out_dir, list(range(10)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
