"""
A065(AEXP-065): NP_S を判定を固定して確かめ直す + 数・位置・大きさの対照(Q-083)。

A063 の NP_S(3日以内に次の上昇が来た短いイベントの後の減少だけ)を、カーネルの乱数10〜19・分割の乱数20〜39・
新しい置換 default_rng([83, i]) 1000回で評価する(主、判定は p < 0.05)。対照(参考):
  MSK_S  NP_S の0でない日を −1(位置と数だけ)
  SHF_S  NP_S の59点を件ごとに無作為に並べ替え(数と大きさの分布だけ、並べ替え1回)
  CNT    件ごとの S イベントの数・NP_S の0でない日の数 → StandardScaler → LogisticRegression(C = 1)
  NP     段階39 の NP(置換なし、差の相手)
差は市町村単位のクラスターブートストラップ2000回。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A065/run_A065.py --part trial   (乱数10・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A065/run_A065.py --part main    (乱数10〜19・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A065/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
D39 = a39.D39
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A065')
SPLIT_SEED0 = 20
CONFIGS = {'NP_S': '主', 'MSK_S': '参考', 'SHF_S': '参考'}
NAMES = {'NP_S': 'NP のうち3日以内に次の上昇が来たイベントの後の日', 'MSK_S': '参考: NP_S の0でない日を −1',
         'SHF_S': '参考: NP_S を件ごとに並べ替え', 'NP': '段階39 の NP'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


def build_inputs(meta):
    NPS = np.load(os.path.join(D63, 'NP_S_X.npy'))[:, 0, :]
    msk = np.where(NPS != 0, -1.0, 0.0)
    shf = np.empty_like(NPS)
    for i in range(len(NPS)):
        shf[i] = NPS[i, np.random.default_rng([83, 100000 + i]).permutation(NPS.shape[1])]
    E = pd.read_csv(os.path.join(D63, 'events_kind.csv'), encoding='utf-8-sig')
    nS = E[E.kind == 'S'].groupby(['field_id', 'year']).size()
    n_s = np.array([nS.get((f, y), 0) for f, y in zip(meta.field_id, meta.year)], float)
    cnt = np.c_[n_s, (NPS != 0).sum(1)]
    return {'NP_S': NPS[:, None, :], 'MSK_S': msk[:, None, :], 'SHF_S': shf[:, None, :]}, cnt


def run_cnt(F, meta, sp, PI, log):
    """CNT: 2変数 + LR。fold ごとに観測と全置換で学習し直す。"""
    y = meta.y.values
    P = len(PI)
    Yall = np.vstack([y, y[PI]])
    S = np.full((1, s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    for k, (r, f, tr, te) in enumerate(sp):
        sc = StandardScaler().fit(F[tr])
        Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
        dec = np.empty((P + 1, len(te)))
        for j in range(P + 1):
            dec[j] = LogisticRegression(C=1.0).fit(Ftr, Yall[j, tr]).decision_function(Fte)
        S[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
    row = {'config': 'CNT', 'seed': -1, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'alpha_at_max': np.nan, 'alpha_at_max_perm': np.nan, 'max_rel_dev_vs_sklearn': np.nan, 'n_redo_sklearn': 0}
    log(f'    CNT: 全体 AUC {row["all_auc"]:.4f} bacc {row["all_bacc"]:.4f}')
    return {'S': S, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}


def summarize(cn, role, res, meta, sp, seeds, P, same, between):
    per = pd.DataFrame(res['seed'])
    a = per.all_auc.mean()
    null = res['null']
    p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
    lo, hi = a39.wilson(p, P)
    C, Nn = s27.pair_sums(res['S'], meta, sp)
    return {'config': cn, 'role': role, 'kernel_seeds': f'{seeds[0]}-{seeds[-1]}' if cn != 'CNT' else '-',
            'split_seed0': SPLIT_SEED0, 'n_perm': P, 'auc': a, 'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(),
            'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p,
            'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05, 'bacc': per.all_bacc.mean(),
            'alpha_at_max': per.alpha_at_max.mean(),
            'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})・{meta.muniyear.nunique()} 集団')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    y = meta.y.values
    Xs, cnt = build_inputs(meta)
    log(f'  NP_S の0でない日 平均 {cnt[:, 1].mean():.2f}、S イベント 平均 {cnt[:, 0].mean():.2f}・0の件 {int((cnt[:, 0] == 0).sum())}')
    assert np.array_equal(np.sort(Xs['SHF_S'][:, 0], 1), np.sort(Xs['NP_S'][:, 0], 1))
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, SPLIT_SEED0)
    s38.check_splits(meta, sp, log, f'主 120件(分割の乱数 {SPLIT_SEED0}〜{SPLIT_SEED0 + s6.N_REPEATS - 1})')
    sp0 = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    n_same = sum(np.array_equal(np.sort(a[3]), np.sort(b[3])) for a, b in zip(sp, sp0))
    log(f'  確認 段階39 の分割(乱数0〜19)と同じテスト fold の数: {n_same} / {len(sp)}')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([83, i]))
                   for i in range(P)]).reshape(P, len(y))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    res, rows = {}, []
    for cn, role in CONFIGS.items():
        X = Xs[cn]
        log(f'\n[{cn}]({role}、0でない値の割合 {np.mean(X != 0):.3f})')
        res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        rows.append(summarize(cn, role, res[cn], meta, sp, seeds, P, same, between))
        r = rows[-1]
        log(f'  {cn}: AUC {r["auc"]:.4f}(乱数 {r["seed_min"]:.4f}〜{r["seed_max"]:.4f})、帰無の平均 {r["null_mean"]:.4f}・95%点 '
            f'{r["auc_null_q95"]:.4f}、p {r["p"]:.4f} [Wilson {r["wilson_lo"]:.4f}, {r["wilson_hi"]:.4f}]、bacc {r["bacc"]:.4f}、'
            f'alpha 上限 {r["alpha_at_max"]:.2f}、W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}(記述)')
    log('\n[CNT](参考、2変数 + LR)')
    t0 = time.time()
    res['CNT'] = run_cnt(cnt, meta, sp, PI, log)
    rows.append(summarize('CNT', '参考', res['CNT'], meta, sp, seeds, P, same, between))
    r = rows[-1]
    log(f'  CNT: AUC {r["auc"]:.4f}、帰無の平均 {r["null_mean"]:.4f}・95%点 {r["auc_null_q95"]:.4f}、p {r["p"]:.4f}、'
        f'W {r["W_pooled"]:.4f}・B {r["B_pooled"]:.4f}  [{time.time() - t0:.0f}s]')
    log('\n[NP](参考、置換なし、同じ乱数・分割)')
    NP = np.load(os.path.join(D39, 'NP_X.npy'))
    res['NP'] = a39.run_config('NP', NP, meta, sp, seeds, PI[:0], np.ones(len(y)), log, out_dir)
    a_np = np.mean([x['all_auc'] for x in res['NP']['seed']])
    C, Nn = s27.pair_sums(res['NP']['S'], meta, sp)
    log(f'  NP: AUC {a_np:.4f}、W {(C * same).sum() / (Nn * same).sum():.4f}・B {(C * between).sum() / (Nn * between).sum():.4f}')
    pairs = [('NP_S', 'MSK_S'), ('NP_S', 'SHF_S'), ('NP_S', 'CNT'), ('MSK_S', 'CNT'), ('NP_S', 'NP')]
    # CNT は乱数が1つ(決定的)なので、差のために S を乱数の数だけ複製する
    res_d = dict(res)
    res_d['CNT'] = {'S': np.repeat(res['CNT']['S'], len(seeds), axis=0), 'seed': res['CNT']['seed']}
    dd, _ = s39.diffs(res_d, pairs, meta, sp, n_boot, '主 120件')
    S = {k: res[k]['S'].mean(axis=(0, 1)) for k in ['NP', 'NP_S', 'MSK_S', 'SHF_S', 'CNT']}
    cr = pd.DataFrame(S).corr()
    cr_sp = pd.DataFrame(S).corr(method='spearman')
    log('  OOF スコア(乱数・繰り返しの平均)の相関(記述)\n' + cr.round(3).to_string())
    a63 = pd.read_csv(os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063', 'summary.csv'), encoding='utf-8-sig')
    log(f'  参考 A063 の NP_S(乱数0〜9・分割0〜19): AUC {float(a63.loc[a63.config == "NP_S", "auc"].iloc[0]):.4f}')
    pd.concat([pd.DataFrame(res[cn]['seed']) for cn in list(CONFIGS) + ['CNT', 'NP']]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    cr.to_csv(os.path.join(out_dir, 'score_corr.csv'), encoding='utf-8-sig')
    cr_sp.to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    pd.DataFrame({'field_id': meta.field_id, 'year': meta.year, 'y': y, 'n_S_events': cnt[:, 0],
                  'n_S_days': cnt[:, 1]}).to_csv(os.path.join(out_dir, 'cnt_features.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    # 記述: 数の多収・低収の平均
    log('\n[記述] 多収・低収の平均(S イベントの数 / S の日数)')
    for lab in (1, 0):
        log(f'  y = {lab}: {cnt[y == lab, 0].mean():.3f} / {cnt[y == lab, 1].mean():.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A065({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-083')
    if args.part == 'trial':
        part_eval(log, out_dir, [10], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10, 20)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
