"""
A114(AEXP-114): ENS3 = NP + MIL_GB + TDA_NP を主の120件全件で学習し、主ラベルに使っていない105件(ユーザーの段階47 の確認用)で評価する
(Q-135、事前に決定。計算の前・105件のラベルを読む前に plan_queue.md に記入)。

  105件     段階47 の holdout_meta.csv・X_NP_holdout.npy(読むだけ)。雨のイベントは段階47 の windows・段階38 の theta_ext で θ を作り直し、
            段階39 の day_table と同じ規則(書き写し)で作る
  3手法     NP = 段階6 の pipeline('minirocket', 乱数 0〜9) の平均 / MIL_GB = A108 の model・重み(袋 = インスタンスの決定関数の平均) /
            TDA_NP = A110 の特徴量 → StandardScaler → LR(C = 1)。どれも120件全件で1回だけ学習
  ENS3      105件全体で手法ごとに z 化(ラベルなし)して等しい重みで平均
  検定      全体 AUC、層(市町村×年)の中の置換 10,000回(段階47 と同じ default_rng([0, i]))、片側 p
  確認      120件のイベントの特徴量・袋が A108 と完全一致、105件で組み立て直した NP が X_NP_holdout.npy と完全一致、
            NP のスコアが段階47 の mr_scores_NP.npy と一致、同じ置換で NP の AUC・p が段階47 の値と一致

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A114/run_A114.py --part build   (ラベルを使わない: 105件の入力と3手法のスコア)
  venv_rocket/Scripts/python auto/stages/A114/run_A114.py --part power   (ラベルを使わない: 検出力)
  venv_rocket/Scripts/python auto/stages/A114/run_A114.py --part main    (105件のラベルを読む)
出力: rocket/auto/outputs/A114/
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ('A039', 'A108', 'A110'):
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage47'))
import run_A039 as a39  # noqa: E402
import run_A108 as a108  # noqa: E402
import run_A110 as a110  # noqa: E402
import run_stage47 as s47  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s38, s6 = a39.s38, a39.s6
AO = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT = os.path.join(AO, 'A114')
D47 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage47')
O47 = os.path.join(ROCKET_DIR, 'outputs', 'stage47')
SEEDS = list(range(10))
P_PERM = 10000
N_SIM = 2000
P_SIM = 1000
N_BOOT = 2000
COMPS = ['NP', 'MIL_GB', 'TDA_NP']
os.makedirs(OUT, exist_ok=True)


def make_logger(part):
    f = open(os.path.join(OUT, f'run_log_{part}.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg, flush=True)
        f.write(msg + '\n')
        f.flush()
    return log


# ---------------------------------------------------------------- 雨のイベント(段階39 の day_table の規則の書き写し)
def events(th):
    X = th[:, 3:][:, None, :]
    pre = th[:, 1:4] - th[:, 0:3]
    comps, rain, post = s38.s29.components(X, pre, s38.K)
    NP = comps['N_post'][:, 0, :]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), np.diff(th[:, 3:], axis=1)], axis=1)
    rain_ext = dext > 0
    F, bag = [], []
    for i in range(len(th)):
        for s_, e_ in s38.s29_runs(rain_ext[i]):
            ts_, te_ = s_ - 2, e_ - 2
            days = []
            for t in range(te_ + 1, te_ + s38.K + 1):
                if t > 59 or rain_ext[i, t + 2]:
                    break
                if t >= 1:
                    days.append(t)
            if not days:
                continue
            row = np.zeros(len(a108.FEATS))
            row[0] = th[i, te_ + 3] - th[i, ts_ + 2]
            for t in days:
                row[t - te_] = NP[i, t - 1]
            row[4] = len(days)
            row[5] = te_
            row[6] = te_ - ts_ + 1
            F.append(row)
            bag.append(i)
    return np.array(F), np.array(bag), NP


def holdout_theta(log):
    lab = s47.read_lab()
    cand = lab[lab[s47.HOLD_LABEL].notna() & lab[s47.MAIN_LABEL].isna()][
        ['field_id', 'year', 'muniCd', 'muniyear', 'flower_date', 'harvest_date', 'flower_source']].copy()
    TH, hm, ex = s47.windows(cand.reset_index(drop=True))
    hmeta = pd.read_csv(os.path.join(D47, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok = len(hm) == len(hmeta) and np.array_equal(hm.field_id.values, hmeta.field_id.values) and \
        np.array_equal(hm.year.values, hmeta.year.values)
    th, ok_t = s38.theta_ext(TH, hm)
    log(f'  確認 105件の窓の切り出しが段階47 の holdout_meta と同じ順・件数 {ok}({len(hm)} 件)、theta_ext の一致 {ok_t}')
    if not (ok and ok_t):
        raise SystemExit('105件の作り直しが段階47 と合わない。止めて報告する')
    return th, hmeta


def mr_scores(seed, X120, y120, Xh):
    est = s6.pipeline('minirocket', seed).fit(X120, y120)
    return est.decision_function(Xh), bool(np.isclose(est[-1].alpha_ / len(y120), s6.BASE_ALPHAS[-1]))


def zs(v):
    return (v - v.mean()) / v.std()


# ---------------------------------------------------------------- build(ラベルを使わない)
def part_build(log):
    from joblib import Parallel, delayed
    log(f'A114 --part build  {time.strftime("%Y-%m-%d %H:%M:%S")}  設定は plan_queue.md の Q-135(確定)')
    # 120件
    F120a, bag120a, E, meta = a108.build_instances(log)
    TH, m38 = s38.load_cases()
    th120, ok = s38.theta_ext(TH, m38)
    F120, bag120, NP120 = events(th120)
    ok_ev = np.array_equal(F120, F120a) and np.array_equal(bag120, bag120a)
    log(f'  確認 120件: 書き写したイベントの関数の特徴量・袋が A108 の build_instances と完全一致 {ok_ev}({len(F120)} 個)')
    if not ok_ev:
        raise SystemExit('イベントの関数が A108 と一致しない。止めて報告する')
    y120 = meta.y.values.astype(int)
    if len(y120) != 120 or int(y120.sum()) != 61:
        raise SystemExit('120件・多収61 でない。止めて報告する')
    X120 = np.load(os.path.join(a110.D39, 'NP_X.npy'))
    assert np.array_equal(X120[:, 0, :], NP120)
    # 105件
    th, hmeta = holdout_theta(log)
    Fh, bagh, NPh = events(th)
    Xh_saved = np.load(os.path.join(D47, 'X_NP_holdout.npy'))
    ok_np = np.array_equal(NPh, Xh_saved)
    log(f'  確認 105件: 組み立て直した NP が段階47 の X_NP_holdout.npy と完全一致 {ok_np}')
    if not ok_np:
        raise SystemExit('105件の NP が段階47 と一致しない。止めて報告する')
    nev = np.bincount(bagh, minlength=len(hmeta))
    log(f'  105件のイベント {len(Fh)} 個。袋ごと 平均 {nev.mean():.2f}、範囲 {nev.min()}〜{nev.max()}、0個の袋 {int((nev == 0).sum())}'
        f'(120件は平均 {len(F120) / 120:.2f})')

    # 確認: A108・A110 の fold を再現(分割 0〜19 の最初の fold)
    sp0 = make_splits(y120, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, 0)
    r, f, tr, te = sp0[0]
    d_mil = a108.fold_job('MIL_GB', F120, bag120, tr, te, y120[None, :])[0]
    F_tda120 = a110.tda_features(X120[:, 0, :].astype(np.float64), log, 'TDA_NP 120件')
    d_tda = a110.fold_job(F_tda120, tr, te, y120[None, :])[0]
    ok_mil = np.allclose(d_mil, np.load(os.path.join(AO, 'A108', 'scores_MIL_GB.npy'))[0, r, te], atol=1e-10)
    ok_tda = np.allclose(d_tda, np.load(os.path.join(AO, 'A110', 'scores_TDA_NP.npy'))[0, r, te], atol=1e-10)
    log(f'  確認 分割 0〜19 の最初の fold で A108 の MIL_GB・A110 の TDA_NP の保存スコアを再現 {ok_mil}・{ok_tda}')
    if not (ok_mil and ok_tda):
        raise SystemExit('保存スコアを再現できない。止めて報告する')

    # 120件全件で学習 → 105件
    t0 = time.time()
    res = Parallel(n_jobs=10)(delayed(mr_scores)(s, X120, y120, Xh_saved[:, None, :]) for s in SEEDS)
    S_np = np.array([x[0] for x in res])
    amax = np.mean([x[1] for x in res])
    ref = np.load(os.path.join(D47, 'mr_scores_NP.npy'))
    ok_ref = np.allclose(S_np, ref, atol=1e-8)
    log(f'  NP: 乱数 0〜9 の MiniRocket を120件で学習({time.time() - t0:.0f} 秒)、alpha が上限の割合 {amax:.1f}。'
        f'段階47 の mr_scores_NP.npy と一致 {ok_ref}(差の最大 {np.max(np.abs(S_np - ref)):.2e})')
    if not ok_ref:
        raise SystemExit('NP のスコアが段階47 と一致しない。止めて報告する')
    w = 1.0 / np.bincount(bag120)[bag120]
    gb = a108.fit_w(a108.make_model('MIL_GB'), F120, y120[bag120], w)
    sinst = gb.decision_function(Fh)
    tot = np.bincount(bagh, weights=sinst, minlength=len(hmeta))
    s_mil = np.where(nev > 0, tot / np.maximum(nev, 1), 0.0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    F_tdah = a110.tda_features(NPh.astype(np.float64), log, 'TDA_NP 105件')
    sc = StandardScaler().fit(F_tda120)
    s_tda = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(F_tda120), y120).decision_function(sc.transform(F_tdah))
    s_npm = S_np.mean(0)
    ens = (zs(s_npm) + zs(s_mil) + zs(s_tda)) / 3
    ens_k = np.array([(zs(S_np[k]) + zs(s_mil) + zs(s_tda)) / 3 for k in range(len(SEEDS))])
    np.save(os.path.join(OUT, 'scores_NP_seeds.npy'), S_np)
    sc_df = pd.DataFrame({'field_id': hmeta.field_id, 'year': hmeta.year, 'muniyear': hmeta.muniyear,
                          'NP': s_npm, 'MIL_GB': s_mil, 'TDA_NP': s_tda, 'ENS3': ens})
    sc_df.to_csv(os.path.join(OUT, 'scores_holdout.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(OUT, 'scores_ENS3_seeds.npy'), ens_k)
    cr = sc_df[['NP', 'MIL_GB', 'TDA_NP', 'ENS3']].corr(method='spearman')
    cr.to_csv(os.path.join(OUT, 'score_corr_spearman.csv'), encoding='utf-8-sig')
    log('\n[105件のスコアの相関(Spearman、ラベルなし、記述)]\n' + cr.round(3).to_string())
    log(f'  書き出し: {OUT}\\scores_holdout.csv ほか')


# ---------------------------------------------------------------- power(ラベルを使わない)
def part_power(log):
    from scipy.stats import norm
    log(f'A114 --part power  {time.strftime("%Y-%m-%d %H:%M:%S")}')
    hmeta = pd.read_csv(os.path.join(D47, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    inf = hmeta.informative.values
    g = hmeta.muniyear.values
    pairs = [np.flatnonzero((g == s) & inf) for s in pd.unique(g[inf])]
    single = np.flatnonzero(~inf)
    assert all(len(p) == 2 for p in pairs)
    n = len(hmeta)
    log(f'  構造: 2件の層 {len(pairs)} 個(多収1・低収1の見込み)、1件の層 {len(single)} 個。1件の層のクラスは A092 の report の合計'
        f'(多収53 / 低収52)から多収4・低収3 とし、回ごとに無作為に割り当てる(置換では動かない)')
    rows = []
    rng = np.random.default_rng(135)
    from scipy.stats import rankdata
    for A in [0.60, 0.65, 0.687]:
        d = np.sqrt(2) * norm.ppf(A)
        rej = 0
        for s in range(N_SIM):
            y = np.zeros(n, int)
            for p in pairs:
                y[p[rng.integers(2)]] = 1
            y[rng.permutation(single)[:4]] = 1
            sc = rng.normal(size=n) + d * y
            r = rankdata(sc)
            flip = rng.integers(0, 2, size=(P_SIM, len(pairs))).astype(bool)
            Yp = np.repeat(y[None, :], P_SIM, axis=0)
            for j, p in enumerate(pairs):
                Yp[flip[:, j], p[0]], Yp[flip[:, j], p[1]] = y[p[1]], y[p[0]]
            n1 = y.sum()
            n0 = n - n1
            a_obs = ((y * r).sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            a_null = ((Yp * r[None, :]).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            pv = (np.sum(a_null >= a_obs - 1e-12) + 1) / (P_SIM + 1)
            rej += pv < 0.05
        pw = rej / N_SIM
        rows.append({'true_auc': A, 'n_sim': N_SIM, 'n_perm': P_SIM, 'power': pw, 'mc_se': np.sqrt(pw * (1 - pw) / N_SIM)})
        log(f'  真の AUC {A}: 検出力 {pw:.3f}(± {np.sqrt(pw * (1 - pw) / N_SIM):.3f})')
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'power.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- main(105件のラベルを読む)
def auc1(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def part_main(log):
    log(f'A114 --part main  {time.strftime("%Y-%m-%d %H:%M:%S")}')
    sc = pd.read_csv(os.path.join(OUT, 'scores_holdout.csv'), encoding='utf-8-sig')
    hmeta = pd.read_csv(os.path.join(D47, 'holdout_meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    lab = s47.read_lab()
    yy = hmeta[['field_id', 'year']].merge(lab[['field_id', 'year', s47.HOLD_LABEL, s47.MAIN_LABEL]], how='left', validate='one_to_one')
    assert yy[s47.MAIN_LABEL].isna().all() and yy[s47.HOLD_LABEL].notna().all()
    y = yy[s47.HOLD_LABEL].values.astype(int)
    g = hmeta.muniyear.values
    log(f'  105件のラベル: {len(y)} 件、多収 {int(y.sum())} / 低収 {int((1 - y).sum())}')
    if len(y) != 105 or int(y.sum()) != 53:
        raise SystemExit('件数・クラスが想定(105、多収53)と違う。止めて報告する')
    t0 = time.time()
    Yp = np.array([permute_within(y, g, np.random.default_rng([0, i])) for i in range(P_PERM)])
    log(f'  置換ラベル {P_PERM} 回(段階47 と同じ default_rng([0, i]))[{time.time() - t0:.0f} 秒]')
    rows = []
    for nm in ['ENS3'] + COMPS:
        s = sc[nm].values
        a = auc1(s, y)
        an = s47.auc_many(s, Yp)
        p = (np.sum(an >= a - 1e-12) + 1) / (P_PERM + 1)
        pa, npair = s47.pair_auc(s, y, g)
        rows.append({'config': nm, 'role': {'ENS3': '主(外での確認)', 'NP': '段階47 の H3 の再現(数えない)'}.get(nm, '参考'),
                     'n': len(y), 'auc': a, 'null_mean': float(an.mean()), 'null_q95': float(np.quantile(an, .95)),
                     'p_one_sided': p, 'n_perm': P_PERM, 'p_lt_005': p < 0.05, 'auc_pairs_within': pa, 'n_pairs': npair})
        log(f'  {nm}: 全体 AUC {a:.4f}、置換の平均 {an.mean():.4f}・95%点 {np.quantile(an, .95):.4f}、片側 p {p:.4f}。'
            f'層の中のペア {pa:.4f}({npair} 組、記述)')
    R = pd.DataFrame(rows)
    mr47 = pd.read_csv(os.path.join(O47, 'minirocket_holdout.csv'), encoding='utf-8-sig').set_index('input')
    r_np = R.set_index('config').loc['NP']
    ok = abs(r_np.auc - mr47.loc['NP', 'auc_all']) < 1e-9 and abs(r_np.p_one_sided - mr47.loc['NP', 'p_perm_one_sided']) < 1e-12
    log(f'  確認 NP の AUC・p が段階47 の H3({mr47.loc["NP", "auc_all"]:.4f}・{mr47.loc["NP", "p_perm_one_sided"]:.4f})と一致 {ok}')
    if not ok:
        raise SystemExit('段階47 の H3 を再現できない。止めて報告する')
    ek = np.load(os.path.join(OUT, 'scores_ENS3_seeds.npy'))
    ak = [auc1(e, y) for e in ek]
    log(f'  参考: NP の乱数ごとに組んだ ENS3_k の AUC {min(ak):.4f}〜{max(ak):.4f}(平均 {np.mean(ak):.4f})')
    R['seed_min'] = np.where(R.config == 'ENS3', min(ak), np.nan)
    R['seed_max'] = np.where(R.config == 'ENS3', max(ak), np.nan)
    R.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + R.drop(columns=['role']).round(4).to_string(index=False))

    # 差(記述): 市町村単位のクラスターブートストラップ
    mu = hmeta.muniCd.values
    um = np.unique(mu)
    idx_m = {m: np.flatnonzero(mu == m) for m in um}
    rng = np.random.default_rng(1135)
    brows = []
    for a_, b_ in [('ENS3', 'NP'), ('ENS3', 'MIL_GB'), ('ENS3', 'TDA_NP')]:
        sa, sb = sc[a_].values, sc[b_].values
        obs = auc1(sa, y) - auc1(sb, y)
        bs = []
        for _ in range(N_BOOT):
            ii = np.concatenate([idx_m[m] for m in rng.choice(um, len(um))])
            if len(np.unique(y[ii])) < 2:
                continue
            bs.append(auc1(sa[ii], y[ii]) - auc1(sb[ii], y[ii]))
        lo, hi = np.quantile(bs, [.025, .975])
        brows.append({'diff': f'{a_} − {b_}', 'obs': obs, 'lo': lo, 'hi': hi, 'n_boot': len(bs)})
        log(f'  差 {a_} − {b_}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}](市町村 {len(um)} 個のクラスターブートストラップ {len(bs)} 回、記述)')
    pd.DataFrame(brows).to_csv(os.path.join(OUT, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')

    # 判定
    pw = pd.read_csv(os.path.join(OUT, 'power.csv'), encoding='utf-8-sig').set_index('true_auc')
    p_e = float(R.set_index('config').loc['ENS3', 'p_one_sided'])
    pw687 = float(pw.loc[0.687, 'power'])
    if p_e < 0.05:
        msg = '読み方1: ENS3 は120件の外の105件でも偶然以上'
    elif pw687 >= 0.8:
        msg = f'読み方2: 確認できず、検出力 {pw687:.2f} ≥ 0.8 → A113 の 0.687 の大きさは外で支持されない(選び方による楽観の可能性)'
    else:
        msg = f'読み方3: 確認できず、検出力 {pw687:.2f} < 0.8 → 件数が少なく確かめられない'
    log(f'\n[判定] ENS3 片側 p {p_e:.4f} → {msg}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['build', 'power', 'main'])
    a = ap.parse_args()
    log = make_logger(a.part)
    t0 = time.time()
    {'build': part_build, 'power': part_power, 'main': part_main}[a.part](log)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {OUT}')


if __name__ == '__main__':
    main()
