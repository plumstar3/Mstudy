"""
A056(AEXP-056): 開花前の雨の直後の減少で見分けられるか(Q-076、設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち、開花の23日前〜前日の観測がそろう68件で、段階29 の components(k = 3)により
  NP_pre20   開花の20日前〜前日の θ(20点)から雨の直後の減少(19点、主)
  NP_post20  開花日〜開花後19日の θ から(19点、参考。段階39 の NP の最初の19点と同じ)
  NP_68      段階39 の NP(59点)を同じ68件で(参考)
を MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(A039 の run_config、重み1、sklearn と照合)で評価。
分割は make_splits(y68, muniCd68, 5, 20, 0)、置換は68件の中で市町村×年の中の並べ替え default_rng([76, i])。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A056/run_A056.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A056/run_A056.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A056/(試運転は trial/)
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A049'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A025'))
import run_A049 as a49  # noqa: E402
import run_A025 as a25  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

a39 = a49.a39
s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
s29 = a25.s29
D39 = a39.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A056')
L = 20            # 窓の長さ(θ の点数)
CTX = 3           # 窓の最初の日の雨の判定に使う前の日数(段階29 の k = 3)
OFF = list(range(-L - CTX, 60))   # 開花日からの日のずれ −23 … 59
EXPECT = {'n': 68, 'n_high': 33, 'n_muni': 15, 'n_groups': 20}


def load_theta(meta):
    """θ(開花日 + d)、d = −23 … 59。収穫日より後の観測は使わない(段階39 と同じ)。観測の無い日は NaN。"""
    lab = pd.read_csv(a25.LAB, encoding='utf-8-sig', dtype={'muniCd': str})
    lab['flower_date'] = pd.to_datetime(lab.flower_date)
    lab['harvest_date'] = pd.to_datetime(lab.harvest_date)
    m = meta[['field_id', 'year']].merge(lab[['field_id', 'year', 'flower_date', 'harvest_date']], how='left')
    assert len(m) == len(meta) and m.flower_date.notna().all()
    ts = pd.read_csv(a25.TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515].copy()
    ts['date'] = pd.to_datetime(ts.date)
    series = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    TH = np.full((len(m), len(OFF)), np.nan)
    for i, r in m.iterrows():
        s = series[(r.field_id, r.year)]
        s = s[s.index <= r.harvest_date]
        TH[i] = s.reindex([r.flower_date + pd.Timedelta(days=d) for d in OFF]).to_numpy(float)
    return TH


def np_from(th):
    """th: (n, CTX + T) の θ。段階29 の components(k = 3)の N_post (n, T−1) と雨の日・雨の直後の日のフラグ。"""
    pre = th[:, 1:CTX + 1] - th[:, 0:CTX]
    X = th[:, CTX:][:, None, :]
    comps, rain, post = s29.components(X, pre, 3)
    return comps['N_post'][:, 0, :], rain, post


def col(d):
    return OFF.index(d)


def build(meta, log):
    TH = load_theta(meta)
    NPX = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    # 確認0: θ(−3 … 59) から作り直した NP が段階39 の NP_X.npy と一致
    NPfull, _, _ = np_from(TH[:, col(-3):])
    ok0 = np.array_equal(NPfull, NPX)
    log(f'  確認0 θ(−3〜59) から作り直した NP が段階39 の NP_X.npy と一致: {ok0}')
    if not ok0:
        raise SystemExit('段階39 の NP と一致しない。止めて報告する')
    keep = ~np.isnan(TH[:, col(-L - CTX):col(0)]).any(1)
    ms = meta[keep].reset_index(drop=True)
    got = {'n': int(keep.sum()), 'n_high': int(ms.y.sum()), 'n_muni': ms.muniCd.nunique(), 'n_groups': ms.muniyear.nunique()}
    log(f'  開花の {L + CTX} 日前〜前日がそろう件: {got}(想定 {EXPECT})、年 {ms.year.value_counts().sort_index().to_dict()}')
    if got != EXPECT:
        raise SystemExit('件数・クラスの数が想定と違う。止めて報告する')
    th = TH[keep]
    pre20, r_pre, p_pre = np_from(th[:, col(-L - CTX):col(0)])
    post20, r_post, p_post = np_from(th[:, col(-CTX):col(L)])
    ok1 = np.array_equal(post20, NPX[keep][:, :L - 1])
    log(f'  確認1 NP_post20 が段階39 の NP の最初の {L - 1} 点と一致: {ok1}')
    assert ok1 and pre20.shape == (len(ms), L - 1)
    desc = []
    for nm, rr, pp, v in (('NP_pre20', r_pre, p_pre, pre20), ('NP_post20', r_post, p_post, post20)):
        desc.append({'input': nm, 'rain_days_mean': rr.sum(1).mean(), 'post_days_mean': pp.sum(1).mean(),
                     'nonzero_days_mean': (v != 0).sum(1).mean(), 'sum_mean': v.sum(1).mean(),
                     'frac_no_post_day': (pp.sum(1) == 0).mean()})
    dd = pd.DataFrame(desc)
    log('\n[記述(ラベルなし)] 19日あたりの雨の日・雨の直後の日・0でない日の数、NP の和の平均\n' + dd.round(4).to_string(index=False))
    X = {'NP_pre20': pre20[:, None, :], 'NP_post20': post20[:, None, :], 'NP_68': NPX[keep][:, None, :]}
    return ms, X, dd


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    meta_all = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta_all) != 120 or int(meta_all.y.sum()) != 61 or (meta_all.field_id == 515).any():
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    meta, X, dd = build(meta_all, log)
    dd.to_csv(os.path.join(out_dir, 'describe_windows.csv'), index=False, encoding='utf-8-sig')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '開花前の窓がそろう68件')
    PI = a49.make_perm(meta, P, 76)
    log('  確認2 置換は市町村×年の中だけで並べ替える: True')
    rows, res = [], {}
    lbl = f'{seeds[0]}-{seeds[-1]}'
    for nm, role in (('NP_pre20', '主'), ('NP_post20', '参考'), ('NP_68', '参考')):
        log(f'\n[{nm}]({role}、形 {X[nm].shape})')
        res[nm] = a39.run_config(nm, X[nm], meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
        a49.summarize(nm, role, res[nm], meta, sp, P, lbl, rows, log)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[k]['seed']) for k in res]).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False,
                                                                 encoding='utf-8-sig')
    pairs = [('NP_pre20', 'NP_post20'), ('NP_pre20', 'NP_68'), ('NP_post20', 'NP_68')]
    dfd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '開花前の窓がそろう68件')
    dfd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dfd.round(4).to_string(index=False))
    # 記述: 年ごとの合算 AUC(同じ年のペアだけ)
    yr = meta.year.to_numpy()
    yrows = []
    for nm in res:
        C, Nn = s27.pair_sums(res[nm]['S'], meta, sp)
        for yv in sorted(set(yr)):
            mk = (yr[:, None] == yv) & (yr[None, :] == yv)
            yrows.append({'config': nm, 'year': yv, 'pooled_auc': (C * mk).sum() / max((Nn * mk).sum(), 1),
                          'pairs_per_seed': (Nn * mk).sum() / res[nm]['S'].shape[0]})
    yd = pd.DataFrame(yrows)
    yd.to_csv(os.path.join(out_dir, 'by_year.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述] 同じ年のペアだけの合算 AUC\n' + yd.round(4).to_string(index=False))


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
    log(f'A056({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-076')
    if args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
