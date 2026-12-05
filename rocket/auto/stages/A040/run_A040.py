"""
A040(AEXP-040): NP の窓を開花後59日より先に延ばす(Q-059、設定・読み方は計算の前に plan_queue.md に記入)。

集合 C74(開花起点 −3〜+74 日の VWC が欠けなく、+74 日が収穫日以前の94件、主)と C69(107件、参考)で、
  NP74 / NP69     開花後1〜L 日の N_post(段階38・39 と同じ定義、長さ L)
  NP59_c74 / _c69 同じ件の1〜59日(= 段階39 の NP を絞ったもの)
を段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)で比べる。
分類器は A039 の核の形の解き方を重み1で使う(sklearn と照合)。分割は集合ごとに make_splits(y_s, muniCd_s, 5, 20, 0)、
置換は集合の中で市町村×年の中の並べ替え default_rng([40, i])。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A040/run_A040.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A040/run_A040.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A040/(試運転は trial/)、入力は rocket/auto/data/A040/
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
s29 = s39.s29
D39 = a39.D39
TS = s38.TS
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A040')
DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A040')
SETS = {'c74': (74, '主'), 'c69': (69, '参考')}


def load_meta():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ['flower_date', 'harvest_date']:
        meta[c] = pd.to_datetime(meta[c])
    return meta


def theta_window(meta, L):
    """θ(−3) … θ(L)(L + 4 点)。欠けは NaN。+L 日が収穫日以前かも返す。"""
    ts = pd.read_csv(TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515]
    ts['date'] = pd.to_datetime(ts.date)
    ser = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    th = np.full((len(meta), L + 4), np.nan)
    for i, r in meta.iterrows():
        dates = pd.date_range(r.flower_date - pd.Timedelta(days=3), periods=L + 4)
        th[i] = ser[(r.field_id, r.year)].reindex(dates).values
    before_harvest = (meta.flower_date + pd.Timedelta(days=L) <= meta.harvest_date).values
    return th, before_harvest


def np_input(th):
    """段階38 の build_inputs と同じ: X = θ(0)〜θ(L)、pre = Δθ(−2)・Δθ(−1)・Δθ(0)、K = 3 の N_post。"""
    X = th[:, 3:][:, None, :]
    pre = th[:, 1:4] - th[:, 0:3]
    comps, rain, post = s29.components(X, pre, s38.K)
    return comps['N_post'][:, 0, :]


def part_prep(log):
    meta = load_meta()
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    np39 = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    th59, _ = theta_window(meta, 59)
    ok59 = np.array_equal(np_input(th59), np39)
    log(f'  確認1 L = 59 で作った NP が段階39 の NP_X.npy と全120件で一致: {ok59}')
    if not ok59:
        raise SystemExit('段階39 の NP と一致しない。止めて報告する')
    os.makedirs(DATA, exist_ok=True)
    cov = pd.read_csv(os.path.join(OUT_MAIN, 'coverage.csv'), encoding='utf-8-sig')
    assert np.array_equal(cov.field_id.values, meta.field_id.values)
    for nm, (L, role) in SETS.items():
        th, bh = theta_window(meta, L)
        sel = np.isfinite(th[:, 3:]).all(1) & bh       # θ(−3)〜θ(−1) の欠けは段階38 と同じく「雨の日なし」
        ok_cov = np.array_equal(sel, (cov.last_ok >= L).values)
        npL = np_input(th[sel])
        ok_head = np.array_equal(npL[:, :59], np39[sel])
        m = meta[sel].reset_index(drop=True)
        log(f'  [{nm}](L = {L}、{role}) {len(m)} 件(多収 {int(m.y.sum())} / 低収 {int((1 - m.y).sum())})・'
            f'{m.muniyear.nunique()} 集団・{m.muniCd.nunique()} 市町村。cover_A040 の件と一致 {ok_cov}、'
            f'最初の59日が段階39 の NP と一致 {ok_head}')
        if not (ok_cov and ok_head):
            raise SystemExit('件または NP が想定と違う。止めて報告する')
        tail = npL[:, 59:]
        log(f'    延ばした日(60〜{L}日)の0でない日の割合 {np.mean(tail != 0):.3f}(1〜59日 {np.mean(npL[:, :59] != 0):.3f})、'
            f'延ばした日の雨の直後の日の数の平均 多収 {(tail[m.y == 1] != 0).sum(1).mean():.2f} / 低収 '
            f'{(tail[m.y == 0] != 0).sum(1).mean():.2f}')
        np.save(os.path.join(DATA, f'NP{L}_X.npy'), npL[:, None, :])
        np.save(os.path.join(DATA, f'NP59_{nm}_X.npy'), npL[:, None, :59])
        m.to_csv(os.path.join(DATA, f'meta_{nm}.csv'), index=False, encoding='utf-8-sig')


def wilson(p, n):
    return a39.wilson(p, n)


def part_eval(log, out_dir, seeds, P, n_boot):
    s6.N_JOBS = s13.N_JOBS
    rows, diffs = [], []
    for nm, (L, role) in SETS.items():
        meta = pd.read_csv(os.path.join(DATA, f'meta_{nm}.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
        y = meta.y.values
        Xs = {f'NP{L}': np.load(os.path.join(DATA, f'NP{L}_X.npy')),
              f'NP59_{nm}': np.load(os.path.join(DATA, f'NP59_{nm}_X.npy'))}
        log(f'\n==== 集合 {nm}(L = {L}、{role}): {len(meta)} 件(多収 {int(y.sum())} / 低収 {int((1 - y).sum())}) ====')
        sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
        s38.check_splits(meta, sp, log, nm)
        g = meta.muniyear.to_numpy(dtype=str)
        PI = np.array([permute_within(np.arange(len(y)), g, np.random.default_rng([40, i]))
                       for i in range(P)]).reshape(P, len(y))
        ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
        log(f'  確認2 置換は市町村×年の中だけで並べ替える: {ok_g}')
        assert ok_g
        res = {}
        for cn, X in Xs.items():
            log(f'\n[{cn}]')
            res[cn] = a39.run_config(cn, X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
            per = pd.DataFrame(res[cn]['seed'])
            a = per.all_auc.mean()
            null = res[cn]['null'][:, 1]
            p = (int(np.sum(null >= a)) + 1) / (P + 1)
            lo, hi = wilson(p, P)
            rows.append({'set': nm, 'role': role, 'config': cn, 'n': len(y), 'length': X.shape[2],
                         'kernel_seeds': f'{seeds[0]}-{seeds[-1]}', 'n_perm': P, 'auc': a,
                         'seed_min': per.all_auc.min(), 'seed_max': per.all_auc.max(), 'bacc': per.all_bacc.mean(),
                         'null_mean': np.nanmean(null), 'auc_null_q95': np.nanquantile(null, .95), 'p': p,
                         'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05,
                         'alpha_at_max': per.alpha_at_max.mean(), 'alpha_at_max_perm': per.alpha_at_max_perm.mean()})
            log(f'  {cn}: AUC {a:.4f}(乱数 {per.all_auc.min():.4f}〜{per.all_auc.max():.4f})、帰無の平均 {np.nanmean(null):.4f}・'
                f'95%点 {rows[-1]["auc_null_q95"]:.4f}、p {p:.4f} [Wilson {lo:.4f}, {hi:.4f}]、alpha 上限 '
                f'{per.alpha_at_max.mean():.2f}')
        a_, b_ = f'NP{L}', f'NP59_{nm}'
        dd, _ = s39.diffs(res, [(a_, b_)], meta, sp, n_boot, f'{nm}(L = {L}、{role})')
        # 地域内 W(記述)
        my = meta.muniyear.to_numpy(dtype=str)
        same = my[:, None] == my[None, :]
        Cs, N0 = {}, None
        for cn in (a_, b_):
            C, Nn = s27.pair_sums(res[cn]['S'], meta, sp)
            N0 = Nn * same if N0 is None else N0
            Cs[cn] = C * same
        bootW, pooledW = s27.boot_diff(Cs, N0, meta, n_boot)
        dW = bootW[a_] - bootW[b_]
        dd = pd.concat([dd, pd.DataFrame([{'set': f'{nm} 地域内 W のペアだけ', 'comparison': f'{a_} − {b_}',
                                           'point_pooled_pairs': pooledW[a_] - pooledW[b_],
                                           'boot_q025': dW.quantile(.025), 'boot_q975': dW.quantile(.975),
                                           'boot_frac_pos': (dW > 0).mean(), 'n_boot': n_boot}])], ignore_index=True)
        log('  地域内ペアの合算 AUC(記述): ' + '  '.join(f'{k} {v:.4f}' for k, v in pooledW.items()))
        diffs.append(dd)
        ps = pd.concat([pd.DataFrame(res[cn]['seed']) for cn in res])
        ps.to_csv(os.path.join(out_dir, f'per_seed_{nm}.csv'), index=False, encoding='utf-8-sig')
        cor = np.nanmean([np.corrcoef(res[a_]['S'][si, rr], res[b_]['S'][si, rr])[0, 1]
                          for si in range(len(seeds)) for rr in range(s6.N_REPEATS)])
        log(f'  OOF スコアの Pearson 相関 {a_}~{b_}(記述): {cor:.3f}')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd = pd.concat(diffs, ignore_index=True)
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A040({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-059')
    if args.part == 'prep':
        part_prep(log)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
