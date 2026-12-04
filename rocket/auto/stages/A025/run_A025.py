"""
A025 / AEXP-025: 2〜3圃場の集団の件を学習にだけ加える(Q-040、計算の前に plan_queue.md に記入)。

主ラベル label_muniyear_median(4圃場以上の集団)の120件に、label_muniyear_median_min2 で2〜3圃場の集団に付いた
ラベルの件(label_muniyear_median は空欄)を、各 fold の学習側にだけ加える。テスト fold の市町村の追加の件は除く。
テストは主の評価と同じ120件の fold(make_splits(y, muniCd, 5, 20, 0))。
入力は段階39 の NP(雨の直後の減少)と段階41 の D(1次差分)。120件では保存済みの入力と一致することを確かめる。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A025/run_A025.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A025/run_A025.py --part trial   (乱数0・置換20、NP_aug だけ)
  venv_rocket/Scripts/python auto/stages/A025/run_A025.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: auto/outputs/A025/(試運転は trial/)、入力は auto/data/A025/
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits, permute_within  # noqa: E402

s38, s6, s13, s27, s29 = s39.s38, s39.s6, s39.s13, s39.s27, s39.s29
s12 = s13.s12
TS = os.path.join(ROCKET_DIR, 'data', 'processed', 'soilmoisture_timeseries_fixed.csv')
LAB = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
O41 = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A025')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A025')
MAIN_LABEL = 'label_muniyear_median'
MIN2 = 'label_muniyear_median_min2'
T_LEN = 60
K = 3
N_BOOT = 2000
REF = {'NP_aug': ('NP', os.path.join(O39, 'partial_NP.pkl')), 'D_aug': ('D_full', os.path.join(O41, 'partial_D_full.pkl'))}


# ---------------------------------------------------------------- 入力
def build_theta(lab, sel):
    """θ(−3) … θ(59)(63点)。窓の60日は収穫日以前で全部そろう件だけ(段階36 の規則)、θ(−3)・θ(−2) は段階38 の theta_ext と同じく fixed 版から。"""
    ts = pd.read_csv(TS, encoding='utf-8-sig')
    ts = ts[ts.field_id != 515].copy()
    ts['date'] = pd.to_datetime(ts.date)
    raw = {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}
    tsh = ts.merge(lab[['field_id', 'year', 'harvest_date']], on=['field_id', 'year'])
    tsh = tsh[tsh.date <= tsh.harvest_date]
    series = {k: g.set_index('date').VWC for k, g in tsh.groupby(['field_id', 'year'])}
    TH, keep, excl = [], [], []
    for i, r in lab[sel].iterrows():
        s = series.get((r.field_id, r.year))
        if s is None:
            excl.append((r.field_id, r.year, '系列なし'))
            continue
        w = s.reindex(pd.date_range(r.flower_date, periods=T_LEN))
        if w.isna().any():
            excl.append((r.field_id, r.year, f'窓の中に観測の無い日 {int(w.isna().sum())}'))
            continue
        prev1 = s.get(r.flower_date - pd.Timedelta(days=1), np.nan)
        rr = raw[(r.field_id, r.year)]
        prev = [rr.get(r.flower_date + pd.Timedelta(days=d), np.nan) for d in (-3, -2)]
        TH.append(np.concatenate([prev, [prev1], w.to_numpy(float)]))
        keep.append(i)
    return np.array(TH), lab.loc[keep].reset_index(drop=True), excl


def make_inputs(th):
    X = th[:, 3:][:, None, :]
    pre = th[:, 1:4] - th[:, 0:3]
    comps, rain, post = s29.components(X, pre, K)
    NP = comps['N_post'][:, 0, :]
    D = np.diff(th[:, 3:], axis=1)
    return NP, D


def part_prep(log):
    log('\n==== 入力の作成と確認 ====')
    lab = pd.read_csv(LAB, encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ['flower_date', 'harvest_date']:
        lab[c] = pd.to_datetime(lab[c])
    lab['muniyear'] = lab.muniCd + '_' + lab.year.astype(str)
    lab = lab[lab.field_id != 515].reset_index(drop=True)
    gsize = lab.groupby('muniyear').size()
    lab['group_size'] = lab.muniyear.map(gsize)
    # 主の120件(段階39 の順)
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(m39) != 120 or int(m39.y.sum()) != 61:
        raise SystemExit('段階39 の meta が想定(120件、多収61)と違う。止めて報告する')
    thm, mm, _ = build_theta(lab, lab[MAIN_LABEL].notna())
    key = dict(zip(zip(mm.field_id, mm.year), range(len(mm))))
    idx = [key[(f, y)] for f, y in zip(m39.field_id, m39.year)]
    assert len(mm) == 120, f'主の件数 {len(mm)}'
    thm = thm[idx]
    NPm, Dm = make_inputs(thm)
    np39 = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    d41 = np.load(os.path.join(D41, 'D_full_X.npy'))[:, 0, :]
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    ok41 = np.array_equal(m41.field_id.values, m39.field_id.values) and np.array_equal(m41.year.values, m39.year.values)
    ok_np = np.array_equal(NPm, np39)
    ok_d = np.allclose(Dm, d41, rtol=0, atol=1e-12)
    log(f'  確認 120件: NP が段階39 の NP_X.npy と一致 {ok_np}、D が段階41 の D_full_X.npy と一致 {ok_d}、段階41 の meta の順が段階39 と同じ {ok41}')
    if not (ok_np and ok_d and ok41):
        raise SystemExit('保存済みの入力と一致しない。止めて報告する')
    # 追加の件
    sel = lab[MIN2].notna() & lab[MAIN_LABEL].isna()
    log(f'  追加の候補(min2 あり・median 空欄): {int(sel.sum())} 件、集団の大きさ {lab[sel].group_size.value_counts().sort_index().to_dict()}')
    the, me, excl = build_theta(lab, sel)
    NPe, De = make_inputs(the)
    me['y'] = me[MIN2].astype(int)
    log(f'  窓の60日がそろう追加の件 {len(me)}(多収 {int(me.y.sum())} / 低収 {int((1 - me.y).sum())})、外した {len(excl)} 件 '
        f'{pd.Series([e[2].split(" ")[0] for e in excl]).value_counts().to_dict()}')
    log(f'  年 {me.year.value_counts().sort_index().to_dict()}、集団 {me.muniyear.nunique()} 個(大きさ(窓の後) '
        f'{me.muniyear.value_counts().value_counts().sort_index().to_dict()})、市町村 {me.muniCd.nunique()} '
        f'(うち主の120件と同じ市町村 {int(me.muniCd.isin(set(m39.muniCd)).sum())} 件・{len(set(me.muniCd) & set(m39.muniCd))} 市町村)')
    cls = me.groupby('muniyear').y.agg(['size', 'sum'])
    log(f'  集団の中で片方のクラスだけの追加の集団 {int(((cls["sum"] == 0) | (cls["sum"] == cls["size"])).sum())} 個')
    log(f'  NP の0でない日の割合: 主 {np.mean(NPm != 0):.3f} / 追加 {np.mean(NPe != 0):.3f}、θ(−3)〜θ(−1) の欠け: 追加 '
        f'{int(np.isnan(the[:, :3]).any(axis=1).sum())} 件')
    os.makedirs(NEW_DATA, exist_ok=True)
    meta_all = pd.concat([m39.assign(is_main=True)[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'is_main']],
                          me.assign(is_main=False)[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'is_main']]], ignore_index=True)
    meta_all.to_csv(os.path.join(NEW_DATA, 'meta_all.csv'), index=False, encoding='utf-8-sig')
    np.save(os.path.join(NEW_DATA, 'NP_all.npy'), np.vstack([NPm, NPe])[:, None, :])
    np.save(os.path.join(NEW_DATA, 'D_all.npy'), np.vstack([Dm, De])[:, None, :])
    pd.DataFrame(excl, columns=['field_id', 'year', 'reason']).to_csv(os.path.join(NEW_DATA, 'excluded_extra.csv'), index=False,
                                                                       encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def _fold_aug(seed, X, tr, te):
    tf = make_pipeline(s6.Panel('minirocket', random_state=seed), StandardScaler(with_mean=False)).fit(X[tr])
    return tf.transform(X[tr]), tf.transform(X[te])


def _m_fold2(Ftr, Fte, y_tr, Yp_tr):
    dec, ok, nredo = s12._m_fold(Ftr, Fte, y_tr, Yp_tr)
    alpha = s6.RidgeNTrain().fit(Ftr, y_tr).alpha_ / len(Ftr)
    return dec, ok, nredo, alpha


def aug_splits(meta_all, sp):
    main = np.flatnonzero(meta_all.is_main.values)
    extra = np.flatnonzero(~meta_all.is_main.values)
    mc = meta_all.muniCd.values
    out = []
    for r, f, tr, te in sp:
        tm = set(mc[main[te]])
        ex = extra[~np.isin(mc[extra], list(tm))]
        out.append((r, f, np.concatenate([main[tr], ex]), main[te]))
    return out


def run_aug(name, X, meta_all, meta, sp, spa, seeds, P, log, out_dir):
    part = os.path.join(out_dir, f'partial_{name}.pkl')
    tag = {'seeds': seeds, 'P': P, 'n_all': len(meta_all)}
    if os.path.exists(part):
        saved = pickle.load(open(part, 'rb'))
        if saved['tag'] == tag:
            log(f'  {name}: 途中結果を読み込んだ')
            return saved['out']
    y_all = meta_all.y.values
    ps = s13.perm_sets('median', meta, P)
    ex = ~meta_all.is_main.values
    Ye = np.array([permute_within(y_all[ex], meta_all.muniyear.values[ex], np.random.default_rng([25, i])) for i in range(P)])
    Yp_all = np.hstack([ps[0], Ye])
    S = np.full((len(seeds), s6.N_REPEATS, len(meta)), np.nan)
    rows, nulls = [], {'all': [], 'W': [], 'B': []}
    t0 = time.time()
    for si, seed in enumerate(seeds):
        feats = Parallel(n_jobs=s13.N_JOBS)(delayed(_fold_aug)(seed, X, tr, te) for r, f, tr, te in spa)
        res = Parallel(n_jobs=s13.N_JOBS)(delayed(_m_fold2)(Ftr, Fte, y_all[tr], Yp_all[:, tr])
                                          for (r, f, tr, te), (Ftr, Fte) in zip(spa, feats))
        del feats
        assert all(o[1] for o in res), '観測ラベルでの alpha・決定関数が sklearn と一致しない fold がある'
        decs = [o[0] for o in res]
        alphas = np.array([o[3] for o in res])
        obs, null = s13.analyse(decs, meta, sp, ps)
        for k in nulls:
            nulls[k].append(null[k])
        for (r, f, tr, te), dec in zip(sp, decs):
            S[si, r, te] = dec[0]
        row = {'config': name, 'seed': seed, 'all_auc': np.nanmean(obs['fold_auc']), 'all_bacc': np.nanmean(obs['fold_bacc']),
               'alpha_at_max': np.isclose(alphas, s6.BASE_ALPHAS[-1]).mean(), 'redo': sum(o[2] for o in res)}
        for t in s13.TYPES:
            row[t] = np.nanmean(obs[t][0])
        rows.append(row)
        log(f'    {name} 乱数{seed}: 全体 AUC {row["all_auc"]:.3f} bacc {row["all_bacc"]:.3f}  '
            + '  '.join(f'{t} {row[t]:.3f}' for t in s13.TYPES) + f'  alpha 上限 {row["alpha_at_max"]:.2f}'
            f'(学習し直した組 {row["redo"]}、{time.time() - t0:.0f} 秒)')
    per = pd.DataFrame(rows)
    summ = []
    null_all = np.mean(np.stack(nulls['all']), axis=0)
    np.save(os.path.join(out_dir, f'null_{name}.npy'), null_all)
    for met, nl in [('all_auc', null_all[:, 1]), ('all_bacc', null_all[:, 0]),
                    ('W', np.mean(np.stack(nulls['W']), axis=0)), ('B', np.mean(np.stack(nulls['B']), axis=0))]:
        v = per[met].mean()
        summ.append({'config': name, 'metric': met, 'mean': v, 'seed_min': per[met].min(), 'seed_max': per[met].max(),
                     'null_mean': np.nanmean(nl), 'null_q95': np.nanquantile(nl, .95), 'p': (1 + np.sum(nl >= v)) / (1 + P),
                     'n_perm': P, 'alpha_at_max': per.alpha_at_max.mean()})
    out = {'per_seed': per, 'summary': pd.DataFrame(summ), 'S': S}
    pickle.dump({'tag': tag, 'out': out}, open(part, 'wb'))
    s = out['summary']
    log(f'  {name}: ' + '  '.join(f'{r.metric} {r["mean"]:.3f}(q95 {r.null_q95:.3f}, p={r.p:.4f})' for _, r in s.iterrows())
        + f'  [{time.time() - t0:.0f}s]')
    return out


def part_eval(log, out_dir, seeds, P, n_boot, names):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回、{names}) ====')
    s6.N_JOBS = s13.N_JOBS
    meta_all = pd.read_csv(os.path.join(NEW_DATA, 'meta_all.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    meta = m39.copy()
    assert np.array_equal(meta_all.field_id.values[:120], meta.field_id.values) and meta_all.is_main.values[:120].all()
    assert not meta_all.is_main.values[120:].any()
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    spa = aug_splits(meta_all, sp)
    mc = meta_all.muniCd.values
    leak = any(len(set(mc[tr]) & set(mc[te])) for r, f, tr, te in spa)
    ntr = np.array([len(tr) for r, f, tr, te in spa])
    nex = np.array([len(tr) - len(tr0) for (r, f, tr, te), (_, _, tr0, _) in zip(spa, sp)])
    log(f'  確認 追加後の学習とテストで市町村が重ならない: {not leak}。学習件数 {ntr.min()}〜{ntr.max()}(平均 {ntr.mean():.1f})、'
        f'うち追加の件 {nex.min()}〜{nex.max()}(平均 {nex.mean():.1f}、追加の全 {int((~meta_all.is_main).sum())} 件)')
    assert not leak
    pd.DataFrame({'repeat': [s[0] for s in sp], 'fold': [s[1] for s in sp], 'n_train': ntr, 'n_extra': nex}).to_csv(
        os.path.join(out_dir, 'fold_sizes.csv'), index=False, encoding='utf-8-sig')
    res, sums, pers = {}, [], []
    for nm in names:
        X = np.load(os.path.join(NEW_DATA, f'{nm.split("_")[0]}_all.npy'))
        log(f'\n[{nm}]  学習 = 120件の学習側 + 追加、テスト = 120件の fold')
        res[nm] = run_aug(nm, X, meta_all, meta, sp, spa, seeds, P, log, out_dir)
        sums.append(res[nm]['summary'])
        pers.append(res[nm]['per_seed'])
    sm = pd.concat(sums, ignore_index=True)
    # 参照(保存済み)
    refrows, drows, boots = [], [], []
    for nm in names:
        rn, path = REF[nm]
        saved = pickle.load(open(path, 'rb'))
        assert saved['tag']['seeds'] == list(range(10)) and saved['tag']['n'] == 120
        Sref = saved['out']['S'][:len(seeds)]
        rps = pd.DataFrame(saved['out']['seed'])
        rps = rps[rps.seed.isin(seeds)]
        refrows.append({'config': rn, 'all_auc': rps.all_auc.mean(), 'W': rps.W.mean(), 'B': rps.B.mean(),
                        'alpha_at_max': rps.alpha_at_max.mean()})
        Ca, N0 = s27.pair_sums(res[nm]['S'], meta, sp)
        Cr, N1 = s27.pair_sums(Sref, meta, sp)
        assert np.array_equal(N0, N1)
        boot, pooled = s27.boot_diff({nm: Ca, rn: Cr}, N0, meta, n_boot)
        d = boot[nm] - boot[rn]
        drows.append({'comparison': f'{nm} − {rn}', 'point_fold_mean': res[nm]['per_seed'].all_auc.mean() - rps.all_auc.mean(),
                      'point_pooled_pairs': pooled[nm] - pooled[rn], 'boot_q025': d.quantile(.025), 'boot_q975': d.quantile(.975),
                      'boot_frac_pos': (d > 0).mean(), 'n_boot': n_boot})
        boots.append(boot)
    ref = pd.DataFrame(refrows)
    dd = pd.DataFrame(drows)
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    pd.concat(pers).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    ref.to_csv(os.path.join(out_dir, 'reference.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    pd.concat(boots, axis=1).to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]')
    log(sm.round(4).to_string(index=False))
    log('\n[参照(保存済み、同じ乱数)]')
    log(ref.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', nargs='+', default=['prep'], choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    trial = 'trial' in args.part
    out_dir = os.path.join(OUT_MAIN, 'trial') if trial else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{"_".join(args.part)}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A025({" ".join(args.part)})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-040')
    if 'prep' in args.part:
        part_prep(log)
    if trial:
        part_eval(log, out_dir, [0], 20, 100, ['NP_aug'])
    if 'main' in args.part:
        part_eval(log, out_dir, list(range(10)), 1000, N_BOOT, ['NP_aug', 'D_aug'])
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
