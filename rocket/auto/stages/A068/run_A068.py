"""
A068(AEXP-068): NP_S と「同じ雨への反応のしやすさ」の切り分け(Q-089、レビュー 2026-12-10 §6-1)。
記述のみ・置換なし・p なし・再学習なし。設定・読み方は計算の前に plan_queue.md の Q-089 に記入。

  反応の定義: 降水の日 = APCPRA(t) ≥ c mm(t = 0〜58、c = 1・5)。反応 = Δθ(t) > 0 または Δθ(t+1) > 0。
  件ごとに 反応率 RR_c、反応した日の上昇量 max(Δθ(t),0) + max(Δθ(t+1),0) の中央値 RM_c。
  (a) ラベルなしの分布、S の次の上昇の日・イベントの始まりの日の降水量、frac_S と RR_1・RM_1 の層内 Spearman
  (b) 多収 − 低収(集団1票)、市町村単位のクラスターブートストラップ2000回(default_rng(89))
  (c) NP_S(A063・A065)・NP(段階39・A065)の保存 OOF スコアと RR・RM の層内 Spearman、|ρ(NP_S)| − |ρ(NP)| の区間

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A068/run_A068.py
出力: rocket/auto/outputs/A068/
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
for st in ['A039', 'A067']:
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', st))
import run_A039 as a39  # noqa: E402
import run_A067 as a67  # noqa: E402

s38 = a39.s38
D39 = a39.D39
D30 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A030')
D63 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A063')
O63 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A063')
O64 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A064')
O65 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A065')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A068')
N_BOOT = 2000
THRESH = (1.0, 5.0)


def response_features(dext, PR):
    """件ごとの降水の日の数・反応率・上昇量の中央値。dext の列 = t + 2、PR の列 = t + 3。"""
    n = dext.shape[0]
    out = {}
    for c in THRESH:
        nd, rr, rm = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
        for i in range(n):
            ts = [t for t in range(0, 59) if PR[i, t + 3] >= c]
            nd[i] = len(ts)
            if not ts:
                continue
            d0 = np.array([dext[i, t + 2] for t in ts])
            d1 = np.array([dext[i, t + 3] for t in ts])
            resp = (d0 > 0) | (d1 > 0)
            rr[i] = resp.mean()
            if resp.any():
                rm[i] = np.median((np.maximum(d0, 0) + np.maximum(d1, 0))[resp])
        k = int(c)
        out[f'ndays_{k}'], out[f'RR_{k}'], out[f'RM_{k}'] = nd, rr, rm
    return out


def boot_diff_ci(a, b, gmuni, boot_idx):
    """集団ごとの値 a, b について、集団1票の平均の差 mean(a) − mean(b) の区間。"""
    munis = np.unique(gmuni)
    by_m = {m: np.flatnonzero(gmuni == m) for m in munis}
    vals = []
    for idx in boot_idx:
        sel = np.concatenate([by_m[munis[j]] for j in idx])
        vals.append(np.nanmean(a[sel]) - np.nanmean(b[sel]))
    return np.nanquantile(vals, [0.025, 0.975])


def load_scores(log):
    sc = {}
    for nm, path, seeds in [('NP_S_A063', os.path.join(O63, 'partial_NP_S.pkl'), list(range(10))),
                            ('NP_S_A065', os.path.join(O65, 'partial_NP_S.pkl'), list(range(10, 20))),
                            ('NP_A065', os.path.join(O65, 'partial_NP.pkl'), list(range(10, 20)))]:
        sv = pickle.load(open(path, 'rb'))
        assert sv['tag']['n'] == 120 and sv['tag']['seeds'] == seeds, (nm, sv['tag'])
        sc[nm] = (np.nanmean(sv['out']['S'], axis=(0, 1)), np.mean([r['all_auc'] for r in sv['out']['seed']]))
    ref = a39.load_ref(list(range(10)))
    sc['NP_st39'] = (np.nanmean(ref['S'], axis=(0, 1)), np.mean([r['all_auc'] for r in ref['seed']]))
    for nm, (_, a) in sc.items():
        log(f'  確認 {nm} の保存値 AUC {a:.4f}')
    expect = {'NP_S_A063': 0.670, 'NP_S_A065': 0.655, 'NP_st39': 0.652}
    for nm, v in expect.items():
        if abs(sc[nm][1] - v) > 5e-4:
            raise SystemExit(f'{nm} の保存値が report({v})と一致しない。止めて報告する')
    return {k: v[0] for k, v in sc.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    log('A068  設定は plan_queue.md の Q-089(記述のみ、置換なし・p なし)')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    TH, m38 = s38.load_cases()
    th, _ = s38.theta_ext(TH, m38)
    assert np.array_equal(m38.field_id.values, meta.field_id.values) and np.array_equal(m38.year.values, meta.year.values)
    pre = th[:, 1:4] - th[:, 0:3]
    dext = np.concatenate([np.nan_to_num(pre, nan=0.0), np.diff(th[:, 3:], axis=1)], axis=1)   # t = −2 … 59(A064 と同じ)
    PR = np.load(os.path.join(D30, 'APCPRA.npy'))          # t = −3〜59
    meta30 = pd.read_csv(os.path.join(D30, 'meta.csv'), encoding='utf-8-sig')
    assert np.array_equal(meta30.field_id.values, meta.field_id.values) and PR.shape[1] == 63
    log(f'  dext {dext.shape}・APCPRA {PR.shape}、欠測 Δθ(t ≥ 0) {int(np.isnan(dext[:, 2:]).sum())}')

    E = pd.read_csv(os.path.join(O64, 'events_irr.csv'), encoding='utf-8-sig')
    E63 = pd.read_csv(os.path.join(D63, 'events_kind.csv'), encoding='utf-8-sig')
    assert len(E) == len(E63) and np.array_equal(E.t_start.values, E63.t_start.values)
    n = len(meta)
    F = response_features(dext, PR)
    F['n_S'] = np.bincount(E.i[E.kind == 'S'], minlength=n).astype(float)
    F['n_L'] = np.bincount(E.i[E.kind == 'L'], minlength=n).astype(float)
    F['frac_S'] = F['n_S'] / np.maximum(F['n_S'] + F['n_L'], 1)
    per = pd.concat([meta[['field_id', 'year', 'muniCd', 'muniyear', 'y']], pd.DataFrame(F)], axis=1)

    y = meta.y.values
    gname = meta.muniyear.to_numpy(dtype=str)
    groups_all = list(pd.unique(gname))
    groups = [k for k in groups_all if len(set(y[gname == k])) == 2]
    gmuni = np.array([meta.muniCd[gname == k].iloc[0] for k in groups])
    log(f'  集団 {len(groups_all)}(両クラスあり {len(groups)})・市町村 {len(set(gmuni))}')

    # (a) ラベルなしの分布
    log('\n[記述 a] 件ごとの降水の日・反応率・上昇量(ラベルなし)')
    rows = []
    for v in ['ndays_1', 'RR_1', 'RM_1', 'ndays_5', 'RR_5', 'RM_5', 'n_S', 'n_L', 'frac_S']:
        x = per[v].values
        sd_in = np.nanmean([np.nanstd(x[gname == k]) for k in groups_all if np.sum(gname == k) >= 2])
        rows.append({'var': v, 'n_nonmissing': int(np.sum(~np.isnan(x))), 'mean': np.nanmean(x),
                     'q25': np.nanquantile(x, .25), 'median': np.nanmedian(x), 'q75': np.nanquantile(x, .75),
                     'sd_all': np.nanstd(x), 'sd_within_group_mean': sd_in})
    da = pd.DataFrame(rows)
    da.to_csv(os.path.join(OUT, 'describe_a_dist.csv'), index=False, encoding='utf-8-sig')
    log(da.round(4).to_string(index=False))

    # 同じ市町村×年の中で降水がどれだけ共通か(ラベルなし)
    sd_pr = np.nanmean([PR[gname == k][:, 3:62].std(0).mean() for k in groups_all if np.sum(gname == k) >= 2])
    same_rain = np.nanmean([np.mean([np.array_equal(PR[gname == k][0, 3:62] >= 1, r[3:62] >= 1) for r in PR[gname == k]])
                            for k in groups_all])
    log(f'  集団の中の降水の SD(日ごとの平均) {sd_pr:.3f} mm、集団の中で ≥ 1 mm の日の並びが1件目と同じ件の割合 {same_rain:.3f}')

    # イベントの降水量
    ev = []
    for _, e in E.iterrows():
        i = int(e.i)
        ev.append({'kind': e.kind, 'what': 'start', 'pr': PR[i, int(e.t_start) + 3]})
        if e.kind == 'S':
            ev.append({'kind': e.kind, 'what': 'next_rise', 'pr': PR[i, int(e.t_next) + 3]})
    ev = pd.DataFrame(ev)
    evs = ev.groupby(['kind', 'what']).pr.agg(
        n='size', q25=lambda s: s.quantile(.25), median='median', q75=lambda s: s.quantile(.75),
        frac_ge1=lambda s: np.mean(s >= 1), frac_ge5=lambda s: np.mean(s >= 5)).reset_index()
    evs.to_csv(os.path.join(OUT, 'describe_a_event_rain.csv'), index=False, encoding='utf-8-sig')
    log('\n  イベントの日の降水量(当日の APCPRA、mm)\n' + evs.round(3).to_string(index=False))

    rho_fs = {}
    for v in ['RR_1', 'RM_1', 'RR_5', 'RM_5']:
        r = a67.group_spearman(per[v].values, per.frac_S.values, gname, groups_all)
        rho_fs[v] = (np.nanmean(r), int(np.sum(~np.isnan(r))))
    log('  frac_S と反応の層内 Spearman(集団を同じ重み、全集団): '
        + '、'.join(f'{k} {m:+.3f}(集団 {c})' for k, (m, c) in rho_fs.items()))

    rng = np.random.default_rng(89)
    munis = np.unique(gmuni)
    boot_idx = [rng.integers(0, len(munis), len(munis)) for _ in range(N_BOOT)]

    # (b) 集団の中の差
    rows = []
    for v in ['RR_1', 'RR_5', 'RM_1', 'RM_5', 'ndays_1', 'ndays_5', 'frac_S', 'n_S']:
        pg = a67.group_diff(per[v].values, y, gname, groups)
        lo, hi = a67.boot_ci(pg, gmuni, boot_idx)
        rows.append({'var': v, 'mean_high': np.nanmean(per[v][y == 1]), 'mean_low': np.nanmean(per[v][y == 0]),
                     'n_groups': int(np.sum(~np.isnan(pg))), 'diff_group_mean': np.nanmean(pg), 'ci_lo': lo, 'ci_hi': hi,
                     'frac_groups_high_gt_low': np.mean(pg[~np.isnan(pg)] > 0)})
    db = pd.DataFrame(rows)
    db.to_csv(os.path.join(OUT, 'describe_b_groupdiff.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述 b] 多収 − 低収(集団1票、両クラスのある集団)\n' + db.round(4).to_string(index=False))

    # (c) スコアとの層内 Spearman
    log('\n[記述 c] 保存 OOF スコア')
    sc = load_scores(log)
    for a_, b_ in [('NP_S_A063', 'NP_st39'), ('NP_S_A065', 'NP_A065'), ('NP_S_A063', 'NP_S_A065'), ('NP_st39', 'NP_A065')]:
        log(f'  スコアの相関 {a_} vs {b_}: {np.corrcoef(sc[a_], sc[b_])[0, 1]:.3f}')
    rows = []
    rho_g = {}
    for v in ['RR_1', 'RR_5', 'RM_1', 'RM_5', 'frac_S']:
        for nm, s in sc.items():
            r = a67.group_spearman(per[v].values, s, gname, groups)
            rho_g[(v, nm)] = r
            lo, hi = a67.boot_ci(r, gmuni, boot_idx)
            rows.append({'var': v, 'score': nm, 'rho_group_mean': np.nanmean(r), 'ci_lo': lo, 'ci_hi': hi,
                         'n_groups': int(np.sum(~np.isnan(r)))})
    dc = pd.DataFrame(rows)
    drows = []
    for v in ['RR_1', 'RR_5', 'RM_1', 'RM_5', 'frac_S']:
        for a_, b_ in [('NP_S_A063', 'NP_st39'), ('NP_S_A065', 'NP_A065')]:
            ra, rb = rho_g[(v, a_)], rho_g[(v, b_)]
            ok = ~np.isnan(ra) & ~np.isnan(rb)
            ma, mb = np.nanmean(ra[ok]), np.nanmean(rb[ok])
            lo, hi = boot_diff_ci(np.where(ok, ra, np.nan) * np.sign(ma), np.where(ok, rb, np.nan) * np.sign(mb),
                                  gmuni, boot_idx)
            drows.append({'var': v, 'pair': f'{a_} - {b_}', 'abs_rho_NP_S': abs(ma), 'abs_rho_NP': abs(mb),
                          'diff_abs': abs(ma) - abs(mb), 'ci_lo': lo, 'ci_hi': hi})
    dd = pd.DataFrame(drows)
    dc.to_csv(os.path.join(OUT, 'describe_c_score_rho.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(OUT, 'describe_c_absdiff.csv'), index=False, encoding='utf-8-sig')
    log('  スコアと反応の層内 Spearman(集団1票、区間は市町村ブートストラップ)\n'
        + dc.pivot(index='var', columns='score', values='rho_group_mean').round(3).to_string())
    log(dc.round(3).to_string(index=False))
    log('  |ρ(NP_S)| − |ρ(NP)|(区間は各平均の向きをそろえた差の区間)\n' + dd.round(3).to_string(index=False))

    # 事前の読み方(RR_1)
    readings = {}
    for a_, b_ in [('NP_S_A063', 'NP_st39'), ('NP_S_A065', 'NP_A065')]:
        rs, rn = abs(np.nanmean(rho_g[('RR_1', a_)])), abs(np.nanmean(rho_g[('RR_1', b_)]))
        readings[a_] = 2 if rs < 0.10 else (1 if rs >= rn - 0.05 else 3)
        log(f'[事前の読み方] {a_} / {b_}: |ρ(NP_S, RR_1)| {rs:.3f}、|ρ(NP, RR_1)| {rn:.3f} → 読み方 {readings[a_]}')
    per.to_csv(os.path.join(OUT, 'per_case_response.csv'), index=False, encoding='utf-8-sig')
    logf.close()


if __name__ == '__main__':
    main()
