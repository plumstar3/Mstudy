"""段階58: 開花日を元Excel の記載(旬を含む)で更新し、主な結果が変わらないかを確かめる(EXP-067、D-038、データの整備と確認)。

先に scripts/build_flowering_v2.py を実行しておく。すべて venv_rocket。
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage58\\run_stage58.py --part check   K1〜K5(ラベル・AUC を使わない)
  ... --part trial   更新前の入力の再現と、保存済みの結果の再現(乱数0・置換20)
  ... --part main    NP・N・D(MiniRocket)と longstretch1 の更新前後の比較(置換1000回)
"""
import argparse
import datetime
import os
import pickle
import re
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage55'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage38'))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'scripts'))
import run_stage38 as s38  # noqa: E402  run_mr・K
import run_stage55 as s55  # noqa: E402  longstretch
import build_flowering_v2 as bf  # noqa: E402  文字の読み方

s6, s13, s27, s29, s52 = s38.s6, s38.s13, s38.s27, s38.s29, s55.s52
PROC = os.path.join(ROCKET_DIR, 'data', 'processed')
D43, D58 = os.path.join(PROC, 'stage43'), os.path.join(PROC, 'stage58')
O42 = os.path.join(ROCKET_DIR, 'outputs', 'stage42')
S02 = os.path.join(ROCKET_DIR, 'outputs', 'stage55', 'runs', 'S02.npz')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage58')
LOGF = os.path.join(OUT, 'run_log.txt')
os.makedirs(OUT, exist_ok=True)
MAIN = 'label_muniyear_median'
P, NB, SEEDS = 1000, 2000, list(range(10))
INK, MUTED, C_IN, C_OUT, C_RNG = '#28251f', '#7a7770', '#2a78d6', '#eb6834', '#c9c7c2'
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def log(msg=''):
    print(msg, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding='utf-8-sig')


def read(name, **k):
    return pd.read_csv(os.path.join(PROC, name), encoding='utf-8-sig', **k)


def meta43():
    m = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    z = np.load(os.path.join(D43, 'splits.npz'))
    sp = [(int(r), int(f), np.flatnonzero(~t), np.flatnonzero(t)) for r, f, t in zip(z['repeat'], z['fold'], z['test_mask'])]
    return m, sp, np.load(os.path.join(D43, 'perms.npy')).astype(int)


def off(p, a, b):
    """範囲から外れた日数(早い = 負、遅い = 正、範囲内 = 0)。"""
    return (p - b).days if p > b else (p - a).days if p < a else 0


def soil():
    ts = read('soilmoisture_timeseries_fixed.csv')
    ts = ts[ts.field_id != 515]
    ts['date'] = pd.to_datetime(ts.date)
    return {k: g.set_index('date').VWC for k, g in ts.groupby(['field_id', 'year'])}


# ====================================================================== K1〜K5
def part_check():
    d = read('flowering_dates_v2.csv', keep_default_na=True)
    for c in ['range_start', 'range_end', 'flower_date_obs', 'flower_date_pred_v1', 'flower_date_pred_v2', 'flower_date']:
        d[c] = pd.to_datetime(d[c])
    old, new = read('field_year_labeled.csv'), read('field_year_labeled_v2.csv')
    inlab = set(zip(old.field_id, old.year))
    m, _, _ = meta43()
    s120 = set(zip(m.field_id, m.year))
    d['in_labeled'] = [k in inlab for k in zip(d.field_id, d.year)]
    d['in_120'] = [k in s120 for k in zip(d.field_id, d.year)]
    # K1
    o = d[d.flower_date_obs.notna()].copy()
    kind, first_ok = [], []
    for r in o.itertuples():
        t = '' if pd.isna(r.excel_raw) else bf.nfkc(r.excel_raw)
        if pd.notna(r.range_start) and r.range_start == r.range_end:
            kind.append('日付が一致' if r.range_start == r.flower_date_obs else '日付が不一致')
            first_ok.append(np.nan)
        elif t in ('', '月日'):
            kind.append('Excel に記載なし'), first_ok.append(np.nan)
        else:
            kind.append('文字の記載')
            g = re.match(r'(\d{1,2})[月/](\d{1,2})', t)
            first_ok.append(bool(g) and (int(g[1]), int(g[2])) == (r.flower_date_obs.month, r.flower_date_obs.day))
    o['kind'], o['first_date_equals_db'] = kind, first_ok
    save(o[['field_id', 'year', 'place', 'excel_raw', 'flower_date_obs', 'kind', 'first_date_equals_db', 'in_labeled']], 'check_obs_vs_excel.csv')
    log('\n==== K1: DB の実測と元Excel ====')
    log(o.groupby(['in_labeled', 'year', 'kind']).size().to_string())
    q = o[o.in_labeled]
    n15, nq = int((o.year == 2015).sum()), len(q)
    log(f'  2015年 {n15} 件中一致 {int(((o.year == 2015) & (o.kind == "日付が一致")).sum())}。ラベルの表の {nq} 件: 食い違う日付 '
        f'{int((q.kind == "日付が不一致").sum())} 件、文字の記載 {int((q.kind == "文字の記載").sum())} 件'
        f'(うち文字の最初の月日が DB と同じ {int(q.first_date_equals_db.eq(True).sum())} 件)')
    log(f'  全年での食い違う日付 {int((o.kind == "日付が不一致").sum())} 件。Excel に記載なし: '
        f'{o[o.kind == "Excel に記載なし"][["place", "year"]].values.tolist()}')
    ok1 = n15 == 127 and (o[o.year == 2015].kind == '日付が一致').all() and nq == 240 and not (o.kind == '日付が不一致').any()
    # K2
    p64 = read('flowering_pred_64.csv')
    t = p64[['field_id', 'year']].merge(d, on=['field_id', 'year'], how='left')
    t['main_120'] = t.in_120
    h = t[t.range_start.notna()].copy()
    h['days_off'] = [off(a, b, c) for a, b, c in zip(h.flower_date_pred_v1, h.range_start, h.range_end)]
    h['in_range'] = h.days_off == 0
    save(h[['field_id', 'year', 'place', 'excel_raw', 'range_start', 'range_end', 'flower_date_pred_v1', 'days_off', 'in_range', 'main_120']],
         'check_range_64.csv')
    n_rng = int((h.range_start != h.range_end).sum())
    log('\n==== K2: 記載のある件での更新前の予測 ====')
    log(f'  64件の内訳: 範囲 {n_rng}、日付 {len(h) - n_rng}、記載なし {len(t) - len(h)} {t[t.range_start.isna()].place.tolist()}')
    log(f'  範囲内 {int(h.in_range.sum())} / {len(h)}、主ラベル120件では {int((h.in_range & h.main_120).sum())} / {int(h.main_120.sum())}')
    log(h[~h.in_range][['place', 'year', 'excel_raw', 'flower_date_pred_v1', 'days_off', 'main_120']].to_string(index=False))
    # K3
    k = d[(d.year == 2015) & d.flower_date_obs.isna() & d.range_start.notna() & d.seed_date_raw.notna()].copy()
    k['main_set'] = ~k.place.isin(['O5', 'O6'])
    k['region'] = k.place.str[0]
    for v in ('v1', 'v2'):
        k[f'days_off_{v}'] = [off(a, b, c) for a, b, c in zip(k[f'flower_date_pred_{v}'], k.range_start, k.range_end)]
    save(k[['field_id', 'year', 'place', 'region', 'seed_date_raw', 'excel_raw', 'range_start', 'range_end', 'flower_date_pred_v1',
            'flower_date_pred_v2', 'days_off_v1', 'days_off_v2', 'main_set']], 'check_range_2015.csv')
    k1 = k[k.main_set]
    log('\n==== K3: 2015年の範囲の記載(学習に使っていない) ====')
    for v, nm in (('v1', '更新前の式'), ('v2', '更新後の式')):
        c = k1[f'days_off_{v}']
        log(f'  {nm}: 範囲内 {int((c == 0).sum())} / {len(k1)}(O5・O6 を含めると {int((k[f"days_off_{v}"] == 0).sum())} / {len(k)})、'
            f'外れの日数 {c[c != 0].abs().min()}〜{c.abs().max()}(最大 {k1.loc[c.abs().idxmax(), "place"]})、早い {int((c < 0).sum())}・遅い {int((c > 0).sum())}')
    log(k1.groupby('region').days_off_v1.agg(件数='size', 範囲内=lambda c: int((c == 0).sum()), 最小='min', 最大='max').to_string())
    # K4
    a = old.merge(new[['field_id', 'year', 'flower_date', 'flower_source', 'flower_range_start', 'flower_range_end']], on=['field_id', 'year'],
                  suffixes=('_old', '_new'))
    c = a[a.flower_date_old != a.flower_date_new].merge(d[['field_id', 'year', 'place', 'excel_raw', 'note', 'in_120']], on=['field_id', 'year'])
    c['shift_days'] = (pd.to_datetime(c.flower_date_new) - pd.to_datetime(c.flower_date_old)).dt.days
    c['reason'] = np.where(c.flower_source_new == 'obs_excel', '元Excel に日付がある',
                           np.where(c.note.fillna('') != '', c.note, '予測式の作り直し'))
    save(c[['field_id', 'year', 'place', 'flower_date_old', 'flower_date_new', 'shift_days', 'excel_raw', 'flower_source_new', 'reason', 'in_120']],
         'changed_fields.csv')
    log(f'\n==== K4: 開花日が変わる {len(c)} 件(主ラベル120件では {int(c.in_120.sum())} 件) ====')
    log(c[['place', 'year', 'flower_date_old', 'flower_date_new', 'shift_days', 'excel_raw', 'reason', 'in_120']].to_string(index=False))
    # K5
    ser = soil()
    W, rows = {}, []
    for nm, f in (('更新前', old), ('更新後', new)):
        f = f[f[MAIN].notna()]
        W[nm] = {(r.field_id, r.year) for r in f.itertuples() if (r.field_id, r.year) in ser and
                 ser[(r.field_id, r.year)].reindex(pd.date_range(r.flower_date, periods=60)).notna().all()}
        g = f[[k_ in W[nm] for k_ in zip(f.field_id, f.year)]]
        rows.append({'version': nm, 'n': len(g), 'n_high': int(g[MAIN].sum()), 'n_low': int((g[MAIN] == 0).sum()),
                     **{f'n_{s}': int((g.flower_source == s).sum()) for s in ('obs', 'obs_excel', 'dekad', 'pred')},
                     'n_in': len(W[nm] - W['更新前']), 'n_out': len(W['更新前'] - W[nm]), 'same_as_stage43': W[nm] == s120})
    w = pd.DataFrame(rows)
    save(w, 'window_counts.csv')
    log('\n==== K5: 主ラベルで開花後0〜59日がそろう件数 ====')
    log(w.to_string(index=False))
    ok = {'K1': ok1, '64件の内訳': (n_rng, len(h) - n_rng, len(t) - len(h)) == (53, 1, 10),
          'K2': (h.in_range.sum(), len(h), (h.in_range & h.main_120).sum(), h.main_120.sum()) == (37, 54, 18, 20),
          'K3': ((k1.days_off_v1 == 0).sum(), len(k1), k1.days_off_v1.abs().max()) == (11, 23, 11),
          'K4': len(c) == 18 and set(c[c.in_120].place + '_' + c[c.in_120].year.astype(str)) == {'O8_2016', 'O10_2017'},
          'K5': bool(w.same_as_stage43.all()) and tuple(w.loc[1, ['n_obs', 'n_dekad', 'n_pred']]) == (92, 20, 8)}
    log(f'\n9章の期待値との照合: {ok}')
    fig_ranges(h)
    if not all(ok.values()):
        raise SystemExit('期待値と合わない。先に進まず報告する')


def fig_ranges(h):
    """圃場ごとに、記載の範囲(線)と更新前の予測(点)。年をそろえて月日で並べる。"""
    h = h.sort_values(['year', 'range_start', 'flower_date_pred_v1', 'place']).reset_index(drop=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.6))
    parts = [(h[h.year == 2016], '2016年'), (h[h.year != 2016], '2017・2018年')]
    for ax, (g, nm) in zip(axs, parts):
        g = g.reset_index(drop=True)

        def md(s):
            return pd.to_datetime(s.dt.strftime('2017-%m-%d'))
        a, b, p = md(g.range_start), md(g.range_end), md(g.flower_date_pred_v1)
        half = pd.Timedelta(hours=10)
        ax.hlines(g.index, a - half, b + half, color=C_RNG, lw=6, zorder=1)
        for k, c, mk in ((True, C_IN, 'o'), (False, C_OUT, 'D')):
            s = g.in_range == k
            ax.scatter(p[s], g.index[s], color=c, marker=mk, s=34, zorder=3, edgecolor='white', lw=0.8)
        ax.set_yticks(g.index, [f'{r.place}・{r.year}' + (' *' if r.main_120 else '') for r in g.itertuples()], fontsize=8.5)
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1, 11, 21]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%m/%d'))
        ax.grid(axis='x', color='#e6e4df', lw=0.7)
        ax.set_axisbelow(True)
        for s_ in ('top', 'right', 'left'):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=INK, length=0)
        ax.set_title(f'{nm}({len(g)}件、範囲内 {int(g.in_range.sum())}件)', loc='left', fontsize=11, color=INK)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=C_RNG, lw=6), Line2D([], [], color=C_IN, marker='o', ls=''), Line2D([], [], color=C_OUT, marker='D', ls='')],
               ['元Excel の記載の範囲', '更新前の予測(範囲内)', '更新前の予測(範囲外)'], loc='upper right', ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle('更新前の予測開花日と、元Excel の記載の範囲(* = 主ラベルの120件)', x=0.01, ha='left', fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT, 'fig_pred_vs_range.png'), dpi=150)
    plt.close(fig)


# ====================================================================== 入力
def make_inputs(labeled, m):
    """開花後1〜59日の NP・N・D(段階39・43 と同じ作り方。窓の前3日の土壌水分も使う)。"""
    f = m[['field_id', 'year']].merge(read(labeled)[['field_id', 'year', 'flower_date', 'flower_source']], on=['field_id', 'year'], how='left')
    ser = soil()
    th = np.array([ser[(r.field_id, r.year)].reindex(pd.date_range(pd.Timestamp(r.flower_date) - pd.Timedelta(days=3), periods=63)).values
                   for r in f.itertuples()])
    assert np.isfinite(th[:, 3:]).all()
    comps, _, _ = s29.components(th[:, 3:][:, None, :], th[:, 1:4] - th[:, 0:3], s38.K)
    return {'NP': comps['N_post'][:, 0], 'N': comps['N'][:, 0], 'D': np.diff(th[:, 3:], axis=1)}, f


def ls1(NP):
    return np.array([s55.longstretch(x, x.mean()) for x in NP], float)


def before(k):
    with open(os.path.join(O42, f'partial_{k}_full.pkl'), 'rb') as fh:
        o = pickle.load(fh)['out']
    return o, np.load(os.path.join(O42, f'null_{k}_full.npy'))[:, 1]


def load_all():
    m, sp, Yp = meta43()
    Xo, fo = make_inputs('field_year_labeled.csv', m)
    dif = {k: float(np.abs(Xo[k] - np.load(os.path.join(D43, f'X_{k}.npy'))).max()) for k in Xo}
    log(f'  更新前の入力を作り直した値と stage43 の最大差: {dif}')
    if max(dif.values()) > 0:
        raise SystemExit('更新前の入力が再現しない。止めて報告する')
    Xn, fn = make_inputs('field_year_labeled_v2.csv', m)
    os.makedirs(D58, exist_ok=True)
    for k in Xn:
        np.save(os.path.join(D58, f'X_{k}.npy'), Xn[k])
    mn = m.copy()
    mn['flower_source'], mn['flower_date'] = fn.flower_source, fn.flower_date
    mn.to_csv(os.path.join(D58, 'meta.csv'), index=False, encoding='utf-8-sig')
    ch = np.flatnonzero((Xo['D'] != Xn['D']).any(1))
    log(f'  入力が変わった圃場: {[(int(m.field_id[i]), int(m.year[i])) for i in ch]}')
    s6.N_JOBS = s13.N_JOBS
    s38.NAMES.update({f'{a}_{b}': f'{a}({"更新後" if b == "new" else "更新前"}の開花日)' for a in ('NP', 'N', 'D') for b in ('old', 'new')})
    return m, mn, sp, Yp, Xo, Xn


def part_trial():
    log(f'\n######## 試運転 {datetime.datetime.now():%Y-%m-%d %H:%M}')
    m, mn, sp, Yp, Xo, Xn = load_all()
    tr = os.path.join(OUT, 'trial')
    os.makedirs(tr, exist_ok=True)
    s38.check_splits(m, sp, log, '120件')
    ps = s13.perm_sets(s27.KEY, m, 20)[0].astype(int)
    log(f'  置換ラベルの最初の20回が perms.npy と一致: {np.array_equal(ps, Yp[:20])}')
    assert np.array_equal(ps, Yp[:20])
    for k in ('NP', 'N', 'D'):
        r = s38.run_mr(f'{k}_old', Xo[k][:, None, :], m, sp, [0], 20, log, tr)
        o, _ = before(k)
        ok = np.allclose(r['S'][0], o['S'][0], atol=1e-10)
        log(f'  確認 更新前の {k}(乱数0)の決定スコアが段階42の保存値と一致: {ok}')
        assert ok
    z = np.load(S02)
    v = ls1(Xo['NP'])
    r = s52.single_lr(v, m.y.values, sp, Yp, 20)
    ok = np.array_equal(v, z['v']) and np.allclose(r['auc'], z['auc'][:, :21], equal_nan=True)
    log(f'  確認 更新前の longstretch1 の値と AUC(置換20回まで)が段階55の S02 と一致: {ok}')
    assert ok


# ====================================================================== 本番
def sub_auc(S, y, sp, sel):
    """S (乱数, 繰り返し, 件)。sel の件だけで fold ごとの AUC を出し、両クラスがそろう fold で平均する。"""
    from sklearn.metrics import roc_auc_score
    v, nf = [], 0
    for r, f, tr, te in sp:
        t = te[sel[te]]
        if len(t) and 0 < y[t].sum() < len(t):
            nf += 1
            v.append([roc_auc_score(y[t], s[r, t]) for s in S])
    return float(np.mean(v)), nf


def part_main():
    log(f'\n######## 本番 {datetime.datetime.now():%Y-%m-%d %H:%M}(乱数 {SEEDS}、置換 {P}、ブートストラップ {NB})')
    m, mn, sp, Yp, Xo, Xn = load_all()
    y = m.y.values.astype(int)
    rows, src = [], []
    groups = {'全体': np.ones(120, bool), **{s: (mn.flower_source == s).values for s in ('obs', 'dekad', 'pred')},
              'dekad + pred': mn.flower_source.isin(['dekad', 'pred']).values}
    for k in ('NP', 'N', 'D', 'longstretch1'):
        if k == 'longstretch1':
            z = np.load(S02)
            v = ls1(Xn['NP'])
            assert np.array_equal(ls1(Xo['NP']), z['v'])
            log(f'\n[longstretch1] 値が変わった圃場: ' + str([(int(m.field_id[i]), int(m.year[i]), z['v'][i], v[i]) for i in np.flatnonzero(v != z['v'])]))
            r = s52.single_lr(v, y, sp, Yp, P)
            So, Sn = z['S'][None], r['S'][None]
            ao, an = np.nanmean(z['auc'], 0), np.nanmean(r['auc'], 0)
            res = [(ao[0], ao[1:]), (an[0], an[1:])]
            extra = {'mean_hi_old': z['v'][y == 1].mean(), 'mean_lo_old': z['v'][y == 0].mean(), 'mean_hi_new': v[y == 1].mean(), 'mean_lo_new': v[y == 0].mean()}
        else:
            o, no = before(k)
            r = s38.run_mr(f'{k}_new', Xn[k][:, None, :], m, sp, SEEDS, P, log, OUT)
            nn = np.load(os.path.join(OUT, f'null_{k}_new.npy'))[:, 1]
            So, Sn = o['S'], r['S']
            uo, un = (pd.DataFrame(q['seed']).set_index('seed').all_auc for q in (o, r))
            res = [(uo.mean(), no), (un.mean(), nn)]
            extra = {'seed_min_new': un.min(), 'seed_max_new': un.max(), 'auc_seed012_old': uo[[0, 1, 2]].mean(), 'auc_seed012_new': un[[0, 1, 2]].mean()}
        Cs = {}
        Cs['old'], N0 = s27.pair_sums(So, m, sp)
        Cs['new'], N1 = s27.pair_sums(Sn, m, sp)
        assert np.array_equal(N0, N1)
        bt, _ = s27.boot_diff(Cs, N0, m, NB)
        e = bt.new - bt.old
        row = {'input': k}
        for tag, (a, nl) in zip(('old', 'new'), res):
            assert len(nl) == P
            p = s52.pval(nl, a)
            lo, hi = s52.wilson(p, P)
            row.update({f'auc_{tag}': a, f'q95_{tag}': np.quantile(nl, .95), f'p_{tag}': p, f'wilson_lo_{tag}': lo, f'wilson_hi_{tag}': hi})
        row.update({'diff': row['auc_new'] - row['auc_old'], 'diff_lo': e.quantile(.025), 'diff_hi': e.quantile(.975),
                    'ci_contains_0': e.quantile(.025) <= 0 <= e.quantile(.975), 'p_crosses_005': (row['p_old'] < .05) != (row['p_new'] < .05), **extra})
        rows.append(row)
        for g, sel in groups.items():
            a0, nf = sub_auc(So, y, sp, sel)
            a1, _ = sub_auc(Sn, y, sp, sel)
            src.append({'input': k, 'group': g, 'n': int(sel.sum()), 'n_high': int(y[sel].sum()), 'n_folds_used': nf, 'auc_old': a0, 'auc_new': a1,
                        'diff': a1 - a0})
        assert abs(src[-5]['auc_new'] - row['auc_new']) < 1e-9 and abs(src[-5]['auc_old'] - row['auc_old']) < 1e-9
    R, G = pd.DataFrame(rows), pd.DataFrame(src)
    save(R, 'auc_before_after.csv')
    save(G, 'auc_by_source.csv')
    log('\n==== 更新前後の比較 ====\n' + R.round(4).T.to_string())
    log('\n==== 開花日の出どころ別(記述) ====\n' + G.round(4).to_string(index=False))
    log(f'\n比較の数(この段階で置換した設定){len(R)}、p < 0.05 は {int((R.p_new < .05).sum())} 個。更新前の値は段階42・55の保存済みの結果')
    log(f'終了 {datetime.datetime.now():%Y-%m-%d %H:%M}')


if __name__ == '__main__':
    a_ = argparse.ArgumentParser()
    a_.add_argument('--part', required=True, choices=['check', 'trial', 'main'])
    {'check': part_check, 'trial': part_trial, 'main': part_main}[a_.parse_args().part]()
