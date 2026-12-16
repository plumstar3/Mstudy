"""段階50: longstretch1(段階45、Catch22・NP)の可視化(記述のみ、EXP-059、D-030)

置換検定・新しい分類はしない。venv_rocket で実行する(aeon は使わず、段階45の保存値と照合する)。

  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage50\\run_stage50.py

手順
  1. aeon 1.6.0 の SB_BinaryStats_mean_longstretch1 の条件・数え方を run_log に書く
  2. 同じ条件で0/1の系列と最長の区間を自分で作り、全120件で段階45の保存値と一致するか確かめる(一致しなければ図を描かずに止まる)
  3. 圃場ごとの表(field_longstretch.csv)、図1(D-030 の規則で選んだ集団、3枚)、図2(ヒートマップ)、記述の集計(summary.csv)
"""
import os
import sys
import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D38 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage38')
O45 = os.path.join(ROCKET_DIR, 'outputs', 'stage45')
LABELED = os.path.join(ROCKET_DIR, 'data', 'processed', 'field_year_labeled.csv')
OUT = os.path.join(ROCKET_DIR, 'outputs', 'stage50')
AEON_SRC = os.path.join(ROCKET_DIR, 'venv_aeon', 'Lib', 'site-packages', 'aeon', 'transformations', 'collection',
                        'feature_based', '_catch22.py')
J_LS = 7                     # 段階45の F の列7 = SB_BinaryStats_mean_longstretch1
T = 59                       # 開花後1〜59日
WIN = {'W1': (1, 14), 'W2': (15, 34), 'W3': (35, 59)}

matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_HI, C_LO, C_RED = '#2a78d6', '#eb6834', '#e34948'           # 段階43と同じ
C_ZERO, C_ONE, C_LONG, C_EXCL = '#3d3c3a', '#d9d7d1', '#1f8f84', '#ffffff'
C_POST = '#f2dc8f'
CLS = {1: '多収', 0: '低収'}
SRC = {'obs': '実測', 'pred': '予測'}


# ---------------------------------------------------------------- ログ
def make_log():
    os.makedirs(OUT, exist_ok=True)
    fh = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg=''):
        print(msg)
        fh.write(msg + '\n')
        fh.flush()
    return log, fh


# ---------------------------------------------------------------- aeon の数え方の再現
def binary_mean(x):
    """aeon: mean_binary の長さは len(X) − 1(最後の値を使わない)。X[i] − 平均 > 0 なら1。平均は59日全部から。"""
    return (x[:-1] - x.mean() > 0).astype(int)


def aeon_spans(b):
    """aeon の _long_stretch(X_binary, 1) と同じ走査。各区切りでの長さ(stretch)と、その中の1の日の位置を返す。
    走査: i が1でない、または最後の位置のとき stretch = i − last_val、last_val = i(last_val の初期値は0)。"""
    spans, last = [], 0
    for i in range(len(b)):
        if b[i] != 1 or i == len(b) - 1:
            ones = [j for j in range(last, i + 1) if b[j] == 1]
            spans.append({'stretch': i - last, 'ones': ones, 'last': last, 'i': i})
            last = i
    return spans


def longest_plain(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v == 1 else 0
        best = max(best, cur)
    return best


# ---------------------------------------------------------------- 準備
def load(log):
    meta = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    NP = np.load(os.path.join(D43, 'X_NP.npy'))
    R = np.load(os.path.join(D43, 'X_R.npy'))
    D = np.load(os.path.join(D43, 'X_D.npy'))
    assert NP.shape == R.shape == D.shape == (120, T)
    F = np.load(os.path.join(O45, 'runs', 'a_features.npz'))['F']
    names = pd.read_csv(os.path.join(O45, 'catch22_features.csv'), encoding='utf-8-sig')
    assert names.name[J_LS] == 'SB_BinaryStats_mean_longstretch1'
    lab = pd.read_csv(LABELED, encoding='utf-8-sig', dtype={'muniCd': str})
    m = meta.merge(lab[['field_id', 'year', 'muniCd', 'label_muniyear_median', 'flower_source']], on=['field_id', 'year'],
                   how='left', suffixes=('', '_lab'))
    ok_y = (m.label_muniyear_median == m.y).all()
    ok_src = (m.flower_source == m.flower_source_lab).all()
    ok_mu = (m.muniCd == m.muniCd_lab).all()
    log(f'  meta.csv(段階43)と field_year_labeled.csv の照合: ラベル一致 {ok_y}、開花日の出どころ一致 {ok_src}、muniCd 一致 {ok_mu}')
    assert ok_y and ok_src and ok_mu
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})、集団(市町村×年) {meta.muniyear.nunique()}、'
        f'開花日 実測 {int((meta.flower_source == "obs").sum())} / 予測 {int((meta.flower_source == "pred").sum())}')
    # NP の定義の確認: NP = min(D, 0) を「雨の直後3日」の日だけ残したもの
    ev = pd.read_csv(os.path.join(D38, 'rain_events.csv'), encoding='utf-8-sig')
    post = np.zeros((len(meta), T), bool)
    idx = {(r.field_id, r.year): i for i, r in meta.iterrows()}
    n_ev = 0
    for r in ev.itertuples():
        i = idx.get((r.field_id, r.year))
        if i is None:
            continue
        n_ev += 1
        t0 = max(r.t_end + 1, 1)
        for t in range(t0, t0 + r.n_post_days):
            post[i, t - 1] = True
    rain = D > 0
    ok_np = np.array_equal(np.where(post, np.minimum(D, 0.0), 0.0), NP)
    ok_pr = not (post & rain).any()
    log(f'  雨のイベント {n_ev} 個(rain_events.csv、120件分)から雨の直後の日を復元: {int(post.sum())} 日。'
        f'NP = 「雨の直後の日だけ min(Δθ, 0)、ほかは0」と一致 {ok_np}、雨の直後の日に雨の日(Δθ > 0)が無い {ok_pr}')
    assert ok_np and ok_pr
    log(f'  NP が0でない日 {int((NP != 0).sum())} 日、雨の直後でも NP = 0(Δθ = 0)の日 {int((post & (NP == 0)).sum())} 日')
    return meta, NP, R, D, F[:, J_LS], post, rain


def describe_impl(log):
    log('\n==== 手順1: aeon 1.6.0 の実装 ====')
    src = open(AEON_SRC, encoding='utf-8').read().split('\n')
    for key in ['def _SB_BinaryStats_mean_longstretch1', 'def _long_stretch']:
        k = next(n for n, l in enumerate(src) if key in l)
        end = k + (9 if 'mean_longstretch1' in key else 12)
        log(f'  {os.path.relpath(AEON_SRC, ROCKET_DIR)} {k + 1}〜{end} 行:')
        for l in src[k:end]:
            log('    | ' + l)
    k = next(n for n, l in enumerate(src) if 'elif feature == 7 or feature == 22' in l)
    log(f'  引数の平均({k + 1}〜{k + 4} 行): feature 7 には生の系列とその平均を渡す(outlier_norm の z 正規化は feature 13・14 だけ)')
    for l in src[k:k + 4]:
        log('    | ' + l)
    log('  読み取ったこと:')
    log('   - 0/1 の条件: X[i] − 平均 > 0 なら1(平均「より上」。平均と等しい日は0)。平均は生の NP の59日全部の平均で、ほかの前処理は無い')
    log('   - 0/1 の系列の長さは len(X) − 1 = 58(開花後1〜58日)。**59日目は平均の計算には入るが、0/1 には入らない**')
    log('   - 数え方: 先頭から走査し、0の位置(または最後の位置)ごとに「その位置 − 前回の区切りの位置」を長さとし、最大を返す')
    log('     → 内側の1の区間(前後が0)は「1が続く日数 + 1」(閉じる0の日を含む)。先頭から始まる区間・最後まで続く区間は1が続く日数そのもの')
    log('     → 0が2日続くと長さ1になる(1が無くても1)。全部1なら 57(58 − 1)')
    log('     → 同じ長さが複数あるときは最初のもの(stretch > max_stretch で更新するため)')
    log('   - この癖は元の catch22(C 実装)の数え方を写したものと見られる(推測。元の C のコードは確かめていない)')


# ---------------------------------------------------------------- 圃場ごとの表
def field_table(meta, NP, ls_saved, log):
    log('\n==== 手順2: 自分で作った0/1の系列で再現 ====')
    rows, B = [], np.zeros((len(meta), T), int) - 1     # −1 = 0/1 に入らない59日目
    for i, r in meta.iterrows():
        x = NP[i]
        b = binary_mean(x)
        B[i, :T - 1] = b
        sp = aeon_spans(b)
        mx = max(s['stretch'] for s in sp)
        tops = [s for s in sp if s['stretch'] == mx]
        s0 = tops[0]
        ones = s0['ones']
        st, en = (ones[0] + 1, ones[-1] + 1) if ones else (np.nan, np.nan)
        kind = ('先頭から' if (ones and ones[0] == 0) else '') + ('最後まで' if (ones and ones[-1] == T - 2 and b[T - 2] == 1) else '')
        rows.append({'field_id': r.field_id, 'year': r.year, 'muniCd': r.muniCd, 'muniyear': r.muniyear, 'y': int(r.y),
                     'class': CLS[int(r.y)], 'flower_source': r.flower_source, 'NP_mean': x.mean(),
                     'frac_above_mean': b.mean(), 'frac_above_mean_is_zero': (x[:-1][b == 1] == 0).mean(),
                     'longstretch1_aeon': float(ls_saved[i]), 'longstretch1_mine': float(mx),
                     'run_len_ones': len(ones), 'run_start_day': st, 'run_end_day': en,
                     'span_kind': kind if kind else '内側', 'n_tied': len(tops), 'longest_plain_run': longest_plain(b)})
    f = pd.DataFrame(rows)
    ok = np.array_equal(f.longstretch1_mine.values, f.longstretch1_aeon.values)
    nd = int((f.longstretch1_mine != f.longstretch1_aeon).sum())
    log(f'  全120件で aeon の値(段階45の保存値)と一致: {ok}(違う件 {nd})')
    if not ok:
        log('  一致しないので図は描かずに止める(指示書・D-030)')
        print(f[f.longstretch1_mine != f.longstretch1_aeon])
        sys.exit(1)
    d = f.longstretch1_aeon - f.run_len_ones
    log(f'  aeon の値 − 1が続く日数(最大になった区間): 0 が {int((d == 0).sum())} 件、+1 が {int((d == 1).sum())} 件、'
        f'そのほか {int(((d != 0) & (d != 1)).sum())} 件')
    log(f'  最大になった区間の位置: 内側 {int((f.span_kind == "内側").sum())}、先頭から {int((f.span_kind == "先頭から").sum())}、'
        f'最後まで {int((f.span_kind == "最後まで").sum())}、先頭から最後まで {int((f.span_kind == "先頭から最後まで").sum())}')
    log(f'  素直な「1が続く最長の日数」との一致 {int((f.longest_plain_run == f.longstretch1_aeon).sum())} 件。'
        f'Spearman(aeon 対 素直な数え方) {f[["longstretch1_aeon", "longest_plain_run"]].corr("spearman").iloc[0, 1]:.3f}')
    log(f'  同じ長さの最長の区間が複数ある件: {int((f.n_tied > 1).sum())}(最大 {int(f.n_tied.max())} 個。図では最初のものを使う)')
    log(f'  「平均より上」の日の割合: 中央値 {f.frac_above_mean.median():.3f}(範囲 {f.frac_above_mean.min():.3f}〜{f.frac_above_mean.max():.3f})。'
        f'そのうち NP = 0 の日の割合: 中央値 {f.frac_above_mean_is_zero.median():.3f}'
        f'(範囲 {f.frac_above_mean_is_zero.min():.3f}〜{f.frac_above_mean_is_zero.max():.3f})')
    c = (f.run_start_day + f.run_end_day) / 2
    f['run_center'] = c
    f['center_window'] = np.where(c <= 14, 'W1', np.where((c >= 15) & (c <= 34), 'W2', np.where(c >= 35, 'W3', '境目')))
    f['n_group'] = f.groupby('muniyear').field_id.transform('size')
    return f, B


def run_composition(f, D, post, log):
    """最長の1の区間(1が続く日)の中の日の内訳(記述)。
    雨の日 = Δθ > 0、雨の直後 = NP に使った日(雨の直後3日)、乾燥中の減少 = 雨の直後でない日の Δθ < 0(NP では0)、
    変化なし = 雨の直後でない日の Δθ = 0。区間の正味の変化 = 区間の Δθ の和。"""
    log('\n==== 最長の区間の中の日の内訳(記述、手順3の補い) ====')
    log('  図1で、最長の区間に雨の日や、雨から4日以上たった乾燥中の減少(NP では0)が入っていたため、内訳を数える(指示書に無い記述の追加)')
    cols = {'n_rain': [], 'n_post': [], 'n_dry_dec': [], 'n_flat': [], 'run_net_dtheta': [], 'run_dry_dec_sum': [],
            'all_dry_dec': [], 'longest_no_rain': []}
    for i, r in f.iterrows():
        s, e = int(r.run_start_day), int(r.run_end_day)
        d, ps = D[i, s - 1:e], post[i, s - 1:e]
        rain = d > 0
        dry = (~ps) & (~rain) & (d < 0)
        cols['n_rain'].append(int(rain.sum()))
        cols['n_post'].append(int(ps.sum()))
        cols['n_dry_dec'].append(int(dry.sum()))
        cols['n_flat'].append(int(((~ps) & (~rain) & (d == 0)).sum()))
        cols['run_net_dtheta'].append(d.sum())
        cols['run_dry_dec_sum'].append(d[dry].sum())
        cols['all_dry_dec'].append(int(((~post[i]) & (D[i] < 0)).sum()))
        cols['longest_no_rain'].append(longest_plain((D[i] <= 0).astype(int)))
    for k, v in cols.items():
        f[k] = v
    assert (f.n_rain + f.n_post + f.n_dry_dec + f.n_flat == f.run_len_ones).all()
    rows = []
    for y in [1, 0]:
        h = f[f.y == y]
        tot = h.run_len_ones.sum()
        log(f'  {CLS[y]}(n={len(h)}): 1が続く日 計 {tot} 日 = 雨の日 {h.n_rain.sum()}({h.n_rain.sum() / tot:.1%})、'
            f'雨の直後(小さな減少・0) {h.n_post.sum()}({h.n_post.sum() / tot:.1%})、乾燥中の減少 {h.n_dry_dec.sum()}'
            f'({h.n_dry_dec.sum() / tot:.1%})、変化なし {h.n_flat.sum()}({h.n_flat.sum() / tot:.1%})')
        log(f'    区間の正味の変化 Δθ の和: 中央値 {h.run_net_dtheta.median():+.4f}、負の件 {int((h.run_net_dtheta < 0).sum())}/{len(h)}。'
            f'区間に雨の日が無い件 {int((h.n_rain == 0).sum())}、乾燥中の減少が半分以上の件 {int((h.n_dry_dec >= h.run_len_ones / 2).sum())}')
        for k in ['n_rain', 'n_post', 'n_dry_dec', 'n_flat']:
            rows.append({'table': 'run_composition', 'key': CLS[y], 'stat': k, 'value': h[k].sum() / tot})
        rows.append({'table': 'run_composition', 'key': CLS[y], 'stat': 'run_net_dtheta_median', 'value': h.run_net_dtheta.median()})
        rows.append({'table': 'longest_no_rain', 'key': CLS[y], 'stat': 'mean', 'value': h.longest_no_rain.mean()})
    rho = f[['longstretch1_aeon', 'longest_no_rain', 'n_dry_dec', 'all_dry_dec']].corr('spearman')
    w = f.copy()
    for c in ['longstretch1_aeon', 'longest_no_rain', 'all_dry_dec']:
        w[c] = w[c] - w.groupby('muniyear')[c].transform('mean')
    rw = w[['longstretch1_aeon', 'longest_no_rain', 'all_dry_dec']].corr('spearman')
    log(f'  longstretch1 と「雨の日(Δθ > 0)が無い日が続く最長の日数」の Spearman: 全体 {rho.iloc[0, 1]:+.3f}、市町村×年の中で中心化した後 {rw.iloc[0, 1]:+.3f}')
    log(f'  longstretch1 と「59日の中の乾燥中の減少の日数」の Spearman: 全体 {rho.loc["longstretch1_aeon", "all_dry_dec"]:+.3f}、'
        f'中心化した後 {rw.loc["longstretch1_aeon", "all_dry_dec"]:+.3f}')
    log(f'  「雨の日が無い最長の日数」の平均: 多収 {f[f.y == 1].longest_no_rain.mean():.2f}、低収 {f[f.y == 0].longest_no_rain.mean():.2f}(記述)')
    rows += [{'table': 'spearman_longstretch1', 'key': k, 'stat': s, 'value': v} for k, s, v in
             [('longest_no_rain', 'overall', rho.iloc[0, 1]), ('longest_no_rain', 'within', rw.iloc[0, 1]),
              ('all_dry_dec', 'overall', rho.loc['longstretch1_aeon', 'all_dry_dec']),
              ('all_dry_dec', 'within', rw.loc['longstretch1_aeon', 'all_dry_dec'])]]
    return rows


# ---------------------------------------------------------------- D-030 の選び方
def select_groups(f, log):
    log('\n==== 図1の圃場の選び方(D-030) ====')
    g = f.groupby('muniyear').agg(n=('y', 'size'), n_hi=('y', 'sum'), muniCd=('muniCd', 'first'), year=('year', 'first'))
    g['n_lo'] = g.n - g.n_hi
    m = f.groupby(['muniyear', 'y']).longstretch1_aeon.mean().unstack()
    g['mean_hi'], g['mean_lo'] = m[1], m[0]
    g['diff_hi_lo'] = g.mean_hi - g.mean_lo
    g['muni_num'] = g.muniCd.astype(int)
    both = g[(g.n_hi > 0) & (g.n_lo > 0)].sort_values(['n', 'muni_num', 'year'], ascending=[False, True, True])
    log(f'  両クラスがある集団 {len(both)} / {len(g)}')
    log('  件数の上位5つ: ' + '、'.join(f'{k}(n={r.n}、多収 {r.n_hi}・低収 {r.n_lo})' for k, r in both.head(5).iterrows()))
    top = list(both.index[:2])
    if both.n.iloc[1] == both.n.iloc[2]:
        log(f'  2番目と3番目が同数(n={both.n.iloc[1]})なので muniCd・年の昇順で決めた')
    rev = both[both.diff_hi_lo > 0]
    log(f'  向きが逆の集団(多収の平均 > 低収の平均): {len(rev)} 個: ' +
        '、'.join(f'{k}(n={r.n}、差 {r.diff_hi_lo:+.2f})' for k, r in rev.iterrows()))
    chosen = [(k, '件数1位' if j == 0 else '件数2位') for j, k in enumerate(top)]
    if len(rev):
        kr = rev.index[0]
        if kr in top:
            log(f'  向きが逆の最大の集団 {kr} は上位2つと同じなので、図を重ねて作らない')
        else:
            chosen.append((kr, '向きが逆'))
    else:
        log('  向きが逆の集団は無い')
    picks = []
    for k, role in chosen:
        sel = {}
        for y in [1, 0]:
            h = f[(f.muniyear == k) & (f.y == y)].copy()
            med = h.longstretch1_aeon.median()
            h['dist'] = (h.longstretch1_aeon - med).abs()
            h = h.sort_values(['dist', 'field_id'])
            sel[y] = h.index[0]
            log(f'  {k}({role}) {CLS[y]}: 中央値 {med:g}、値 {h.longstretch1_aeon.tolist()} → field_id {h.field_id.iloc[0]}'
                f'(値 {h.longstretch1_aeon.iloc[0]:g}{"、同点あり field_id 昇順" if (h.dist == h.dist.iloc[0]).sum() > 1 else ""})')
        picks.append((k, role, sel))
    return g, both, picks


# ---------------------------------------------------------------- 図1
def band_colors(b_row, s, e):
    cols = []
    for t in range(1, T + 1):
        v = b_row[t - 1]
        if v < 0:
            cols.append(C_EXCL)
        elif v == 1 and s <= t <= e:
            cols.append(C_LONG)
        else:
            cols.append(C_ONE if v == 1 else C_ZERO)
    return cols


def plot_panel(k, role, sel, f, B, NP, R, post, rain):
    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 2.2, 0.9], hspace=0.12, wspace=0.2)
    for c, y in enumerate([1, 0]):
        i = sel[y]
        r = f.loc[i]
        s, e = r.run_start_day, r.run_end_day
        col = C_HI if y == 1 else C_LO
        ax0 = fig.add_subplot(gs[0, c])
        ax1 = fig.add_subplot(gs[1, c], sharex=ax0)
        ax2 = fig.add_subplot(gs[2, c], sharex=ax0)
        days = np.arange(1, T + 1)
        for ax in (ax0, ax1, ax2):
            ax.axvspan(s - 0.5, e + 0.5, color=C_LONG, alpha=0.13, lw=0, zorder=0)
            for b in (14.5, 34.5):
                ax.axvline(b, color=MUTED, lw=0.6, ls=':', zorder=1)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        # 上段: θ
        for t in days[post[i]]:
            ax0.axvspan(t - 0.5, t + 0.5, color=C_POST, alpha=0.55, lw=0, zorder=0.5)
        ax0.plot(days, R[i], color=col, lw=2, zorder=3)
        rd = days[rain[i]]
        ax0.scatter(rd, R[i][rain[i]], marker='v', s=40, color=INK, zorder=4, lw=0)
        ax0.grid(axis='y', color=GRID, lw=0.6)
        ax0.set_ylabel('θ(体積含水率)', fontsize=9)
        yl = ax0.get_ylim()
        for w, (a, b) in WIN.items():
            ax0.text((a + b) / 2, yl[1], w, ha='center', va='bottom', fontsize=8, color=MUTED)
        ax0.set_title(f'{CLS[y]}  field_id {r.field_id}({r.year}年、市町村 {r.muniCd}、開花日 {SRC[r.flower_source]})',
                      loc='left', fontsize=10.5, color=INK, pad=14)
        # 中段: NP
        ax1.bar(days, NP[i], width=0.8, color='#8f8d88', zorder=2)
        ax1.axhline(r.NP_mean, color=C_RED, lw=1.4, ls='--', zorder=3)
        ax1.text(T + 0.6, r.NP_mean, f'平均\n{r.NP_mean:.4f}', fontsize=8, color=INK, va='center', ha='left')
        ax1.axhline(0, color=MUTED, lw=0.6)
        lo = min(NP[sel[1]].min(), NP[sel[0]].min()) * 1.1          # 同じ図の左右で共通
        ax1.set_ylim(lo, -lo * 0.1)
        ax1.grid(axis='y', color=GRID, lw=0.6)
        ax1.set_ylabel('NP(雨の直後の減少)', fontsize=9)
        # 下段: 0/1 の帯
        bc = band_colors(B[i], s, e)
        for t, cc in zip(days, bc):
            ax2.add_patch(Rectangle((t - 0.5, 0), 1, 1, facecolor=cc, edgecolor=MUTED if cc == C_EXCL else 'white', lw=0.8,
                                    hatch='///' if cc == C_EXCL else None))
        ax2.add_patch(Rectangle((s - 0.5, -0.08), e - s + 1, 1.16, fill=False, edgecolor=INK, lw=1.6, zorder=5))
        lab = f'longstretch1 = {r.longstretch1_aeon:g}日'
        if r.longstretch1_aeon != r.run_len_ones:
            lab += f'(1が続く {r.run_len_ones}日 + 閉じる0の日 1日、aeon の数え方)'
        else:
            lab += f'(1が続く {r.run_len_ones}日)'
        ax2.text(1, -0.25, lab, fontsize=9.5, color=INK, va='top', ha='left', transform=ax2.transData)
        ax2.set_ylim(-0.9, 1.15)
        ax2.set_yticks([])
        ax2.spines['left'].set_visible(False)
        ax2.set_xlim(0.3, T + 0.7)
        ax2.set_xticks([1, 7, 14, 21, 28, 35, 42, 49, 56, 59])
        ax2.set_xlabel('開花後の日数', fontsize=9)
        plt.setp(ax0.get_xticklabels(), visible=False)
        plt.setp(ax1.get_xticklabels(), visible=False)
    h = [plt.Line2D([], [], color=INK, marker='v', ls='', ms=6, label='雨の日(Δθ > 0)'),
         Patch(color=C_POST, alpha=0.55, label='雨の直後の日(NP に使った日)'),
         Patch(color=C_LONG, alpha=0.13, label='最長の区間'),
         Patch(color=C_ONE, label='1 = 平均より上(目立った減少が無い日)'),
         Patch(color=C_ZERO, label='0 = 平均以下(目立った減少がある日)'),
         Patch(facecolor=C_LONG, label='最長の1の区間'),
         Patch(facecolor=C_EXCL, edgecolor=MUTED, hatch='///', label='59日目(0/1 に入らない)')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
    g = f[f.muniyear == k]
    fig.suptitle(f'段階50 図1({role}): 集団 {k}(市町村×年、{len(g)} 件: 多収 {int(g.y.sum())}・低収 {int((1 - g.y).sum())})  '
                 f'集団の平均 longstretch1: 多収 {g[g.y == 1].longstretch1_aeon.mean():.1f}日・低収 {g[g.y == 0].longstretch1_aeon.mean():.1f}日',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.9, bottom=0.12)
    p = os.path.join(OUT, f'fig_panel_{k}.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 図2
def plot_heatmap(f, B):
    order = []
    for y in [1, 0]:
        h = f[f.y == y].sort_values(['longstretch1_aeon', 'field_id'], ascending=[False, True])
        order.append(h.index.values)
    M = []
    for idx in order:
        for i in idx:
            r = f.loc[i]
            row = np.where(B[i] < 0, 3, B[i]).astype(int)
            ss, ee = int(r.run_start_day), int(r.run_end_day)
            row[ss - 1:ee] = np.where(row[ss - 1:ee] == 1, 2, row[ss - 1:ee])
            M.append(row)
    M = np.array(M)
    n_hi = len(order[0])
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax.imshow(M, aspect='auto', interpolation='nearest', cmap=ListedColormap([C_ZERO, C_ONE, C_LONG, C_EXCL]),
              vmin=-0.5, vmax=3.5, extent=(0.5, T + 0.5, len(M) - 0.5, -0.5))
    ax.axhline(n_hi - 0.5, color='white', lw=4)
    ax.axhline(n_hi - 0.5, color=INK, lw=1)
    for b in (14.5, 34.5):
        ax.axvline(b, color=C_RED, lw=1.2)
    for w, (a, b) in WIN.items():
        ax.text((a + b) / 2, -1.2, w, ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_yticks([n_hi / 2 - 0.5, n_hi + (len(M) - n_hi) / 2 - 0.5],
                  [f'多収\n{n_hi}件', f'低収\n{len(M) - n_hi}件'], fontsize=10)
    ax.set_xticks([1, 7, 14, 21, 28, 35, 42, 49, 56, 59])
    ax.set_xlabel('開花後の日数(各クラスの中で longstretch1 の長い順)', fontsize=9.5)
    h = [Patch(color=C_ONE, label='1 = 平均より上(目立った減少が無い日)'), Patch(color=C_LONG, label='最長の1の区間'),
         Patch(color=C_ZERO, label='0 = 平均以下(目立った減少がある日)'),
         Patch(facecolor=C_EXCL, edgecolor=MUTED, label='59日目(0/1 に入らない)')]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False, fontsize=8.5)
    ax2 = fig.add_subplot(gs[1])
    rng = np.random.default_rng(0)
    for x, y in enumerate([1, 0]):
        v = f[f.y == y].longstretch1_aeon.values
        col = C_HI if y == 1 else C_LO
        ax2.boxplot(v, positions=[x], widths=0.5, showfliers=False, medianprops={'color': INK, 'lw': 1.6},
                    boxprops={'color': MUTED}, whiskerprops={'color': MUTED}, capprops={'color': MUTED})
        ax2.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=18, color=col, alpha=0.75, lw=0, zorder=3)
        ax2.text(x, v.max() + 1.2, f'平均 {v.mean():.1f}\n中央値 {np.median(v):g}', ha='center', fontsize=8.5, color=INK)
    ax2.set_xticks([0, 1], ['多収', '低収'])
    ax2.set_ylabel('longstretch1(日)', fontsize=9.5)
    ax2.grid(axis='y', color=GRID, lw=0.6)
    for sp in ('top', 'right'):
        ax2.spines[sp].set_visible(False)
    ax2.set_ylim(0, f.longstretch1_aeon.max() + 6)
    fig.suptitle('段階50 図2: NP の0/1(平均より上 = 1)と最長の1の区間(全120件)', x=0.01, ha='left', fontsize=12.5, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.1)
    p = os.path.join(OUT, 'fig_heatmap.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------- 記述の集計
def summaries(f, g, both, log, extra):
    log('\n==== 記述の集計(検定なし) ====')
    rows = []
    ref = pd.read_csv(os.path.join(O45, 'catch22_features.csv'), encoding='utf-8-sig').iloc[J_LS]
    for y in [1, 0]:
        v = f[f.y == y].longstretch1_aeon
        rows += [{'table': 'class', 'key': CLS[y], 'stat': s, 'value': val} for s, val in
                 [('n', len(v)), ('mean', v.mean()), ('median', v.median()), ('min', v.min()), ('max', v.max())]]
        rv = f[f.y == y].run_len_ones
        rows += [{'table': 'class_run_len_ones', 'key': CLS[y], 'stat': s, 'value': val} for s, val in
                 [('mean', rv.mean()), ('median', rv.median()), ('min', rv.min()), ('max', rv.max())]]
        log(f'  {CLS[y]}: 平均 {v.mean():.3f}、中央値 {v.median():g}、範囲 {v.min():g}〜{v.max():g}(n={len(v)})。'
            f'1が続く日数では 平均 {rv.mean():.3f}、中央値 {rv.median():g}')
    ok = np.isclose(f[f.y == 1].longstretch1_aeon.mean(), ref.mean_hi) and np.isclose(f[f.y == 0].longstretch1_aeon.mean(), ref.mean_lo)
    log(f'  段階45の catch22_features.csv の平均(多収 {ref.mean_hi:.3f}・低収 {ref.mean_lo:.3f})と一致: {ok}')
    assert ok
    ct = pd.crosstab(f['class'], f.center_window).reindex(index=['多収', '低収'], columns=['W1', '境目', 'W2', 'W3'], fill_value=0)
    log('  最長の区間(1が続く日)の中心の窓:')
    for c, r in ct.iterrows():
        log(f'    {c}: ' + '、'.join(f'{w} {int(n)}' for w, n in r.items()))
        rows += [{'table': 'center_window', 'key': c, 'stat': w, 'value': int(n)} for w, n in r.items()]
    log(f'  中心の日の平均: 多収 {f[f.y == 1].run_center.mean():.1f}、低収 {f[f.y == 0].run_center.mean():.1f}')
    rows += [{'table': 'run_center_mean', 'key': CLS[y], 'stat': 'mean', 'value': f[f.y == y].run_center.mean()} for y in [1, 0]]
    d = both.diff_hi_lo
    n_same, n_rev, n_eq = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
    log(f'  集団ごとの「多収の平均 − 低収の平均」({len(d)} 集団): 中央値 {d.median():+.2f}、範囲 {d.min():+.2f}〜{d.max():+.2f}、'
        f'四分位 {d.quantile(0.25):+.2f}〜{d.quantile(0.75):+.2f}')
    log(f'    向きが段階45と同じ(多収で短い) {n_same}、逆 {n_rev}、差0 {n_eq}')
    rows += [{'table': 'group_diff', 'key': 'all', 'stat': s, 'value': v} for s, v in
             [('n_groups', len(d)), ('median', d.median()), ('min', d.min()), ('max', d.max()), ('q25', d.quantile(0.25)),
              ('q75', d.quantile(0.75)), ('n_same_dir', n_same), ('n_reverse', n_rev), ('n_equal', n_eq)]]
    for src in ['obs', 'pred']:
        for y in [1, 0]:
            v = f[(f.flower_source == src) & (f.y == y)].longstretch1_aeon
            rows += [{'table': 'flower_source', 'key': f'{SRC[src]}・{CLS[y]}', 'stat': s, 'value': val}
                     for s, val in [('n', len(v)), ('mean', v.mean())]]
        a, b = f[(f.flower_source == src) & (f.y == 1)].longstretch1_aeon, f[(f.flower_source == src) & (f.y == 0)].longstretch1_aeon
        log(f'  開花日 {SRC[src]}: 多収 {a.mean():.2f}(n={len(a)})、低収 {b.mean():.2f}(n={len(b)})、差 {a.mean() - b.mean():+.2f}')
    pd.DataFrame(rows + extra).to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    gg = g.reset_index()[['muniyear', 'muniCd', 'year', 'n', 'n_hi', 'n_lo', 'mean_hi', 'mean_lo', 'diff_hi_lo']]
    gg.to_csv(os.path.join(OUT, 'group_diff.csv'), index=False, encoding='utf-8-sig')


def main():
    log, fh = make_log()
    log(f'段階50: longstretch1(段階45、Catch22・NP)の可視化(記述のみ)  {datetime.datetime.now():%Y-%m-%d %H:%M}')
    log(f'python {sys.version.split()[0]}、numpy {np.__version__}、pandas {pd.__version__}、matplotlib {matplotlib.__version__}')
    log('置換検定・新しい分類はしない。label_muniyear_median_min2 は使わない。図の圃場は D-030 の規則で選ぶ')
    describe_impl(log)
    log('\n==== 準備 ====')
    meta, NP, R, D, ls_saved, post, rain = load(log)
    f, B = field_table(meta, NP, ls_saved, log)
    extra = run_composition(f, D, post, log)
    g, both, picks = select_groups(f, log)
    cols = ['field_id', 'year', 'muniCd', 'muniyear', 'n_group', 'y', 'class', 'flower_source', 'NP_mean', 'longstretch1_aeon',
            'run_len_ones', 'run_start_day', 'run_end_day', 'run_center', 'center_window', 'span_kind', 'n_tied',
            'longest_plain_run', 'frac_above_mean', 'frac_above_mean_is_zero', 'n_rain', 'n_post', 'n_dry_dec', 'n_flat',
            'run_net_dtheta', 'run_dry_dec_sum', 'all_dry_dec', 'longest_no_rain']
    f[cols].to_csv(os.path.join(OUT, 'field_longstretch.csv'), index=False, encoding='utf-8-sig')
    log('\n==== 図 ====')
    for k, role, sel in picks:
        p = plot_panel(k, role, sel, f, B, NP, R, post, rain)
        log(f'  {os.path.relpath(p, ROCKET_DIR)}({role})')
    p = plot_heatmap(f, B)
    log(f'  {os.path.relpath(p, ROCKET_DIR)}')
    summaries(f, g, both, log, extra)
    log(f'\n終了 {datetime.datetime.now():%Y-%m-%d %H:%M}')
    fh.close()


if __name__ == '__main__':
    main()
