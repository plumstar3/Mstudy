"""
段階41: 時期の特定を N・D・生の値 R でも行う(EXP-050、D-021)。

段階40(NP)と同じ窓の外/中の消し方を、長さ59(列 c = 開花後 t = c + 1 日目)の
  N = min(Δθ(t), 0)、D = Δθ(t)、R = θ(t)(t = 1〜59、θ(0) は使わない)
に当てはめる。窓は W1 = 1〜14、W2 = 15〜34、W3 = 35〜59。
  N・D: A = 窓の外を0、B = 窓の中を0
  R   : A = 窓より前を θ(a)、後ろを θ(b) で平らに。B = 窓の中を θ(a−1)〜θ(b+1) の直線補間で埋める
        (W1 は θ(15)、W3 は θ(34) で平らに)
主の解析: 3入力 × 7設定を置換200回(判定は補正前の p < 0.05、D-021)。
補助: 幅15日のスライディング窓(段階40と同じ10窓、置換なし)。設定は docs/decisions.md の D-021。
データ・分割・分類器は段階40と同じ。段階40(と段階38・39)の関数を import して使う。

実行:
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage41\\run_stage41.py --part prep    (入力の作成と確認)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage41\\run_stage41.py --part trial   (確認だけ)
  rocket\\venv_rocket\\Scripts\\python rocket\\analysis\\stage41\\run_stage41.py --part main    (本番)
出力: rocket/outputs/stage41/(試運転は outputs/stage41/trial/)、入力は rocket/data/processed/stage41/
"""
import argparse
import os
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(STAGE_DIR))
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage40'))
import run_stage40 as s40  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s39, s6, s13, s29 = s40.s38, s40.s39, s40.s6, s40.s13, s40.s29
WIN, SLIDE, inmask = s40.WIN, s40.SLIDE, s40.inmask
D40, O40 = s40.NEW_DATA, s40.OUT_MAIN
NEW_DATA = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
OUT_MAIN = os.path.join(ROCKET_DIR, 'outputs', 'stage41')
INPUTS = ['N', 'D', 'R']
CFG = ['full'] + [f'A_{w}' for w in WIN] + [f'B_{w}' for w in WIN]
INAME = {'N': '減少方向のみ N = min(Δθ, 0)', 'D': '一階差分 D = Δθ', 'R': '生の値 R = θ'}
NAMES = {}
for k in INPUTS:
    NAMES[f'{k}_full'] = f'{INAME[k]}(窓の操作なし)'
    for w, (a, b) in WIN.items():
        if k == 'R':
            NAMES[f'{k}_A_{w}'] = f'R、{w}(t = {a}〜{b})の外を平らに'
            NAMES[f'{k}_B_{w}'] = f'R、{w}(t = {a}〜{b})の中を直線補間'
        else:
            NAMES[f'{k}_A_{w}'] = f'{k}、{w}(t = {a}〜{b})の外を0'
            NAMES[f'{k}_B_{w}'] = f'{k}、{w}(t = {a}〜{b})の中を0'
s38.NAMES.update(NAMES)
COLI = {'NP': '#52514e', 'N': '#eb6834', 'D': '#2a78d6', 'R': '#3a9a5b'}
INK, MUTED = s6.INK, s6.MUTED
matplotlib.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


# ---------------------------------------------------------------- R の消し方
def r_keep(R, a, b):
    """A: 窓 [a, b] の外を平らにする(前は θ(a)、後ろは θ(b))。R の列 c = t − 1。"""
    X = R.copy()
    X[:, :a - 1] = R[:, [a - 1]]
    X[:, b:] = R[:, [b - 1]]
    return X


def r_drop(R, a, b):
    """B: 窓 [a, b] の中を θ(a−1)〜θ(b+1) の直線補間で埋める。端の窓は反対側の値で平らに。"""
    X = R.copy()
    if a == 1:
        X[:, :b] = R[:, [b]]                  # θ(b+1)
    elif b == R.shape[1]:
        X[:, a - 1:] = R[:, [a - 2]]          # θ(a−1)
    else:
        lo, hi = R[:, [a - 2]], R[:, [b]]     # θ(a−1)、θ(b+1)
        t = np.arange(a, b + 1)[None, :]
        X[:, a - 1:b] = lo + (hi - lo) * (t - (a - 1)) / (b - a + 2)
    return X


def check_r(R, log):
    """消した後の R の一階差分が、消した範囲で0(A)・一定(B)になっているか。"""
    ok_all = True
    for w, (a, b) in WIN.items():
        dA = np.diff(r_keep(R, a, b), axis=1)        # 列 j = Δ(t = j + 2)
        t = np.arange(2, 60)
        zero = (t <= a) | (t > b)
        okA = np.allclose(dA[:, zero], 0, atol=1e-12) and np.allclose(dA[:, ~zero], np.diff(R, axis=1)[:, ~zero])
        XB = r_drop(R, a, b)
        dB = np.diff(XB, axis=1)
        rng_t = (t >= max(a, 2)) & (t <= min(b + 1, 59))
        okB = np.allclose(dB[:, rng_t], dB[:, rng_t][:, [0]], atol=1e-12) and \
            np.allclose(dB[:, ~rng_t], np.diff(R, axis=1)[:, ~rng_t]) and \
            np.allclose(np.delete(XB, np.arange(a - 1, b), axis=1), np.delete(R, np.arange(a - 1, b), axis=1))
        if a == 1 or b == 59:
            okB = okB and np.allclose(dB[:, rng_t], 0, atol=1e-12)
        log(f'  確認 R {w}: A の一階差分が t ≤ {a} と t > {b} で0・それ以外は元と同じ {okA}、'
            f'B の一階差分が t = {max(a, 2)}〜{min(b + 1, 59)} で一定{"(端の窓なので0)" if a == 1 or b == 59 else ""}・窓の外の値は元と同じ {okB}')
        ok_all = ok_all and okA and okB
    assert ok_all


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    TH, meta2 = s38.load_cases()
    th, ok = s38.theta_ext(TH, meta2)
    assert ok
    meta = pd.read_csv(os.path.join(D40, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same = np.array_equal(meta2.field_id.values, meta.field_id.values) and np.array_equal(meta2.year.values, meta.year.values)
    log(f'  確認 件の並びが段階40の meta.csv と同じ: {same}({len(meta)} 件、多収 {int(meta.y.sum())} / 低収 {int((1 - meta.y).sum())})')
    assert same
    D = s29.first_diff(th[:, 3:][:, None, :])[:, 0, :]         # 列 c = Δθ(c + 1)
    R = th[:, 4:].copy()                                       # 列 c = θ(c + 1)、t = 1〜59
    N = np.minimum(D, 0.0)
    assert R.shape == D.shape == (len(meta), 59) and np.isfinite(R).all()
    ok_r = np.allclose(D[:, 1:], np.diff(R, axis=1))
    ok_r0 = np.allclose(D[:, 0], R[:, 0] - th[:, 3])
    log(f'  確認 日数の対応: R の一階差分 = D の列1〜58 {ok_r}、D の列0 = θ(1) − θ(0) {ok_r0}(R は θ(0) を含まない)')
    d40 = np.load(os.path.join(D40, 'D_full_X.npy'))[:, 0, :]
    np40 = np.load(os.path.join(D40, 'NP_full_X.npy'))[:, 0, :]
    ok_d = np.array_equal(D, d40)
    ok_db = all(np.array_equal(D * ~inmask(a, b), np.load(os.path.join(D40, f'DB_{w}_X.npy'))[:, 0, :]) for w, (a, b) in WIN.items())
    ok_n = (N <= 0).all() and np.allclose(N + np.maximum(D, 0), D)
    nz = np40 != 0
    ok_np = np.array_equal(np40[nz], N[nz])
    log(f'  確認 D が段階40の D_full と一致 {ok_d}、D の B が段階40の DB_W1〜W3 と一致 {ok_db}、N = min(D, 0)(N + max(D, 0) = D)'
        f' {ok_n}、段階40の NP の0でない値 = N の同じ位置の値 {ok_np}')
    assert ok_r and ok_r0 and ok_d and ok_db and ok_n and ok_np
    log(f'  N が0でない日の割合 {(N != 0).mean():.3f}、NP が0でない日の割合 {nz.mean():.3f}')
    check_r(R, log)
    os.makedirs(NEW_DATA, exist_ok=True)
    base = {'N': N, 'D': D, 'R': R}
    X = {}
    for k, v in base.items():
        X[f'{k}_full'] = v
        for w, (a, b) in list(WIN.items()) + [(f'S{a}_{b}', (a, b)) for a, b in SLIDE]:
            ka, kb = (f'{k}_A_{w}', f'{k}_B_{w}') if w in WIN else (f'{k}_SA_{a}_{b}', f'{k}_SB_{a}_{b}')
            if k == 'R':
                X[ka], X[kb] = r_keep(v, a, b), r_drop(v, a, b)
            else:
                m = inmask(a, b)
                X[ka], X[kb] = v * m, v * ~m
    for k, v in X.items():
        np.save(os.path.join(NEW_DATA, f'{k}_X.npy'), v[:, None, :])
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    log(f'  入力 {len(X)} 個を保存(主 {len(INPUTS) * len(CFG)} 個、スライディング窓 {len(INPUTS) * len(SLIDE) * 2} 個)')
    rows = []
    for k, v in base.items():
        for w, (a, b) in WIN.items():
            seg = v[:, a - 1:b]
            rows.append({'input': k, 'window': w, 'mean_hi': seg[meta.y.values == 1].mean(), 'mean_lo': seg[meta.y.values == 0].mean(),
                         'sd_all': seg.std(), 'nonzero_frac': (seg != 0).mean()})
    ws = pd.DataFrame(rows)
    ws.to_csv(os.path.join(out_dir, 'window_stats.csv'), index=False, encoding='utf-8-sig')
    log('  [窓ごとの値(多収・低収の平均、全体の SD、0でない日の割合)]\n' + ws.round(4).to_string(index=False))
    plot_r_example(R, meta, out_dir)


def plot_r_example(R, meta, out_dir):
    i = int(np.argmax(R.std(1) * (meta.flower_source == 'obs').values))   # 動きの大きい実測開花日の1件
    t = np.arange(1, 60)
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.4), sharey=True)
    for j, (w, (a, b)) in enumerate(WIN.items()):
        for r, (fn, lab, col) in enumerate([(r_keep, 'A: 窓の外を平らに', '#2a78d6'), (r_drop, 'B: 窓の中を直線補間', '#eb6834')]):
            ax = axs[r, j]
            ax.axvspan(a - 0.5, b + 0.5, color='#d8d6cf', alpha=0.5, lw=0)
            ax.plot(t, R[i], color=MUTED, lw=1.2, label='元の R')
            ax.plot(t, fn(R, a, b)[i], color=col, lw=1.8, label=lab)
            ax.set_title(f'{lab}、{w}(t = {a}〜{b})', loc='left', fontsize=10, color=INK)
            s6.style(ax)
            if j == 0:
                ax.set_ylabel('θ(VWC)')
            if r == 1:
                ax.set_xlabel('開花後の日数 t')
    axs[0, 0].legend(frameon=False, fontsize=8.5)
    axs[1, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f'段階41: 生の値 R の消し方の例(field_id {meta.field_id[i]}・{meta.year[i]}年、灰の帯 = 窓)',
                 fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out_dir, 'fig_r_example.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 評価
def check_d40(res, seeds, log):
    """D_full・D の B の観測 AUC が段階40の保存値(置換なし)と一致するか。"""
    ps = pd.read_csv(os.path.join(O40, 'per_seed.csv'), encoding='utf-8-sig')
    ok_all = True
    for mine, old in [('D_full', 'D_full')] + [(f'D_B_{w}', f'DB_{w}') for w in WIN]:
        o = ps[ps.config == old].set_index('seed').all_auc
        m = pd.DataFrame(res[mine]['seed']).set_index('seed').all_auc
        ok = np.allclose(m.values, o.reindex(m.index).values, rtol=0, atol=1e-12)
        log(f'  確認 {mine} の乱数ごとの全体 AUC が段階40の {old} と一致: {ok}')
        ok_all = ok_all and ok
    assert ok_all


def part_eval(log, out_dir, seeds, P, n_boot, slide):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回、スライディング窓 {len(slide)} 個) ====')
    s6.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    L = lambda k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy'))  # noqa: E731
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '120件')
    t0 = time.time()
    res, rows = {}, []
    res['NP_full'] = s40.load39_np(meta, sp, seeds, np.load(os.path.join(D40, 'NP_full_X.npy')), log)
    rows.append(dict(s40.row_perm('NP_full', res['NP_full'], '段階40の NP', os.path.join(s40.O39, 'null_NP.npy')), input='NP'))
    log('\n[主の解析: 3入力 × 7設定、置換あり]')
    for k in INPUTS:
        for c in CFG:
            nm = f'{k}_{c}'
            res[nm] = s38.run_mr(nm, L(nm), meta, sp, seeds, P, log, out_dir)
            fam = 'full' if c == 'full' else c[0]
            rows.append(dict(s40.row_perm(nm, res[nm], fam, os.path.join(out_dir, f'null_{nm}.npy')), input=k))
            log(f'  [{time.time() - t0:.0f}s]')
    check_d40(res, seeds, log)
    sm = pd.DataFrame(rows)
    # ---- 補助: スライディング窓
    log('\n[補助: スライディング窓(置換なし)]')
    extra = []
    for k in INPUTS:
        for a, b in slide:
            for kind in ['SA', 'SB']:
                nm = f'{k}_{kind}_{a}_{b}'
                res[nm] = s40.eval_noperm(L(nm), meta, sp, seeds)
                r = s40.row_noperm(nm, res[nm], 'スライディング ' + kind[1], len(meta))
                r.update({'input': k, 't_from': a, 't_to': b, 't_center': (a + b) / 2})
                extra.append(r)
                log(f'  {nm}: 全体 AUC {r["auc"]:.3f}(乱数 {r["seed_min"]:.3f}〜{r["seed_max"]:.3f})、alpha 上限 {r["alpha_at_max"]:.2f}')
        log(f'  [{time.time() - t0:.0f}s]')
    # ---- 差
    pairs = []
    for k in INPUTS:
        pairs += [(f'{k}_{c}', f'{k}_full') for c in CFG[1:]]
        pairs += [(f'{k}_A_W2', f'{k}_A_W1'), (f'{k}_A_W3', f'{k}_A_W1'), (f'{k}_A_W3', f'{k}_A_W2')]
    pairs += [('N_full', 'D_full'), ('N_full', 'R_full'), ('D_full', 'R_full')]
    pairs += [(f'{k}_full', 'NP_full') for k in INPUTS]
    pairs += [(f'{k}_{kind}_{a}_{b}', f'{k}_full') for k in INPUTS for a, b in slide for kind in ['SA', 'SB']]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    log(f'  [{time.time() - t0:.0f}s]')
    # ---- 保存
    allsm = pd.concat([sm, pd.DataFrame(extra)], ignore_index=True)
    allsm['name'] = allsm.config.map(lambda c: NAMES.get(c, s40.NAMES.get(c, '')))
    allsm['above_q95'] = allsm.auc > allsm.auc_null_q95
    allsm['p_lt_005'] = allsm.p_auc < 0.05
    cols = ['input', 'family', 'config', 'name', 'n', 'n_seeds', 'n_perm', 'auc', 'seed_min', 'seed_max', 'null_mean',
            'auc_null_q95', 'p_auc', 'p_lt_005', 'above_q95', 'bacc', 'bacc_null_q95', 'p_bacc', 'alpha_at_max',
            't_from', 't_to', 't_center']
    allsm = allsm.reindex(columns=cols + ['null_file'])
    allsm[cols].to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    main_p = allsm[allsm.family.isin(['full', 'A', 'B'])]
    log(f'\n  置換ありで計算した p の数: {len(main_p)}(段階40の NP_full は再利用で数えない)、うち補正前 p < 0.05: '
        f'{int((main_p.p_auc < 0.05).sum())}({", ".join(main_p.config[main_p.p_auc < 0.05])})')
    sc = allsm[allsm.family.astype(str).str.startswith('スライディング')].copy()
    if len(sc):
        dm = dd.set_index('comparison')
        sc['kind'] = sc.config.str.split('_').str[1]
        sc['diff_vs_full'] = [dm.loc[f'{c} − {i}_full', 'point_fold_mean'] for c, i in zip(sc.config, sc.input)]
        sc['diff_q025'] = [dm.loc[f'{c} − {i}_full', 'boot_q025'] for c, i in zip(sc.config, sc.input)]
        sc['diff_q975'] = [dm.loc[f'{c} − {i}_full', 'boot_q975'] for c, i in zip(sc.config, sc.input)]
        sc.drop(columns=['null_file']).to_csv(os.path.join(out_dir, 'sliding_curve.csv'), index=False, encoding='utf-8-sig')
        plot_slide(sc, res, out_dir)
    pd.concat([pd.DataFrame(res[n]['seed']).assign(config=n) for n in res if 'seed' in res[n]]).drop(
        columns=['W', 'B', 'X'], errors='ignore').to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    compare_table(allsm, dd, out_dir, log)
    log('\n[全体 AUC のまとめ(置換あり)]')
    log(main_p[['input', 'config', 'auc', 'seed_min', 'seed_max', 'auc_null_q95', 'p_auc', 'bacc', 'p_bacc',
                'alpha_at_max']].round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.drop(columns=['set']).round(4).to_string(index=False))
    plot_auc(allsm, out_dir)


def compare_table(allsm, dd, out_dir, log):
    """段階40の NP と並べた比較表(入力 × 窓: A の AUC・p、B − full の差と区間)。"""
    s40s = pd.read_csv(os.path.join(O40, 'auc_summary.csv'), encoding='utf-8-sig').set_index('config')
    s40d = pd.read_csv(os.path.join(O40, 'diff_bootstrap.csv'), encoding='utf-8-sig')
    s40d = s40d[s40d.set == '120件'].set_index('comparison')
    sm = allsm.set_index('config')
    dm = dd.set_index('comparison')
    rows = []
    for k in ['NP'] + INPUTS:
        for w in WIN:
            if k == 'NP':
                a, bd = s40s.loc[f'A_{w}'], s40d.loc[f'B_{w} − NP_full']
                full = s40s.loc['NP_full']
                b = s40s.loc[f'B_{w}']
            else:
                a, bd, full, b = sm.loc[f'{k}_A_{w}'], dm.loc[f'{k}_B_{w} − {k}_full'], sm.loc[f'{k}_full'], sm.loc[f'{k}_B_{w}']
            rows.append({'input': k, 'window': w, 'full_auc': full.auc, 'full_p': full.p_auc, 'A_auc': a.auc, 'A_p': a.p_auc,
                         'A_alpha_at_max': a.alpha_at_max, 'B_auc': b.auc, 'B_p': b.p_auc, 'B_minus_full': bd.point_fold_mean,
                         'B_q025': bd.boot_q025, 'B_q975': bd.boot_q975})
    ct = pd.DataFrame(rows)
    ct.to_csv(os.path.join(out_dir, 'compare_table.csv'), index=False, encoding='utf-8-sig')
    log('\n[段階40の NP と並べた比較表]\n' + ct.round(4).to_string(index=False))


def plot_auc(s, out_dir):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, k in zip(axs, INPUTS):
        g = s[(s.input == k) & s.family.isin(['full', 'A', 'B'])].reset_index(drop=True)
        for i, r in g.iterrows():
            nl = np.load(r.null_file)[:, 1]
            vp = ax.violinplot([nl[np.isfinite(nl)]], positions=[i], widths=0.7, showextrema=False)
            for b in vp['bodies']:
                b.set_facecolor('#d8d6cf')
                b.set_alpha(0.8)
            ax.hlines(r.auc_null_q95, i - 0.3, i + 0.3, color=s6.C_RED, lw=2, ls='--')
            col = {'full': '#52514e', 'A': '#2a78d6', 'B': '#eb6834'}[r.family]
            ax.scatter(i, r.auc, s=60, color=col, zorder=3)
            ax.text(i + 0.1, r.auc + 0.012, f'{r.auc:.3f}\np={r.p_auc:.3f}', fontsize=7.5, color=INK)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=':')
        ax.axvline(0.5, color=MUTED, lw=0.6)
        ax.axvline(3.5, color=MUTED, lw=0.6)
        ax.set_xticks(range(len(g)), ['full'] + [f'A_{w}' for w in WIN] + [f'B_{w}' for w in WIN], fontsize=8.5)
        ax.set_title(INAME[k], loc='left', fontsize=10.5, color=INK)
        s6.style(ax)
    axs[0].set_ylim(0.28, 0.82)
    axs[0].set_ylabel('全体 AUC')
    fig.suptitle('段階41: 窓の外/中を消した全体 AUC(120件)。点 = 観測(乱数平均)、灰 = 置換の帰無分布、赤の破線 = 95%点、p は補正前',
                 fontsize=11.5, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, 'fig_auc_null.png'), dpi=150)
    plt.close(fig)


def plot_slide(sc, res, out_dir):
    np40 = pd.read_csv(os.path.join(O40, 'sliding_curve.csv'), encoding='utf-8-sig')
    np40['kind'] = np40.config.str[1]
    np40['input'] = 'NP'
    sc = sc.assign(kind=sc.kind.str[-1])          # 'SA'/'SB' → 'A'/'B'(段階40の表記に合わせる)
    cur = pd.concat([np40[['input', 'kind', 't_center', 'auc', 'diff_vs_full', 'diff_q025', 'diff_q975']],
                     sc[['input', 'kind', 't_center', 'auc', 'diff_vs_full', 'diff_q025', 'diff_q975']]], ignore_index=True)
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.4), sharex=True)
    for j, (kind, lab) in enumerate([('A', 'A: その窓だけ残す'), ('B', 'B: その窓を消す')]):
        for k in ['NP'] + INPUTS:
            g = cur[(cur.input == k) & (cur.kind == kind)].sort_values('t_center')
            if not len(g):
                continue
            full = np.mean([x['all_auc'] for x in res[f'{k}_full']['seed']])
            axs[0, j].plot(g.t_center, g.auc, 'o-', color=COLI[k], label=f'{k}(full {full:.3f})', ms=4)
            axs[0, j].axhline(full, color=COLI[k], lw=0.9, ls='--', alpha=0.7)
            axs[1, j].plot(g.t_center, g.diff_vs_full, 'o-', color=COLI[k], label=k, ms=4)
            axs[1, j].fill_between(g.t_center, g.diff_q025, g.diff_q975, color=COLI[k], alpha=0.10, lw=0)
        axs[0, j].axhline(0.5, color=MUTED, lw=0.8, ls=':')
        axs[1, j].axhline(0, color=MUTED, lw=0.8)
        axs[0, j].set_title(f'{lab}: 全体 AUC(置換なし、記述。破線 = 各入力の full)', loc='left', fontsize=10, color=INK)
        axs[1, j].set_title(f'{lab}: 各入力の full との差(帯 = ブートストラップ95%区間)', loc='left', fontsize=10, color=INK)
        axs[1, j].set_xlabel('窓の中心(開花後の日数、幅15日)')
        for ax in axs[:, j]:
            for a, b in WIN.values():
                ax.axvline(b + 0.5, color=MUTED, lw=0.5, ls=':')
            s6.style(ax)
    axs[0, 0].set_ylabel('全体 AUC')
    axs[1, 0].set_ylabel('full との差')
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('段階41: 幅15日のスライディング窓(NP は段階40、点線 = W1・W2・W3 の境目)', fontsize=12, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out_dir, 'fig_sliding_curve.png'), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', nargs='+', default=['prep'], choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    trial = 'trial' in args.part
    out_dir = os.path.join(OUT_MAIN, 'trial') if trial else OUT_MAIN
    os.makedirs(OUT_MAIN, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    append = 'main' in args.part and 'prep' not in args.part
    logf = open(os.path.join(out_dir, 'run_log.txt'), 'a' if append else 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'段階41({" ".join(args.part)})  並列数 {s13.N_JOBS}  設定は D-021(判定は補正前の p)')
    docs = open(os.path.join(ROCKET_DIR, 'docs', 'experiments.md'), encoding='utf-8').read()
    log(f'確認 EXP-050 が docs/experiments.md に無い: {"## EXP-050" not in docs}')
    if 'prep' in args.part:
        part_prep(log, OUT_MAIN)
    if trial:
        part_eval(log, out_dir, [0, 1], 20, 100, SLIDE[:2])
    if 'main' in args.part:
        part_eval(log, out_dir, list(range(10)), 200, 2000, SLIDE)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
