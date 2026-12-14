"""
A082(AEXP-082): C_np の CV の AUC が0.5を下回る仕組みの記述(Q-020、A012 の続き、置換なし)。

A012 で、市町村×年の中で中心化した圃場スカラー C_np(NP の平均)の LR は CV の AUC 0.396 で、
特徴量そのものを得点にした学習なしの AUC(0.467)より低かった。1特徴の LR ではテストの順位は係数の符号だけで決まるので、
fold ごとに
  b    学習した係数の符号
  a_tr 学習側の件で特徴量そのものの AUC
  a_te テスト側の件で特徴量そのものの AUC(fold の AUC = b > 0 なら a_te、b < 0 なら 1 − a_te)
  w_tr / w_te 層内(市町村×年、両クラスがある集団)の AUC の件数重み平均
を並べ、「学習側の向きにそろった係数がテスト側の逆向きに当たる」かを記述する。
基準として、同じ分割でラベルを市町村×年の中で並べ替えた20通りでも同じ量を出す(p は出さない)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A082/run_A082.py
出力: rocket/auto/outputs/A082/
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A009'))
import run_A009 as a9  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s6, s5 = a9.s6, a9.s5
A012_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A012')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A082')
FEATS = {'C_np': 'NP_c', 'C_rise': 'rise_ev_c'}
N_SHUF = 20


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def strat_auc(y, s, g):
    num, den = 0.0, 0
    for k in np.unique(g):
        m = g == k
        if 0 < y[m].sum() < m.sum():
            num += m.sum() * roc_auc_score(y[m], s[m])
            den += m.sum()
    return num / den if den else np.nan


def fold_table(x, y, g, muni, sp):
    rows = []
    for r, f, tr, te in sp:
        model = s5.lr().fit(x[tr, None], y[tr])
        coef = model[-1].coef_.ravel()[0]
        dec = model.decision_function(x[te, None])
        rows.append({'repeat': r, 'fold': f, 'coef': coef, 'b': np.sign(coef),
                     'fold_auc': auc(y[te], dec), 'a_tr': auc(y[tr], x[tr]), 'a_te': auc(y[te], x[te]),
                     'w_tr': strat_auc(y[tr], x[tr], g[tr]), 'w_te': strat_auc(y[te], x[te], g[te]),
                     'n_te': len(te), 'test_munis': ' '.join(sorted(set(muni[te])))})
    return pd.DataFrame(rows)


def summarise(t):
    ok = t.fold_auc.notna() & t.a_te.notna()
    t = t[ok]
    return {'fold_auc_mean': t.fold_auc.mean(),
            'i_agree_train': (t.b == np.sign(t.a_tr - .5)).mean(),
            'ii_mismatch_test': (t.b != np.sign(t.a_te - .5)).mean(),
            'iii_spearman_tr_te': stats.spearmanr(t.a_tr - .5, t.a_te - .5)[0],
            'agree_train_w': (t.b == np.sign(t.w_tr - .5)).mean(),
            'mismatch_test_w': (t.b != np.sign(t.w_te - .5)).mean(),
            'spearman_wtr_wte': stats.spearmanr(t.w_tr, t.w_te, nan_policy='omit')[0],
            'a_te_mean': t.a_te.mean(), 'n_folds': len(t)}


def reading(s):
    if s['i_agree_train'] >= .8 and s['ii_mismatch_test'] >= .6 and s['iii_spearman_tr_te'] < 0:
        return 1
    if s['ii_mismatch_test'] <= .5:
        return 2
    return 3


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    meta, f = a9.load_data(log)
    g = meta.muniyear.values
    muni = meta.muniCd.values
    y = meta.y.values
    for c in ['NP', 'rise_ev']:
        f[f'{c}_c'] = f[c] - f[c].groupby(g).transform('mean')
    sp = make_splits(y, muni, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    for r, fo, tr, te in sp:
        assert not set(muni[tr]) & set(muni[te])
    saved = pd.read_csv(os.path.join(A012_OUT, 'auc_summary.csv'), encoding='utf-8-sig')
    rows, tabs = [], {}
    for nm, col in FEATS.items():
        x = f[col].to_numpy(float)
        t = fold_table(x, y, g, muni, sp)
        # 確認1: 1特徴なので fold の AUC は符号と a_te で決まる
        exp = np.where(t.b > 0, t.a_te, 1 - t.a_te)
        assert np.allclose(exp, t.fold_auc, atol=1e-12, equal_nan=True), nm
        # 確認2: A012 の保存値と一致
        v = float(saved.loc[saved.config == nm, 'auc'].iloc[0])
        assert abs(t.fold_auc.mean() - v) < 1e-9, (nm, t.fold_auc.mean(), v)
        log(f'{nm}: fold の AUC の平均 {t.fold_auc.mean():.4f}(A012 の保存値 {v:.4f} と一致)、'
            f'学習なしの全体 AUC {auc(y, x):.4f}、係数が0の fold {int((t.b == 0).sum())}')
        t.to_csv(os.path.join(OUT, f'folds_{nm}.csv'), index=False, encoding='utf-8-sig')
        tabs[nm] = t
        s = summarise(t)
        s.update({'config': nm, 'labels': 'observed', 'reading': reading(s) if nm == 'C_np' else np.nan})
        rows.append(s)
        # 基準: 市町村×年の中でラベルを並べ替えた20通り(p は出さない)
        rng = np.random.default_rng(102)
        for k in range(N_SHUF):
            yp = y.copy()
            for grp in np.unique(g):
                idx = np.where(g == grp)[0]
                yp[idx] = y[rng.permutation(idx)]
            sk = summarise(fold_table(x, yp, g, muni, sp))
            sk.update({'config': nm, 'labels': f'shuffle{k}'})
            rows.append(sk)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    cols = ['fold_auc_mean', 'i_agree_train', 'ii_mismatch_test', 'iii_spearman_tr_te',
            'agree_train_w', 'mismatch_test_w', 'spearman_wtr_wte', 'a_te_mean']
    log('\n[観測]')
    log(sm[sm.labels == 'observed'][['config'] + cols + ['reading']].round(3).to_string(index=False))
    log(f'\n[並べ替え {N_SHUF} 通りの範囲(最小 / 中央値 / 最大)]')
    for nm in FEATS:
        q = sm[(sm.config == nm) & (sm.labels != 'observed')][cols]
        log(f'  {nm}')
        for c in cols:
            log(f'    {c}: {q[c].min():.3f} / {q[c].median():.3f} / {q[c].max():.3f}')
    # 市町村ごと: その市町村の中の AUC(特徴量そのもの)と、テストに入った fold で学習した符号
    log('\n[市町村ごと(C_np)]')
    t = tabs['C_np']
    x = f['NP_c'].to_numpy(float)
    mrows = []
    for m in sorted(set(muni)):
        mm = muni == m
        inf = t[t.test_munis.str.split().apply(lambda L: m in L)]
        mrows.append({'muniCd': m, 'n': int(mm.sum()), 'n_groups': len(set(g[mm])), 'auc_in_muni': auc(y[mm], x[mm]),
                      'w_in_muni': strat_auc(y[mm], x[mm], g[mm]), 'n_test_folds': len(inf),
                      'frac_b_pos': (inf.b > 0).mean()})
    md = pd.DataFrame(mrows)
    md['learned_opposite'] = np.where(md.w_in_muni > .5, 1 - md.frac_b_pos,
                                      np.where(md.w_in_muni < .5, md.frac_b_pos, np.nan))
    md.to_csv(os.path.join(OUT, 'by_muni_C_np.csv'), index=False, encoding='utf-8-sig')
    log(md.round(3).to_string(index=False))
    log(f'\n係数が正の fold の割合(全体): {(t.b > 0).mean():.3f}。係数の中央値 {t.coef.median():+.4f}、'
        f'範囲 {t.coef.min():+.4f}〜{t.coef.max():+.4f}')
    log(f'全体 {time.time() - t0:.0f} 秒。出力: {OUT}')
    logf.close()


if __name__ == '__main__':
    main()
