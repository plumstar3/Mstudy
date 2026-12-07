"""
A058(AEXP-058): 当たりにくい9集団と18集団の記述(Q-078、設定・読み方は計算の前に plan_queue.md に記入)。
置換なし・1回だけの記述。p は計算しない。

段階39 の120件(27集団)を、A049 と同じ定義で「品種が欠測か2種以上の9集団」と「品種がそろう18集団」に分け、
集団ごとの属性(年・県・件数・品種・灌水・予測開花日・土壌物性の欠測・センサーの水準・NP の中身・収量・地域内 W)を並べる。
要約: 9集団と18集団の中央値、9集団と18集団を見分ける AUC(集団単位)、27集団での W との Spearman 相関。

実行(rocket/ から): venv_rocket/Scripts/python auto/stages/A058/run_A058.py
出力: rocket/auto/outputs/A058/
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A058')
D41 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage41')
HARD9 = {'17210_2016', '20202_2016', '2209_2017', '23212_2017', '23213_2016', '32203_2016', '32203_2017',
         '8201_2016', '8302_2017'}


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')

    meta = pd.read_csv(os.path.join(a39.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(meta) == 120 and int(meta.y.sum()) == 61 and not (meta.field_id == 515).any()
    ok = meta.groupby('muniyear').breed.agg(lambda s: s.notna().all() and s.nunique() == 1)
    hard = set(ok[~ok].index)
    log(f'確認1 9集団の定義(品種が欠測か2種以上)が plan_queue の9集団と一致: {hard == HARD9}({len(hard)}集団)')
    if hard != HARD9:
        raise SystemExit('9集団が想定と違う。止めて報告する')

    # 生の VWC(段階41 の R_full、開花後1〜59日、段階41 の R は θ(0) を含まない)
    m41 = pd.read_csv(os.path.join(D41, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same_order = (m41.field_id.values == meta.field_id.values).all() and (m41.year.values == meta.year.values).all()
    R = np.load(os.path.join(D41, 'R_full_X.npy'))[:, 0, :]
    log(f'確認2 段階41 の meta の順が段階39 と同じ: {same_order}、R の形 {R.shape}、欠け {int(np.isnan(R).sum())}')
    if not same_order or R.shape != (120, 59):
        raise SystemExit('R の順・形が想定と違う。止めて報告する')
    fs = pd.read_csv(os.path.join(a39.D39, 'field_summaries.csv'), encoding='utf-8-sig')
    assert (fs.field_id.values == meta.field_id.values).all()
    pdays = pd.read_csv(os.path.join(a39.D39, 'post_days.csv'), encoding='utf-8-sig')
    n_ev = pdays.groupby('i').ev.nunique().reindex(range(120), fill_value=0).values

    f = meta[['field_id', 'year', 'muniCd', 'muniyear', 'y', 'yield', 'breed', 'irrigation', 'flower_source',
              'bd', 'th30']].copy()
    f['vwc_mean'] = R.mean(1)
    f['NP_mean'] = fs.NP.values
    f['rise_ev'] = fs.rise_ev.values
    f['n_ev'] = n_ev
    f['irr'] = (f.irrigation.fillna('NA').astype(str).str.strip() != '無し').astype(int)
    f['fpred'] = (f.flower_source == 'pred').astype(int)
    f['soil_na'] = (f.bd.isna() | f.th30.isna()).astype(int)
    f['hard9'] = f.muniyear.isin(HARD9).astype(int)
    f.drop(columns=['bd', 'th30']).to_csv(os.path.join(OUT, 'fields.csv'), index=False, encoding='utf-8-sig')

    # 段階39 の NP の OOF スコア(保存値、乱数0〜9)の集団ごとの地域内 W
    ref = a39.load_ref(list(range(10)))
    sp = make_splits(meta.y.values, meta.muniCd.values, a39.s6.N_SPLITS, a39.s6.N_REPEATS, a39.s6.SEED0)
    C, N = a39.s27.pair_sums(ref['S'], meta, sp)
    g = meta.muniyear.to_numpy(dtype=str)

    rows = []
    for k, d in f.groupby('muniyear'):
        idx = np.flatnonzero(g == k)
        hi, lo = d[d.y == 1], d[d.y == 0]
        Ns = N[np.ix_(idx, idx)].sum()
        rows.append({
            'muniyear': k, 'hard9': int(k in HARD9), 'year': int(d.year.iloc[0]), 'pref': d.muniCd.iloc[0][:-3],
            'n': len(d), 'n_high': len(hi), 'n_low': len(lo),
            'n_breeds': d.breed.dropna().nunique(), 'n_breed_na': int(d.breed.isna().sum()),
            'n_irr': int(d.irr.sum()), 'n_fpred': int(d.fpred.sum()), 'n_soil_na': int(d.soil_na.sum()),
            'vwc_level': d.vwc_mean.mean(), 'vwc_sd_within': d.vwc_mean.std(ddof=0),
            'vwc_high_minus_low': hi.vwc_mean.mean() - lo.vwc_mean.mean(),
            'NP_mean': d.NP_mean.mean(), 'rise_ev': d.rise_ev.mean(), 'n_ev': d.n_ev.mean(),
            'NP_sd_within': d.NP_mean.std(ddof=0),
            'yield_mean': d['yield'].mean(), 'yield_cv': d['yield'].std(ddof=0) / d['yield'].mean(),
            'yield_gap_rel': (hi['yield'].median() - lo['yield'].median()) / d['yield'].mean(),
            'W': C[np.ix_(idx, idx)].sum() / Ns if Ns > 0 else np.nan,
            'n_pairs_W': Ns / ref['S'].shape[0] / a39.s6.N_REPEATS})
    G = pd.DataFrame(rows).sort_values(['hard9', 'muniyear'], ascending=[False, True])
    G.to_csv(os.path.join(OUT, 'groups.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    log('\n[集団ごと](n_pairs_W は1回の繰り返しあたりの採点ペアの数の平均)\n' + G.round(3).to_string(index=False))

    # W の再現: 9集団・18集団の地域内の合算
    sameg = g[:, None] == g[None, :]
    h = meta.muniyear.isin(HARD9).values
    for nm, mk in [('9集団', h), ('18集団', ~h)]:
        mm = sameg & mk[:, None] & mk[None, :]
        log(f'確認3 {nm}の地域内 W(合算)= {(C * mm).sum() / (N * mm).sum():.4f}(A049: 9集団 0.471・18集団 0.738)')

    # 要約(p なし)
    vars_ = ['year', 'n', 'n_breeds', 'n_breed_na', 'n_irr', 'n_fpred', 'n_soil_na', 'vwc_level', 'vwc_sd_within',
             'vwc_high_minus_low', 'NP_mean', 'NP_sd_within', 'rise_ev', 'n_ev', 'yield_mean', 'yield_cv',
             'yield_gap_rel']
    # 窓で片方のクラスだけになった集団(1210_2016・32202_2017)は W と多収 − 低収の差が欠ける。欠けた行を除いて要約する
    sm = []
    for v in vars_:
        Gv = G[G[v].notna()]
        a, b = Gv.loc[Gv.hard9 == 1, v], Gv.loc[Gv.hard9 == 0, v]
        Gw = Gv[Gv.W.notna()]
        rho = spearmanr(Gw[v], Gw.W).statistic if Gw[v].nunique() > 1 else np.nan
        auc = roc_auc_score(Gv.hard9, Gv[v]) if Gv[v].nunique() > 1 else np.nan
        sm.append({'var': v, 'n_groups_9': len(a), 'n_groups_18': len(b), 'median_9': a.median(), 'median_18': b.median(),
                   'mean_9': a.mean(), 'mean_18': b.mean(), 'auc_9_vs_18': auc,
                   'spearman_with_W': rho, 'n_groups_W': len(Gw),
                   'large_diff': bool(np.isfinite(auc) and not 0.2 <= auc <= 0.8)})
    S = pd.DataFrame(sm)
    S.to_csv(os.path.join(OUT, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[要約](auc_9_vs_18 > 0.5 は9集団の方が大きい。p は付けない)\n' + S.round(3).to_string(index=False))

    # 補足の数え上げ
    log('\n[補足]')
    for nm, d in [('9集団', G[(G.hard9 == 1) & G.W.notna()]), ('18集団', G[(G.hard9 == 0) & G.W.notna()])]:
        log(f'  {nm}の集団ごとの W(W のある {len(d)} 集団): 中央値 {d.W.median():.3f}・集団を同じ重みにした平均 {d.W.mean():.3f}・'
            f'0.5 未満の集団 {int((d.W < 0.5).sum())}・6圃場以上の集団の W ' + '、'.join(f'{w:.3f}' for w in d.W[d.n >= 6]))
    for nm, d in [('9集団', G[G.hard9 == 1]), ('18集団', G[G.hard9 == 0])]:
        log(f'  {nm}: 年 ' + '、'.join(f'{y} {c}' for y, c in d.year.value_counts().sort_index().items())
            + '、県 ' + '、'.join(f'{p} {c}' for p, c in d.pref.value_counts().items())
            + f'、件数 {int(d.n.sum())}、灌水あり {int(d.n_irr.sum())}、予測開花日 {int(d.n_fpred.sum())}、'
            f'物性の欠測 {int(d.n_soil_na.sum())}')
    shared = set(G[G.hard9 == 1].pref) & set(G[G.hard9 == 0].pref)
    log(f'  9集団と18集団の両方にある県: {sorted(shared)}')
    mu9 = set(G[G.hard9 == 1].muniyear.str.split('_').str[0])
    mu18 = set(G[G.hard9 == 0].muniyear.str.split('_').str[0])
    log(f'  両方にある市町村(別の年): {sorted(mu9 & mu18)}')
    logf.close()


if __name__ == '__main__':
    main()
