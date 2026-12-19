"""
A101(AEXP-101): 1時間値の日周の形を3チャンネルで(Q-112、計算の前に plan_queue.md に記入)。

段階39 の主の120件(ラベル・分割・置換はそのまま)について、v2 の1時間データから開花後 t = 1〜59 日の
  NC_N(t)  = min(夜の変化, 0)(A027 の保存済み NC_raw)
  DC_N(t)  = min(昼の変化, 0)(A027 の保存済み DC_raw)
  AMPd(t)  = 暦日 t の24個の1時間値から、0時と23時を結ぶ直線を引いた残差の max − min(日の中の振れ幅)
を作り、
  DIU3(主)= [NC_N, DC_N, AMPd] を MiniRocketMultivariate(段階27 の PN と同じ包み)→ Ridge
  AMP1(参考)= AMPd だけを段階39 と同じ MiniRocket(単変量)→ Ridge
で評価する。比べる相手は段階39 の NP(保存済み)と A027 の NC_N(保存済み)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A101/run_A101.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A101/run_A101.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A101/run_A101.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A101/(試運転は trial/)、入力は rocket/auto/data/A101/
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

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'analysis', 'stage39'))
import run_stage39 as s39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s38, s6, s13, s27 = s39.s38, s39.s6, s39.s13, s39.s27
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
O39 = os.path.join(ROCKET_DIR, 'outputs', 'stage39')
A027_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A027')
A027_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A027')
HOURLY = os.path.join(ROCKET_DIR, '大豆元データ', 'soilmoisture_hourly_v2.csv')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A101')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A101')
T = 59
MAIN = ['DIU3', 'AMP1']
NAMES = {'DIU3': '[夜の減少, 昼の減少, 日の中の振れ幅] の3チャンネル(MiniRocketMultivariate、1時間データ)',
         'AMP1': '日の中の振れ幅 AMPd だけ(MiniRocket、1時間データ)',
         'NP': '雨の直後3日の減少(段階39)', 'NC_N': '夜の減少(A027)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)

_orig_ff = s27.fold_features


def fold_features_diu(name, seed, X, sp):
    """DIU3 は段階27 の PN と同じ MiniRocketMultivariate(10000)。ほかは元のまま(単変量 MiniRocket)。"""
    if name == 'DIU3':
        return Parallel(n_jobs=s13.N_JOBS)(delayed(s27._one_fold_mv)(seed, X, tr, te) for r, f, tr, te in sp)
    return _orig_ff(name, seed, X, sp)


def load_meta():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    return meta


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = load_meta()
    m27 = pd.read_csv(os.path.join(A027_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ('field_id', 'year', 'y'):
        if not np.array_equal(meta[c].values, m27[c].values):
            raise SystemExit('A027 の meta の順が段階39 と違う。止めて報告する')
    NC = np.load(os.path.join(A027_DATA, 'NC_raw.npy'))
    DC = np.load(os.path.join(A027_DATA, 'DC_raw.npy'))
    assert NC.shape == (120, T) and DC.shape == (120, T)
    ok27 = np.array_equal(np.load(os.path.join(A027_DATA, 'NC_N_X.npy'))[:, 0, :], np.minimum(NC, 0))
    log(f'  A027 の NC_N_X = min(NC_raw, 0): {ok27}')
    assert ok27
    meta['flower_date'] = pd.to_datetime(meta.flower_date)
    hr = pd.read_csv(HOURLY, encoding='utf-8-sig', usecols=['field_id', 'year', 'datetime', 'VWC'])
    keys = set(zip(meta.field_id, meta.year))
    hr = hr[[k in keys for k in zip(hr.field_id, hr.year)]].copy()
    hr['datetime'] = pd.to_datetime(hr.datetime)
    ser = {k: g.set_index('datetime').VWC for k, g in hr.groupby(['field_id', 'year'])}
    miss_case = [k for k in zip(meta.field_id, meta.year) if k not in ser]
    if miss_case:
        raise SystemExit(f'1時間データの無い件がある {miss_case}。止めて報告する')
    AMP = np.zeros((120, T))
    miss = np.zeros((120, T), bool)
    hh = np.arange(24)
    for i, r in meta.iterrows():
        s = ser[(r.field_id, r.year)]
        for t in range(1, T + 1):
            day = r.flower_date + pd.Timedelta(days=t)
            v = s.reindex(day + pd.to_timedelta(hh, unit='h')).values.astype(float)
            if np.isnan(v).any():
                miss[i, t - 1] = True
                continue
            res = v - (v[0] + (v[23] - v[0]) * hh / 23)
            AMP[i, t - 1] = res.max() - res.min()
    per = miss.sum(1)
    log(f'  AMPd の欠けで0にした日: {int(miss.sum())} / {miss.size}({miss.mean():.4%})、件ごとの最大 {per.max()}、'
        f'1日以上ある件 {[(int(meta.field_id[j]), int(meta.year[j]), int(per[j])) for j in np.flatnonzero(per)]}')
    if per.max() >= 6 or miss.mean() > 0.01:
        raise SystemExit('AMPd の欠けが事前の上限を超えた。止めて記録する')
    NC_N, DC_N = np.minimum(NC, 0), np.minimum(DC, 0)
    X3 = np.stack([NC_N, DC_N, AMP], axis=1)
    y = meta.y.values
    Xnp = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    ok = ~miss
    log(f'  AMPd の分布: 中央値 {np.median(AMP[ok]):.4f}、90%点 {np.quantile(AMP[ok], .9):.4f}、最大 {AMP.max():.4f}')
    log(f'  日ごとの相関(欠けの日を除く): AMPd と |NC| {np.corrcoef(AMP[ok], np.abs(NC)[ok])[0, 1]:+.3f}、'
        f'|DC| {np.corrcoef(AMP[ok], np.abs(DC)[ok])[0, 1]:+.3f}、|NP| {np.corrcoef(AMP[ok], np.abs(Xnp)[ok])[0, 1]:+.3f}')
    desc = []
    for nm, X in [('NC_N', NC_N), ('DC_N', DC_N), ('AMPd', AMP)]:
        sm = X.mean(1)
        desc.append({'channel': nm, 'frac_nonzero': float(np.mean(X != 0)), 'mean_hi': sm[y == 1].mean(),
                     'mean_lo': sm[y == 0].mean(), 'min': X.min(), 'max': X.max()})
    desc = pd.DataFrame(desc)
    log('  [チャンネルの記述(件ごとの平均の多収 / 低収の平均は記述)]\n' + desc.round(5).to_string(index=False))
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'DIU3_X.npy'), X3)
    np.save(os.path.join(NEW_DATA, 'AMP1_X.npy'), AMP[:, None, :])
    np.save(os.path.join(NEW_DATA, 'AMP_miss.npy'), miss)
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def load_saved(path, seeds, n):
    with open(path, 'rb') as fh:
        saved = pickle.load(fh)
    assert list(saved['tag']['seeds'])[:len(seeds)] == list(seeds) and saved['tag']['n'] == n
    out = dict(saved['out'])
    out['S'] = out['S'][:len(seeds)]
    out['seed'] = [r for r in out['seed'] if r['seed'] in seeds]
    return out


def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m39 = load_meta()
    for c in ('field_id', 'year', 'y'):
        assert np.array_equal(meta[c].values, m39[c].values)
    y = meta.y.values
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    log(f'  入力の形: ' + '、'.join(f'{k} {v.shape}' for k, v in X.items()))
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    # 確認: 保存済みの NP・NC_N の乱数0 の全体 AUC を計算し直す
    ref = {'NP': load_saved(os.path.join(O39, 'partial_NP.pkl'), seeds, 120),
           'NC_N': load_saved(os.path.join(A027_OUT, 'partial_NC_N.pkl'), seeds, 120)}
    for nm, Xr in (('NP', np.load(os.path.join(D39, 'NP_X.npy'))), ('NC_N', np.load(os.path.join(A027_DATA, 'NC_N_X.npy')))):
        chk = s6.eval_cached(s6.fold_features('minirocket', 0, Xr, sp[:10]), y, sp[:10]).auc.values
        sv = ref[nm]['folds'][0].auc.values[:10]
        ok = np.allclose(chk, sv, rtol=0, atol=1e-12)
        log(f'  確認 {nm} の乱数0 の先頭10 fold の AUC が保存値と一致: {ok}')
        if not ok:
            raise SystemExit('保存値と一致しない。止めて報告する')
    # 確認: DIU3 の特徴量(乱数0、fold 0)の形
    s27.fold_features = fold_features_diu
    f0 = fold_features_diu('DIU3', 0, X['DIU3'], sp[:1])[0]
    log(f'  確認 DIU3 の特徴量 fold 0: 学習 {f0[0].shape}・テスト {f0[1].shape}、有限 {np.isfinite(f0[0]).all() and np.isfinite(f0[1]).all()}')

    res = dict(ref)
    nulls = {'NP': os.path.join(O39, 'null_NP.npy'), 'NC_N': os.path.join(A027_OUT, 'null_NC_N.npy')}
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP', 'NC_N'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('DIU3', 'NP'), ('DIU3', 'NC_N'), ('AMP1', 'NP'), ('DIU3', 'AMP1')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39、NC_N は A027 の保存値。置換回数は n_perm)')
    log(sm.drop(columns=['name', 'null_file']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
    rows = []
    for nm in ['NP', 'NC_N'] + MAIN:
        r = {x['metric']: x for x in res[nm]['summary']}
        rows.append({'config': nm, **{t: r[t]['mean'] for t in ('W', 'B')},
                     **{f'q95_{t}': r[t].get('null_q95', np.nan) for t in ('W', 'B')},
                     **{f'p_{t}': r[t].get('p', np.nan) for t in ('W', 'B')}})
    wb = pd.DataFrame(rows)
    wb.to_csv(os.path.join(out_dir, 'wb_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[地域内 W・地域間 B(記述)]\n' + wb.round(4).to_string(index=False))
    # 記述: OOF スコアの Spearman(乱数・繰り返しの平均)
    from scipy.stats import spearmanr
    S = {nm: res[nm]['S'] for nm in res}
    cors = {}
    for a, b in (('DIU3', 'NP'), ('DIU3', 'NC_N'), ('AMP1', 'NP'), ('DIU3', 'AMP1')):
        cors[f'{a}~{b}'] = np.nanmean([spearmanr(S[a][si, rr], S[b][si, rr])[0]
                                       for si in range(len(seeds)) for rr in range(S[a].shape[1])])
    log('\n[OOF スコアの Spearman(乱数・繰り返しの平均、記述)] ' + '  '.join(f'{k} {v:.3f}' for k, v in cors.items()))
    pd.DataFrame([cors]).to_csv(os.path.join(out_dir, 'score_corr_spearman.csv'), index=False, encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='prep', choices=['prep', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, args.part if args.part == 'trial' else '')
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A101({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-112')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
