"""
A106(AEXP-106): NP と降水の2チャンネル(Q-127、計算の前に plan_queue.md に記入)。

段階39 の主の120件(ラベル・分割・置換はそのまま)について、
  NPP2(主)= [NP, c × log1p(APCPRA)] を MiniRocketMultivariate(段階27 の PN と同じ包み)→ Ridge
            c は学習 fold の件だけから SD(NP) / SD(log1p P)(ラベルを使わない)
  PR1(参考)= log1p(APCPRA) だけを段階39 と同じ MiniRocket(単変量)→ Ridge
で評価する。降水は A077 の WX_X.npy のチャンネル0(開花日 + 1〜59日、NP と同じ日)。
比べる相手は段階39 の NP(保存済み)。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A106/run_A106.py --part prep
  venv_rocket/Scripts/python auto/stages/A106/run_A106.py --part trial   (乱数0・置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A106/run_A106.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A106/(試運転は trial/)、入力は rocket/auto/data/A106/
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
A077_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A077')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A106')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A106')
T = 59
MAIN = ['NPP2', 'PR1']
NAMES = {'NPP2': '[NP, c × log1p(降水)] の2チャンネル(MiniRocketMultivariate、c は学習 fold で決める)',
         'PR1': 'log1p(降水)だけ(MiniRocket)',
         'NP': '雨の直後3日の減少(段階39)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)

_orig_ff = s27.fold_features


def scale_c(X, tr):
    """学習 fold の件だけから、降水のチャンネルを NP と同じ SD にそろえる係数(ラベルを使わない)。"""
    sp = X[tr, 1].std()
    return X[tr, 0].std() / sp if sp > 0 else 1.0


def _one_fold_scaled(seed, X, tr, te):
    Xs = X.copy()
    Xs[:, 1] *= scale_c(X, tr)
    return s27._one_fold_mv(seed, Xs, tr, te)


def fold_features_npp(name, seed, X, sp):
    if name == 'NPP2':
        return Parallel(n_jobs=s13.N_JOBS)(delayed(_one_fold_scaled)(seed, X, tr, te) for r, f, tr, te in sp)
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
    m77 = pd.read_csv(os.path.join(A077_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    for c in ('field_id', 'year', 'y'):
        if not np.array_equal(meta[c].values, m77[c].values):
            raise SystemExit('A077 の meta の順が段階39 と違う。止めて報告する')
    WX = np.load(os.path.join(A077_DATA, 'WX_X.npy'))
    assert WX.shape == (120, 3, T) and np.isfinite(WX).all()
    P = WX[:, 0, :]
    log(f'  降水 APCPRA: 範囲 {P.min():.2f}〜{P.max():.2f} mm、負の値 {int((P < 0).sum())}、'
        f'≥ 1 mm の日の割合 {np.mean(P >= 1):.3f}、件ごとの和の中央値 {np.median(P.sum(1)):.1f} mm')
    if (P < 0).any():
        raise SystemExit('降水に負の値がある。止めて報告する')
    LP = np.log1p(P)
    Xnp = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    assert Xnp.shape == (120, T)
    # 記述(ラベルなし): 雨の日(NP の系列の作り方で VWC が上がった日)と降水の対応
    up = np.zeros((120, T), bool)
    log(f'  NP の SD {Xnp.std():.5f}、log1p(P) の SD {LP.std():.4f}、全120件での係数 c {Xnp.std() / LP.std():.5f}(参考。本番は学習 fold で決める)')
    r = np.corrcoef(Xnp.ravel(), LP.ravel())[0, 1]
    log(f'  日ごとの相関 NP と log1p(P) {r:+.3f}(同じ日)、NP(t) と log1p(P(t−1)) '
        f'{np.corrcoef(Xnp[:, 1:].ravel(), LP[:, :-1].ravel())[0, 1]:+.3f}')
    del up
    y = meta.y.values
    desc = pd.DataFrame([{'channel': 'log1p_P', 'mean_hi': LP.mean(1)[y == 1].mean(), 'mean_lo': LP.mean(1)[y == 0].mean(),
                          'sd': LP.std()}, {'channel': 'NP', 'mean_hi': Xnp.mean(1)[y == 1].mean(),
                                            'mean_lo': Xnp.mean(1)[y == 0].mean(), 'sd': Xnp.std()}])
    log('  [チャンネルの記述(件ごとの平均の多収 / 低収の平均は記述)]\n' + desc.round(5).to_string(index=False))
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'NPP2_X.npy'), np.stack([Xnp, LP], axis=1))
    np.save(os.path.join(NEW_DATA, 'PR1_X.npy'), LP[:, None, :])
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
    log('  入力の形: ' + '、'.join(f'{k} {v.shape}' for k, v in X.items()))
    Xnp = np.load(os.path.join(D39, 'NP_X.npy'))
    assert np.array_equal(X['NPP2'][:, 0, :], Xnp[:, 0, :])
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    ref = {'NP': load_saved(os.path.join(O39, 'partial_NP.pkl'), seeds, 120)}
    chk = s6.eval_cached(s6.fold_features('minirocket', 0, Xnp, sp[:10]), y, sp[:10]).auc.values
    ok = np.allclose(chk, ref['NP']['folds'][0].auc.values[:10], rtol=0, atol=1e-12)
    log(f'  確認 NP の乱数0 の先頭10 fold の AUC が保存値と一致: {ok}')
    if not ok:
        raise SystemExit('保存値と一致しない。止めて報告する')
    s27.fold_features = fold_features_npp
    cs = [scale_c(X['NPP2'], tr) for r, f, tr, te in sp]
    log(f'  学習 fold ごとの係数 c: {min(cs):.5f}〜{max(cs):.5f}')
    f0 = fold_features_npp('NPP2', 0, X['NPP2'], sp[:1])[0]
    log(f'  確認 NPP2 の特徴量 fold 0: 学習 {f0[0].shape}・テスト {f0[1].shape}、有限 {np.isfinite(f0[0]).all() and np.isfinite(f0[1]).all()}')

    res = dict(ref)
    nulls = {'NP': os.path.join(O39, 'null_NP.npy')}
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NPP2', 'NP'), ('NPP2', 'PR1'), ('PR1', 'NP')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値。置換回数は n_perm)')
    log(sm.drop(columns=['name', 'null_file']).round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]')
    log(dd.round(4).to_string(index=False))
    rows = []
    for nm in ['NP'] + MAIN:
        r = {x['metric']: x for x in res[nm]['summary']}
        rows.append({'config': nm, **{t: r[t]['mean'] for t in ('W', 'B')},
                     **{f'q95_{t}': r[t].get('null_q95', np.nan) for t in ('W', 'B')},
                     **{f'p_{t}': r[t].get('p', np.nan) for t in ('W', 'B')}})
    wb = pd.DataFrame(rows)
    wb.to_csv(os.path.join(out_dir, 'wb_summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[地域内 W・地域間 B(記述)]\n' + wb.round(4).to_string(index=False))
    from scipy.stats import spearmanr
    S = {nm: res[nm]['S'] for nm in res}
    cors = {}
    for a, b in pairs:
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
    log(f'A106({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-127')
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
