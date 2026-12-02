"""
A014(AEXP-014): NP の時間の並びを消した入力(Q-023)。

NP(雨の直後の減少、段階39 の NP_X.npy)の識別力が、減少の起きた時期・並びを必要とするかを見る。
  NP_sort  各圃場の59個の値を小さい順に並べ替える(時間の順番を消し、値の集まりを残す。主)
  NP_shuf  各圃場の59日を default_rng([15, 行番号]) で無作為に並べ替える(1回だけ、固定。参考)
評価は段階39・A008 と同じ(120件、make_splits(y, muniCd, 5, 20, 0)、MiniRocket 乱数0〜9)。置換は1000回。
基準の NP は段階39 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A014\\run_A014.py --part prep    (入力の作成と確認、数秒)
  venv_rocket\\Scripts\\python auto\\stages\\A014\\run_A014.py --part trial   (乱数2・置換20・ブートストラップ100、確認だけ)
  venv_rocket\\Scripts\\python auto\\stages\\A014\\run_A014.py --part main    (本番)
出力: rocket/auto/outputs/A014/(試運転は trial/)、入力は rocket/auto/data/A014/
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39 = a8.D39
O39 = a8.O39
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A014')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A014')
MAIN = ['NP_sort', 'NP_shuf']
NAMES = {'NP_sort': 'NP を圃場ごとに小さい順に並べ替え(時間の順番なし)',
         'NP_shuf': 'NP の日を圃場ごとに無作為に並べ替え(1回、固定)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    n = len(meta)
    if n != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    assert NP.shape == (120, 59) and np.isfinite(NP).all()
    srt = np.sort(NP, axis=1)
    shf = np.vstack([NP[i, np.random.default_rng([15, i]).permutation(59)] for i in range(n)])
    ok = all(np.array_equal(np.sort(NP[i]), np.sort(v[i])) for v in (srt, shf) for i in range(n))
    log(f'  {n} 件(多収 {int(meta.y.sum())})。並べ替えの後も各圃場の値の集まりが同じ {ok}、'
        f'NP_sort が小さい順 {bool(np.all(np.diff(srt, axis=1) >= 0))}')
    assert ok
    nz = (NP != 0).sum(1)
    log(f'  0でない日の数(圃場ごと): 中央値 {np.median(nz):.0f}、範囲 {nz.min()}〜{nz.max()}、'
        f'多収 {nz[meta.y.values == 1].mean():.2f} / 低収 {nz[meta.y.values == 0].mean():.2f}(記述)')
    os.makedirs(NEW_DATA, exist_ok=True)
    for k, v in {'NP_sort': srt, 'NP_shuf': shf}.items():
        np.save(os.path.join(NEW_DATA, f'{k}_X.npy'), v[:, None, :])
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame({'field_id': meta.field_id, 'year': meta.year, 'y': meta.y, 'n_nonzero': nz,
                  'np_sum': NP.sum(1), 'np_min': NP.min(1)}).to_csv(
        os.path.join(out_dir, 'field_nonzero.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['NP_sort'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = a8.load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm.loc[sm.config == 'NP', 'n_perm'] = 200
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    auc_np = float(sm.loc[sm.config == 'NP', 'auc'].iloc[0])
    sm['frac_of_np_excess'] = (sm.auc - 0.5) / (auc_np - 0.5)
    dd, boot = s39.diffs(res, [('NP', nm) for nm in MAIN] + [('NP_sort', 'NP_shuf')], meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']) for nm in MAIN]).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False,
                                                                       encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値、置換200回)')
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
    log('\n[地域内 W・地域間 B(記述)]')
    log(wb.round(4).to_string(index=False))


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
    log(f'A014({args.part})  並列数 {s13.N_JOBS}')
    if args.part == 'prep':
        part_prep(log, out_dir)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0, 1], 20, 100)
    else:
        part_eval(log, out_dir, list(range(10)), 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
