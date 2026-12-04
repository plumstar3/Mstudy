"""
A022(AEXP-022): NP を雨のイベントの上昇量で分ける(Q-035)。

NP(雨の直後1〜3日の減少、段階39 の NP_X.npy)は上昇量と強く逆相関し、上昇量を除くと識別力が消えた(段階39・A008)。
除く代わりに、雨のイベントを上昇量で2層に分け、どちらの層の雨の後の減少に識別力があるかを見る。
  NP_big / NP_small    全120件のイベントの上昇量 r の中央値 m で分ける(r ≥ m → big)。主
  NP_bigF / NP_smallF  圃場ごとのイベントの上昇量の中央値で分ける(r ≥ 圃場の中央値 → big)。参考
どちらも2つの和が NP に一致する。ラベルは使わない。
評価は段階39・A014 と同じ(120件、make_splits(y, muniCd, 5, 20, 0)、MiniRocket 乱数0〜9)。置換は1000回。
基準の NP は段階39 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket\\Scripts\\python auto\\stages\\A022\\run_A022.py --part prep    (入力の作成と確認、数秒)
  venv_rocket\\Scripts\\python auto\\stages\\A022\\run_A022.py --part trial   (乱数2・置換20・ブートストラップ100、確認だけ)
  venv_rocket\\Scripts\\python auto\\stages\\A022\\run_A022.py --part main    (本番)
出力: rocket/auto/outputs/A022/(試運転は trial/)、入力は rocket/auto/data/A022/
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39 = a8.D39
O39 = a8.O39
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A022')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A022')
MAIN = ['NP_big', 'NP_small', 'NP_bigF', 'NP_smallF']
NAMES = {'NP_big': 'NP の大きい雨(上昇量 ≥ 全イベントの中央値)の後の日だけ',
         'NP_small': 'NP の小さい雨(上昇量 < 全イベントの中央値)の後の日だけ',
         'NP_bigF': 'NP の大きい雨(上昇量 ≥ 圃場の中央値)の後の日だけ',
         'NP_smallF': 'NP の小さい雨(上昇量 < 圃場の中央値)の後の日だけ'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    D = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    n = len(meta)
    if n != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    rebuilt = np.zeros_like(NP)
    rebuilt[D.i.values, D.t.values - 1] = NP[D.i.values, D.t.values - 1]
    assert np.array_equal(rebuilt, NP), '雨の直後の日以外に0でない値がある'
    D['d'] = NP[D.i.values, D.t.values - 1]
    E = D.groupby('ev').agg(i=('i', 'first'), r=('r', 'first'), n_days=('t', 'size')).reset_index()
    assert (D.groupby('ev').r.nunique() == 1).all() and (D.groupby('ev').i.nunique() == 1).all()
    m = float(E.r.median())
    E['big'] = E.r >= m
    E['fmed'] = E.groupby('i').r.transform('median')
    E['bigF'] = E.r >= E.fmed
    D = D.merge(E[['ev', 'big', 'bigF']], on='ev', how='left')
    Xs = {}
    for nm, col, val in [('NP_big', 'big', True), ('NP_small', 'big', False),
                         ('NP_bigF', 'bigF', True), ('NP_smallF', 'bigF', False)]:
        g = D[D[col] == val]
        X = np.zeros_like(NP)
        X[g.i.values, g.t.values - 1] = g.d.values
        Xs[nm] = X
    ok = np.array_equal(Xs['NP_big'] + Xs['NP_small'], NP) and np.array_equal(Xs['NP_bigF'] + Xs['NP_smallF'], NP)
    log(f'  {n} 件(多収 {int(meta.y.sum())})、イベント {len(E)} 個、雨の直後の日 {len(D)} 日。'
        f'2つの和が NP に一致 {ok}')
    assert ok
    log(f'  全イベントの上昇量の中央値 m = {m:.4f}(範囲 {E.r.min():.4f}〜{E.r.max():.4f})。'
        f'big のイベント {int(E.big.sum())}、small {int((~E.big).sum())}')
    log(f'  圃場ごとの中央値で分けたとき: bigF のイベント {int(E.bigF.sum())}、smallF {int((~E.bigF).sum())}。'
        f'イベントが1つの圃場 {int((E.groupby("i").size() == 1).sum())}')
    y = meta.y.values
    rows = []
    for nm, X in Xs.items():
        nd = (X != 0).sum(1)
        ev_n = D[D[{'NP_big': 'big', 'NP_small': 'big', 'NP_bigF': 'bigF', 'NP_smallF': 'bigF'}[nm]]
                 == (nm in ('NP_big', 'NP_bigF'))].groupby('i').ev.nunique().reindex(range(n), fill_value=0).values
        sm = X.sum(1)
        rows.append({'config': nm, 'frac_nonzero_cells': float(np.mean(X != 0)), 'n_fields_all_zero': int((nd == 0).sum()),
                     'days_hi': nd[y == 1].mean(), 'days_lo': nd[y == 0].mean(),
                     'events_hi': ev_n[y == 1].mean(), 'events_lo': ev_n[y == 0].mean(),
                     'sum_hi': sm[y == 1].mean(), 'sum_lo': sm[y == 0].mean(),
                     'days_mw_p': stats.mannwhitneyu(nd[y == 1], nd[y == 0]).pvalue})
    desc = pd.DataFrame(rows)
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')
    log('  [入力ごとの記述(0でない日の数・イベント数・和の多収 / 低収の平均。Mann–Whitney の p は記述)]')
    log(desc.round(4).to_string(index=False))
    # 圃場ごとの big の日の割合と上昇量の平均(全体の中央値の分け方が圃場の反応の大きさを含むか)
    rise_f = E.groupby('i').r.mean().reindex(range(n)).values
    frac_big = (Xs['NP_big'] != 0).sum(1) / np.maximum((NP != 0).sum(1), 1)
    log(f'  圃場ごとの big の日の割合と、イベントの上昇量の平均の Spearman {stats.spearmanr(frac_big, rise_f)[0]:+.3f}'
        f'(全体の中央値で分けると、反応の大きい圃場ほど big が多い)')
    os.makedirs(NEW_DATA, exist_ok=True)
    for k, v in Xs.items():
        np.save(os.path.join(NEW_DATA, f'{k}_X.npy'), v[:, None, :])
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    E.to_csv(os.path.join(out_dir, 'events.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame({'field_id': meta.field_id, 'year': meta.year, 'y': y, 'rise_mean': rise_f, 'frac_big_days': frac_big,
                  **{f'days_{k}': (v != 0).sum(1) for k, v in Xs.items()}}).to_csv(
        os.path.join(out_dir, 'field_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['NP_big'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = a8.load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm.loc[sm.config == 'NP', 'n_perm'] = 200
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NP', nm) for nm in MAIN] + [('NP_big', 'NP_small'), ('NP_bigF', 'NP_smallF')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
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
    log(f'A022({args.part})  並列数 {s13.N_JOBS}')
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
