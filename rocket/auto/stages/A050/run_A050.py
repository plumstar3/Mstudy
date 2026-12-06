"""
A050(AEXP-050): 灌水なし かつ 品種が集団の中で同じ集団だけでの NP(Q-070、探索(事後)。設定・読み方は計算の前に plan_queue.md に記入)。

段階39 の120件のうち、A049 の品種の部分集合(市町村×年の集団の中で品種が1つ・欠測なし)から
A048 の灌水あり(irrigation が「無し」以外)を除いた件に絞り、
  NP_bhni  段階39 の NP(主)を段階39 と同じ MiniRocket → StandardScaler(with_mean=False) → RidgeClassifierCV
分類器・置換・要約は A049 と同じ関数を使う。分割は make_splits(y, muniCd, 5, 20, 0)、
置換はこの件の中で市町村×年の中の並べ替え default_rng([70, i])。
記述: A049 の74件で学習した NP_bh の OOF スコア(保存値)と、段階39 の120件の NP の OOF スコア(保存値)を、
灌水なしどうし(= この部分集合どうし)のペアに絞った合算 AUC。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A050/run_A050.py --part count   (件数・集団・分割の確認だけ)
  venv_rocket/Scripts/python auto/stages/A050/run_A050.py --part trial   (乱数0・置換20・ブートストラップなし)
  venv_rocket/Scripts/python auto/stages/A050/run_A050.py --part main    (乱数0〜9・置換1000)
出力: rocket/auto/outputs/A050/(試運転は trial/、件数の確認は count/)
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A049'))
import run_A049 as a49  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

a39, s38, s6, s13, s27 = a49.a39, a49.s38, a49.s6, a49.s13, a49.s27
D39 = a49.D39
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A050')
O49 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A049')
NONE = '無し'  # A048 と同じ
EXPECT = {'n': 60}


def load_subset(log):
    meta, keep_bh = a49.load_all(log)
    irr = (meta.irrigation.fillna('NA').astype(str).str.strip() != NONE).values
    keep = keep_bh & ~irr
    ms = meta[keep]
    log(f'  灌水あり {int(irr.sum())} 件、品種の部分集合 {int(keep_bh.sum())} 件、その中の灌水あり {int((keep_bh & irr).sum())} 件')
    cnt = ms.groupby('muniyear').y.agg(['size', 'sum'])
    got = {'n': int(keep.sum())}
    log(f'  灌水なし かつ 品種の部分集合: {got["n"]}件(多収 {int(ms.y.sum())} / 低収 {len(ms) - int(ms.y.sum())})、'
        f'{ms.muniyear.nunique()} 集団・{ms.muniCd.nunique()} 市町村、年 '
        + '・'.join(f'{y} {n}' for y, n in ms.year.value_counts().sort_index().items()))
    log('  集団ごと(件数・多収の数): ' + '、'.join(f'{g} {r["size"]}/{r["sum"]}' for g, r in cnt.iterrows()))
    one = cnt[(cnt['sum'] == 0) | (cnt['sum'] == cnt['size'])]
    log(f'  片方のクラスだけの集団 {len(one)} 個(置換で動かない): ' + '、'.join(one.index))
    if got != EXPECT:
        raise SystemExit('件数が想定と違う。止めて報告する')
    return meta, keep, irr


def describe_saved(log, out_dir, meta, keep, irr, keep_bh):
    """保存済みの OOF スコアを、この部分集合どうしのペアに絞った合算 AUC(記述)。"""
    rows = []
    # 段階39 の120件のモデル
    ref = a39.load_ref(list(range(10)))
    sp120 = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    C, N = s27.pair_sums(ref['S'], meta, sp120)
    my = meta.muniyear.to_numpy(dtype=str)
    same = my[:, None] == my[None, :]
    kk = keep[:, None] & keep[None, :]
    for k, mk in {'120件モデル・この部分集合どうし': kk, '120件モデル・この部分集合どうし・W': kk & same}.items():
        rows.append({'pairs': k, 'pooled_auc': (C * mk).sum() / (N * mk).sum(),
                     'n_scored_pairs_per_seed': (N * mk).sum() / ref['S'].shape[0]})
    # A049 の74件のモデル
    saved = pickle.load(open(os.path.join(O49, 'partial_NP_bh.pkl'), 'rb'))
    assert saved['tag']['n'] == 74 and saved['tag']['P'] == 1000
    m74 = meta[keep_bh].reset_index(drop=True)
    sp74 = make_splits(m74.y.values, m74.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    C, N = s27.pair_sums(saved['out']['S'], m74, sp74)
    ni = ~irr[keep_bh]
    g74 = m74.muniyear.to_numpy(dtype=str)
    same74 = g74[:, None] == g74[None, :]
    nn = ni[:, None] & ni[None, :]
    for k, mk in {'74件モデル・全ペア': np.ones_like(nn), '74件モデル・灌水なしどうし': nn,
                  '74件モデル・灌水ありを含む': ~nn, '74件モデル・灌水なしどうし・W': nn & same74}.items():
        rows.append({'pairs': k, 'pooled_auc': (C * mk).sum() / (N * mk).sum(),
                     'n_scored_pairs_per_seed': (N * mk).sum() / saved['out']['S'].shape[0]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'saved_pairs.csv'), index=False, encoding='utf-8-sig')
    log('\n[記述] 保存済みの OOF スコアのペアの合算 AUC\n' + df.round(4).to_string(index=False))


def part_eval(log, out_dir, seeds, P, count_only=False):
    s6.N_JOBS = s13.N_JOBS
    meta_all, keep, irr = load_subset(log)
    meta = meta_all[keep].reset_index(drop=True)
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '灌水なし かつ 品種の部分集合60件')
    if count_only:
        return
    _, keep_bh = a49.load_all(lambda m: None)
    describe_saved(log, out_dir, meta_all, keep, irr, keep_bh)
    PI = a49.make_perm(meta, P, 70)
    log('  確認2 置換は市町村×年の中だけで並べ替える: True')
    rows = []
    X = np.load(os.path.join(D39, 'NP_X.npy'))[keep]
    log(f'\n[NP_bhni](主、形 {X.shape})')
    res = a39.run_config('NP_bhni', X, meta, sp, seeds, PI, np.ones(len(y)), log, out_dir)
    a49.summarize('NP_bhni', '主', res, meta, sp, P, f'{seeds[0]}-{seeds[-1]}', rows, log)
    pd.DataFrame(res['seed']).to_csv(os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['count', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = OUT_MAIN if args.part == 'main' else os.path.join(OUT_MAIN, args.part)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A050({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-070')
    if args.part == 'count':
        part_eval(log, out_dir, [0], 0, count_only=True)
    elif args.part == 'trial':
        part_eval(log, out_dir, [0], 20)
    else:
        part_eval(log, out_dir, list(range(10)), 1000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
