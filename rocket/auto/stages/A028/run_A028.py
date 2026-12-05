"""
A028(AEXP-028): 雨の直後の夜だけの減少(Q-043、計算の前に plan_queue.md に記入)。

段階39 の主の120件(ラベル・分割・置換はそのまま)について、AEXP-027 で v2 の1時間データから作った
夜の変化 NC・昼の変化 DC(auto/data/A027/NC_raw.npy・DC_raw.npy)を、段階39 の雨の直後の日
(data/processed/stage39/post_days.csv の (i, t))だけに残す:
  NC_Npost = 雨の直後の日だけ min(NC, 0)、ほかは0(主)
  DC_Npost = 雨の直後の日だけ min(DC, 0)、ほかは0(参考)
段階39 と同じ MiniRocket で評価し、基準の NP は段階39 の保存済みの結果を読み込む。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A028/run_A028.py --part prep    (入力の作成と確認)
  venv_rocket/Scripts/python auto/stages/A028/run_A028.py --part trial   (乱数0・置換20・ブートストラップ100、確認だけ)
  venv_rocket/Scripts/python auto/stages/A028/run_A028.py --part main    (乱数0〜9・置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A028/(試運転は trial/)、入力は rocket/auto/data/A028/
"""
import argparse
import os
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
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A008'))
import run_A008 as a8  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s38, s6, s13 = a8.s39, a8.s38, a8.s6, a8.s13
D39, O39 = a8.D39, a8.O39
D27 = os.path.join(ROCKET_DIR, 'auto', 'data', 'A027')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A028')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A028')
MAIN = ['NC_Npost', 'DC_Npost']
T = 59
NAMES = {'NC_Npost': '雨の直後の日の夜の減少 min(NC, 0)(1時間データ)',
         'DC_Npost': '雨の直後の日の昼の減少 min(DC, 0)(1時間データ)',
         'NP': 'N_post(基準、段階39 の保存済み)'}
s38.NAMES.update(NAMES)
s39.NAMES.update(NAMES)


# ---------------------------------------------------------------- 入力
def part_prep(log, out_dir):
    log('\n==== 入力の作成と確認 ====')
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    assert not (meta.field_id == 515).any()
    m27 = pd.read_csv(os.path.join(D27, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    same = np.array_equal(m27.field_id.values, meta.field_id.values) and np.array_equal(m27.year.values, meta.year.values)
    log(f'  確認 A027 の meta の順が段階39 と同じ {same}')
    assert same
    NC = np.load(os.path.join(D27, 'NC_raw.npy'))
    DC = np.load(os.path.join(D27, 'DC_raw.npy'))
    assert NC.shape == (120, T) and DC.shape == (120, T)
    ok27 = np.array_equal(np.load(os.path.join(D27, 'NC_N_X.npy'))[:, 0, :], np.minimum(NC, 0))
    log(f'  確認 A027 の NC_N = min(NC_raw, 0) {ok27}')
    assert ok27
    D = pd.read_csv(os.path.join(D39, 'post_days.csv'), encoding='utf-8-sig')
    post = np.zeros((120, T), bool)
    post[D.i.values, D.t.values - 1] = True
    NP = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :]
    ok_np = bool(np.all(NP[~post] == 0)) and len(D) == int(post.sum())
    rebuilt = np.zeros_like(NP)
    rebuilt[D.i.values, D.t.values - 1] = D.d.values
    ok_np = ok_np and np.allclose(rebuilt, NP, rtol=0, atol=1e-12)
    log(f'  確認 post_days から NP を組み立て直すと段階39 の NP_X.npy と一致し、雨の直後でない日は0 {ok_np}')
    assert ok_np
    NCp = np.where(post, np.minimum(NC, 0), 0.0)
    DCp = np.where(post, np.minimum(DC, 0), 0.0)
    log(f'  雨の直後の日 {int(post.sum())} / {post.size}({post.mean():.3f})、件ごとの日数 {post.sum(1).min()}〜{post.sum(1).max()}'
        f'(中央値 {np.median(post.sum(1)):.0f})、雨の直後の日が0の件 {int((post.sum(1) == 0).sum())}')
    log(f'  雨の直後の日の相関(日ごと): NC と NP {np.corrcoef(NC[post], NP[post])[0, 1]:+.3f}、'
        f'DC と NP {np.corrcoef(DC[post], NP[post])[0, 1]:+.3f}、NC + DC と NP {np.corrcoef((NC + DC)[post], NP[post])[0, 1]:+.3f}')
    log(f'  雨の直後の日の NC の平均 {NC[post].mean():+.5f}(正の日の割合 {np.mean(NC[post] > 0):.3f})、'
        f'DC の平均 {DC[post].mean():+.5f}(正の日の割合 {np.mean(DC[post] > 0):.3f})、NP の平均 {NP[post].mean():+.5f}')
    y = meta.y.values
    desc = []
    for nm, X in [('NC_Npost', NCp), ('DC_Npost', DCp), ('NP', NP)]:
        sm = X.sum(1)
        desc.append({'input': nm, 'frac_nonzero': float(np.mean(X != 0)), 'sum_mean_hi': sm[y == 1].mean(),
                     'sum_mean_lo': sm[y == 0].mean(), 'min': X.min()})
    desc = pd.DataFrame(desc)
    log('  [入力の記述(和の多収 / 低収の平均は記述)]')
    log(desc.round(5).to_string(index=False))
    nz = NP.sum(1) != 0
    log(f'  和の比(件ごとの中央値、NP の和が0でない {int(nz.sum())} 件): 夜 / NP {np.median(NCp.sum(1)[nz] / NP.sum(1)[nz]):.3f}、'
        f'昼 / NP {np.median(DCp.sum(1)[nz] / NP.sum(1)[nz]):.3f}')
    os.makedirs(NEW_DATA, exist_ok=True)
    np.save(os.path.join(NEW_DATA, 'NC_Npost_X.npy'), NCp[:, None, :])
    np.save(os.path.join(NEW_DATA, 'DC_Npost_X.npy'), DCp[:, None, :])
    meta.to_csv(os.path.join(NEW_DATA, 'meta.csv'), index=False, encoding='utf-8-sig')
    desc.to_csv(os.path.join(out_dir, 'input_desc.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 評価
def part_eval(log, out_dir, seeds, P, n_boot):
    log(f'\n==== 評価(乱数 {seeds}、置換 {P} 回、ブートストラップ {n_boot} 回) ====')
    s6.N_JOBS = s13.N_JOBS
    s38.s12.N_JOBS = s13.N_JOBS
    meta = pd.read_csv(os.path.join(NEW_DATA, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    X = {k: np.load(os.path.join(NEW_DATA, f'{k}_X.npy')) for k in MAIN}
    sp = make_splits(meta.y.values, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    s13.prechecks('median', X['NC_Npost'], meta, sp, log)
    res, nulls = {}, {}
    res['NP'] = a8.load_np(seeds, meta, sp, log)
    nulls['NP'] = os.path.join(O39, 'null_NP.npy')
    for nm in MAIN:
        res[nm] = s38.run_mr(nm, X[nm], meta, sp, seeds, P, log, out_dir)
        nulls[nm] = os.path.join(out_dir, f'null_{nm}.npy')
    sm = s39.summarize(res, ['NP'] + MAIN, nulls)
    sm['above_q95'] = sm.auc > sm.auc_null_q95
    pairs = [('NC_Npost', 'NP'), ('NC_Npost', 'DC_Npost'), ('DC_Npost', 'NP')]
    dd, boot = s39.diffs(res, pairs, meta, sp, n_boot, '主 120件')
    sm.to_csv(os.path.join(out_dir, 'auc_summary.csv'), index=False, encoding='utf-8-sig')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    boot.to_csv(os.path.join(out_dir, 'bootstrap_auc.csv'), index=False, encoding='utf-8-sig')
    pd.concat([pd.DataFrame(res[nm]['seed']).assign(config=nm) for nm in MAIN]).to_csv(
        os.path.join(out_dir, 'per_seed.csv'), index=False, encoding='utf-8-sig')
    log('\n[全体 AUC のまとめ](NP は段階39 の保存値)')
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
    log(f'A028({args.part})  並列数 {s13.N_JOBS}  設定は plan_queue.md の Q-043')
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
