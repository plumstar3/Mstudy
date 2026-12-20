"""
A125(AEXP-125): 件数(市町村の数)を増やしたときに、NP との差を 80% の検出力で見分けられる大きさの見積もり
(Q-146、事前に決定、計算の前に plan_queue.md に記入)。新しい学習・新しい置換の p は無い。

  スコア      段階39 の NP(乱数0〜9、分割 seed0)と、同じ分割の保存スコア
              NP_aug(A092)・MT_NP(A093)・MIL_GB(A108)・TDA_NP(A110)・MIL_GBC(A120)
  差          ペア合算の差(段階27 の pair_sums、段階14 の重み)
  ブートストラップ 市町村単位。引く市町村の数 m = round(k × G)、k = 1, 1.5, 2, 3, 4。各 2000 回、default_rng(0)
  出力値      SE(k) = 差の SD、95%区間の半幅、Δ50 = 1.96 SE、Δ80 = 2.80 SE、外挿 k(Δ80 = 0.03・0.05)
  確認 (a)    k = 1 の区間が各段階の diff_bootstrap.csv と一致(1e-9)

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A125/run_A125.py --part trial   (ブートストラップ 200)
  venv_rocket/Scripts/python auto/stages/A125/run_A125.py --part main    (ブートストラップ 2000)
出力: rocket/auto/outputs/A125/(試運転は trial/)
"""
import sys
sys.dont_write_bytecode = True  # ユーザーの段階を import しても __pycache__ を作らない(AEXP-124 の決まり)

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
import run_A039 as a39  # noqa: E402
from src.evaluation import make_splits  # noqa: E402

s39, s6, s27 = a39.s39, a39.s6, a39.s27
AUTO_OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs')
OUT_MAIN = os.path.join(AUTO_OUT, 'A125')
# 名前 → (スコアのファイル, 比較の元の diff_bootstrap.csv, その中の comparison の名前)
OTHERS = {
    'NP_aug': ('A092/scores_NP_aug.npy', 'A092/diff_bootstrap.csv', 'NP_aug − NP'),
    'MT_NP': ('A093/scores_MT_NP.npy', 'A093/diff_bootstrap.csv', 'MT_NP − NP'),
    'MIL_GB': ('A108/scores_MIL_GB.npy', 'A108/diff_bootstrap.csv', 'MIL_GB − NP'),
    'TDA_NP': ('A110/scores_TDA_NP.npy', 'A110/diff_bootstrap.csv', 'TDA_NP − NP'),
    'MIL_GBC': ('A120/scores_MIL_GBC.npy', 'A120/diff_bootstrap.csv', 'MIL_GBC − NP'),
}
DIVERSE = ['MT_NP', 'MIL_GB', 'TDA_NP', 'MIL_GBC']  # 判定に使う系統の違う4組
KS = [1.0, 1.5, 2.0, 3.0, 4.0]
Z50, Z80 = 1.959964, 1.959964 + 0.841621


def boot_diff_m(Cs, N, meta, n_boot, m):
    """段階27 の boot_diff と同じ重み付けで、引く市町村の数だけ m にしたもの(m = G なら同じ乱数列で同じ結果)"""
    cd = meta.muniCd.to_numpy(dtype=str)
    units, cidx = np.unique(cd, return_inverse=True)
    same = cd[:, None] == cd[None, :]
    rng = np.random.default_rng(0)
    Nw, Nb = (N * same).sum(axis=1), N * ~same
    pre = {k: ((C * same).sum(axis=1), C * ~same) for k, C in Cs.items()}
    out = {k: np.empty(n_boot) for k in Cs}
    for b in range(n_boot):
        kk = np.bincount(rng.integers(0, len(units), m), minlength=len(units))
        w = kk[cidx].astype(float)
        nn = w @ Nw + w @ Nb @ w
        for k, (cw, cb) in pre.items():
            out[k][b] = (w @ cw + w @ cb @ w) / nn
    return pd.DataFrame(out)


def run(log, out_dir, n_boot):
    meta = pd.read_csv(os.path.join(a39.D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    G = meta.muniCd.nunique()
    log(f'  件数 {len(meta)}(多収 {int(meta.y.sum())})・{meta.muniyear.nunique()} 集団・{G} 市町村')
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)

    ref = a39.load_ref(list(range(10)))
    S = {'NP': ref['S']}
    for nm, (f, _, _) in OTHERS.items():
        S[nm] = np.load(os.path.join(AUTO_OUT, f))
    nmax = max(v.shape[0] for v in S.values())
    for nm, v in S.items():
        ok = v.ndim == 3 and v.shape[1:] == (20, 120) and not np.isnan(v).any() and nmax % v.shape[0] == 0
        log(f'  確認 (b) {nm}: 形 {v.shape}、NaN なし・形が正しい {ok}')
        if not ok:
            raise SystemExit('保存スコアの形が想定と違う。止めて報告する')
        S[nm] = np.repeat(v, nmax // v.shape[0], axis=0)

    Cs, N0 = {}, None
    for nm, v in S.items():
        C, Nn = s27.pair_sums(v, meta, sp)
        N0 = Nn if N0 is None else N0
        assert np.array_equal(Nn, N0)
        Cs[nm] = C
    pooled = {nm: C.sum() / N0.sum() for nm, C in Cs.items()}
    log('  ペア合算の AUC: ' + '、'.join(f'{k} {v:.4f}' for k, v in pooled.items()))

    rows = []
    for k in KS:
        m = int(round(k * G))
        t0 = time.time()
        boot = boot_diff_m(Cs, N0, meta, n_boot, m)
        for nm in OTHERS:
            d = boot[nm] - boot['NP']
            se = float(d.std(ddof=1))
            q025, q975 = float(d.quantile(.025)), float(d.quantile(.975))
            rows.append({'k': k, 'm_muni': m, 'n_cases_equiv': int(round(120 * k)), 'comparison': f'{nm} − NP',
                         'point_pooled': pooled[nm] - pooled['NP'], 'boot_mean': float(d.mean()), 'se': se,
                         'q025': q025, 'q975': q975, 'half_width': (q975 - q025) / 2,
                         'delta50': Z50 * se, 'delta80': Z80 * se, 'n_boot': n_boot})
        log(f'  k = {k}(m = {m})  {time.time() - t0:.0f} 秒')
    res = pd.DataFrame(rows)

    # 確認 (a): k = 1 の区間が保存値と一致(本番の 2000 回のときだけ)
    if n_boot == 2000:
        bad = 0
        for nm, (_, fdiff, comp) in OTHERS.items():
            sv = pd.read_csv(os.path.join(AUTO_OUT, fdiff), encoding='utf-8-sig')
            sv = sv[sv.comparison == comp].iloc[0]
            r = res[(res.k == 1.0) & (res.comparison == f'{nm} − NP')].iloc[0]
            ok = abs(r.q025 - sv.boot_q025) < 1e-9 and abs(r.q975 - sv.boot_q975) < 1e-9 \
                and abs(r.point_pooled - sv.point_pooled_pairs) < 1e-9
            bad += not ok
            log(f'  確認 (a) {comp}: 区間 [{r.q025:.6f}, {r.q975:.6f}] 保存 [{sv.boot_q025:.6f}, {sv.boot_q975:.6f}]、'
                f'点 {r.point_pooled:.6f} 保存 {sv.point_pooled_pairs:.6f}、一致 {ok}')
        if bad:
            raise SystemExit('k = 1 が保存値と一致しない。止めて報告する')

    # 外挿: SE(k) ≈ SE(1)/√k
    se1 = res[res.k == 1.0].set_index('comparison').se
    res['se_sqrtk'] = res.se * np.sqrt(res.k)
    ext = pd.DataFrame({'comparison': se1.index, 'se_k1': se1.values,
                        'k_needed_delta80_0.05': (Z80 * se1.values / 0.05) ** 2,
                        'k_needed_delta80_0.03': (Z80 * se1.values / 0.03) ** 2})
    ext['n_cases_delta80_0.05'] = (120 * ext['k_needed_delta80_0.05']).round().astype(int)
    ext['n_cases_delta80_0.03'] = (120 * ext['k_needed_delta80_0.03']).round().astype(int)
    res.to_csv(os.path.join(out_dir, 'detectable_by_k.csv'), index=False, encoding='utf-8-sig')
    ext.to_csv(os.path.join(out_dir, 'k_needed.csv'), index=False, encoding='utf-8-sig')
    log('\n[k ごとの SE・半幅・Δ50・Δ80]\n' + res[['k', 'm_muni', 'n_cases_equiv', 'comparison', 'point_pooled', 'se',
                                                 'half_width', 'delta50', 'delta80', 'se_sqrtk']].round(4).to_string(index=False))
    log('\n[外挿: Δ80 = 0.05・0.03 に必要な k と件数の目安]\n' + ext.round(3).to_string(index=False))

    piv = res.pivot(index='k', columns='comparison', values='delta80')
    med = piv[[f'{nm} − NP' for nm in DIVERSE]].median(axis=1)
    log('\n[判定に使う値: 系統の違う4組の Δ80 の中央値]\n' + med.round(4).to_string())
    v = float(med.loc[2.0])
    reading = 1 if v <= 0.04 else (2 if v <= 0.06 else 3)
    log(f'\n  Δ80(k = 2) の中央値 {v:.4f} → 読み方 {reading}')
    pd.DataFrame({'k': med.index, 'delta80_median_diverse': med.values}).to_csv(
        os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='trial', choices=['trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A125({args.part})  設定は plan_queue.md の Q-146')
    run(log, out_dir, 200 if args.part == 'trial' else 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
