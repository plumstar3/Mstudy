"""
A072(AEXP-072): NP_S の発見の段階の選択を、保存済みの帰無で single-step max-T により補正する(Q-093、レビュー 2026-12-11 §6-1)。

追加の学習はしない。
  主:    A063 の族 {NP_L, NP_S, NP_L12}(同じ置換 default_rng([79, i]) 1000回、分割 seed0 = 0、カーネルの乱数0〜9)
         置換ごとに3つの帰無の AUC の最大値 M_i をとり、補正後の p = (#{M_i ≥ 観測} + 1) / (P + 1)
  参考1: 同じ族で、各設定の帰無の平均・SD で z 化してから最大をとる版
  参考2: A065 + A070 の族 {NP_S, MSK_S, SHF_S, DTW_S}(同じ置換 default_rng([83, i])、分割 seed0 = 20)
確認: 配列の形、帰無から計算し直した p と各 summary.csv の p の一致、段階39 の meta から置換を作り直して市町村×年の中であること。

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A072/run_A072.py
出力: rocket/auto/outputs/A072/
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROCKET_DIR = os.path.dirname(os.path.dirname(os.path.dirname(STAGE_DIR)))
sys.path.insert(0, ROCKET_DIR)
from src.evaluation import permute_within  # noqa: E402

D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
OUT = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A072')
O = {k: os.path.join(ROCKET_DIR, 'auto', 'outputs', k) for k in ['A063', 'A065', 'A070']}
P = 1000
FAMILIES = {
    'A063': {'seed': 79, 'members': [('NP_L', 'A063'), ('NP_S', 'A063'), ('NP_L12', 'A063')]},
    'A065+A070': {'seed': 83, 'members': [('NP_S', 'A065'), ('MSK_S', 'A065'), ('SHF_S', 'A065'), ('DTW_S', 'A070')]},
}


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'run_log.txt'), 'w', encoding='utf-8')

    def log(s=''):
        print(s)
        logf.write(s + '\n')
        logf.flush()

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    g = meta.muniyear.to_numpy(dtype=str)
    log(f'件数 {len(meta)}(多収 {int(meta.y.sum())})・{len(set(g))} 集団')

    rows, cors = [], []
    for fam, spec in FAMILIES.items():
        log(f'\n[族 {fam}](置換 default_rng([{spec["seed"]}, i]) {P} 回)')
        PI = np.array([permute_within(np.arange(len(g)), g, np.random.default_rng([spec['seed'], i])) for i in range(P)])
        ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(P) for k in set(g))
        log(f'  確認 置換を作り直し、全 {P} 回が市町村×年の中だけの並べ替え: {ok_g}')
        if not ok_g:
            raise SystemExit('置換が市町村×年の中でない。止めて報告する')
        names, obs, nulls = [], [], []
        for cn, st in spec['members']:
            sm = pd.read_csv(os.path.join(O[st], 'summary.csv'), encoding='utf-8-sig').set_index('config')
            nl = np.load(os.path.join(O[st], f'null_{cn}.npy'))
            if nl.shape != (P, 2) or np.isnan(nl[:, 1]).any():
                raise SystemExit(f'{st} {cn}: 帰無の形 {nl.shape}・欠測 {np.isnan(nl[:, 1]).sum()} が想定と違う。止めて報告する')
            a = float(sm.loc[cn, 'auc'])
            p_re = (int(np.sum(nl[:, 1] >= a)) + 1) / (P + 1)
            ok_p = np.isclose(p_re, sm.loc[cn, 'p']) and int(sm.loc[cn, 'n_perm']) == P
            log(f'  {cn}({st}): 観測 AUC {a:.4f}、帰無の平均 {nl[:, 1].mean():.4f}・SD {nl[:, 1].std(ddof=1):.4f}、'
                f'計算し直した p {p_re:.4f}(summary {sm.loc[cn, "p"]:.4f}、一致 {ok_p})')
            if not ok_p:
                raise SystemExit(f'{st} {cn}: p が summary.csv と一致しない。止めて報告する')
            names.append(f'{cn}({st})')
            obs.append(a)
            nulls.append(nl[:, 1])
        obs = np.array(obs)
        N = np.stack(nulls, 1)                     # P × 設定
        mu, sd = N.mean(0), N.std(0, ddof=1)
        Z, zobs = (N - mu) / sd, (obs - mu) / sd
        M, Mz = N.max(1), Z.max(1)
        log(f'  置換ごとの最大値 M: 平均 {M.mean():.4f}・95%点 {np.quantile(M, .95):.4f}(z 版 95%点 {np.quantile(Mz, .95):.3f})')
        for j, nm in enumerate(names):
            p_raw = (int(np.sum(N[:, j] >= obs[j])) + 1) / (P + 1)
            p_mt = (int(np.sum(M >= obs[j])) + 1) / (P + 1)
            p_mz = (int(np.sum(Mz >= zobs[j])) + 1) / (P + 1)
            role = '主' if (fam == 'A063' and nm.startswith('NP_S')) else '参考'
            rows.append({'family': fam, 'config': nm, 'role': role, 'auc': obs[j], 'z_obs': zobs[j], 'p_unadj': p_raw,
                         'p_maxT_auc': p_mt, 'p_maxT_z': p_mz, 'n_ge_obs_maxT_auc': int(np.sum(M >= obs[j])),
                         'maxT_q95_auc': np.quantile(M, .95), 'maxT_q95_z': np.quantile(Mz, .95)})
            log(f'  {nm}: 補正前 p {p_raw:.4f}、max-T(AUC)p {p_mt:.4f}(M ≥ 観測 {int(np.sum(M >= obs[j]))} 回)、'
                f'max-T(z)p {p_mz:.4f}(z 観測 {zobs[j]:.2f})  [{role}]')
        c = pd.DataFrame(N, columns=names).corr()
        log('  帰無の AUC どうしの相関(記述)\n' + c.round(3).to_string())
        c.insert(0, 'family', fam)
        cors.append(c)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, 'maxT.csv'), index=False, encoding='utf-8-sig')
    pd.concat(cors).to_csv(os.path.join(OUT, 'null_corr.csv'), encoding='utf-8-sig')
    log('\n[まとめ]\n' + res.round(4).to_string(index=False))
    logf.close()


if __name__ == '__main__':
    main()
