"""
A121(AEXP-121): 2つ目の時系列の基盤モデル Chronos-Bolt-Small の凍結した埋め込みで分類(Q-142、計算の前に plan_queue.md に記入)。

  埋め込み  amazon/chronos-bolt-small(eval、CPU)。段階43 の X_NP(主)・X_D(副)の59点をそのまま入れる
            (パッチ16 に合わせてモデルが先頭を欠測として埋める)。エンコーダーの最終層の出力のうち、
            観測のあるパッチトークンの平均と REG トークンを連結(2 × d_model 次元)。ラベルは使わない
  分類      学習 fold だけで StandardScaler → RidgeClassifierCV(logspace(−3, 3, 10) × n_train)。
            make_splits(y, muniCd, 5, 20, 0)。観測と置換1000回(市町村×年の中、A093 と同じ default_rng([115, i]))
  差        CB_x − NP(段階39 の保存スコア、主)、CB_NP − MT_NP(A093 の保存スコア、記述)を
            市町村単位のクラスターブートストラップ2000回。参考に MT_NP・CB_NP の2設定の max-T

実行(rocket/ から):
  auto/venv_auto/Scripts/python auto/stages/A121/run_A121.py --part embed   (埋め込み。torch・chronos-forecasting)
  venv_rocket/Scripts/python auto/stages/A121/run_A121.py --part trial      (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A121/run_A121.py --part main       (置換1000・ブートストラップ2000)
出力: rocket/auto/outputs/A121/(試運転は trial/)、埋め込みは rocket/auto/data/A121/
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
D43 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage43')
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
OUT93 = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A093')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A121')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A121')
INPUTS = ['NP', 'D']          # NP が主
HF_ID = 'amazon/chronos-bolt-small'


# ---------------------------------------------------------------- 埋め込み(venv_auto)
def part_embed(log):
    import torch
    import importlib.metadata as im
    from chronos import BaseChronosPipeline
    torch.manual_seed(0)
    log(f'  torch {torch.__version__}、chronos-forecasting {im.version("chronos-forecasting")}、'
        f'transformers {im.version("transformers")}、スレッド {torch.get_num_threads()}')
    pipe = BaseChronosPipeline.from_pretrained(HF_ID, device_map='cpu', torch_dtype=torch.float32)
    model = pipe.model
    model.eval()
    cfg = model.chronos_config
    log(f'  重み {HF_ID}、パラメータ数 {sum(p.numel() for p in model.parameters()):,}、d_model {model.config.d_model}、'
        f'パッチ {cfg.input_patch_size}、REG {cfg.use_reg_token}、context_length {cfg.context_length}')
    assert cfg.use_reg_token, 'REG トークンが無い(メモの定義が使えない)。止めて報告する'

    def encode(X):
        """X: (n, L)。観測のあるパッチトークンの平均と REG トークンの出力を連結して返す。"""
        with torch.no_grad():
            ctx = torch.tensor(X, dtype=torch.float32)
            h, loc_scale, _, att = model.encode(context=ctx)       # h: (n, n_patch + 1, d)
            att = att.to(h.dtype)
            patch_att = att[:, :-1]
            mean_tok = (h[:, :-1] * patch_att[..., None]).sum(1) / patch_att.sum(1, keepdim=True)
            reg = h[:, -1]
            return torch.cat([mean_tok, reg], dim=1).numpy().astype(np.float64), patch_att.sum(1).numpy()

    def embed(X):
        assert X.ndim == 2 and X.shape[1] == 59
        Z, npatch = encode(X)
        Z2, _ = encode(X)
        assert np.array_equal(Z, Z2), '埋め込みが決定的でない'
        assert np.isfinite(Z).all()
        # 確認 (c): 1件ずつ埋め込んでもバッチと同じ
        Z1 = np.vstack([encode(X[i:i + 1])[0] for i in range(len(X))])
        dev = np.abs(Z1 - Z).max()
        assert dev < 1e-4, f'1件ずつとバッチで一致しない({dev:.2e})'
        return Z, npatch, dev

    m43 = pd.read_csv(os.path.join(D43, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    m39 = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    assert len(m43) == 120 and int(m43.y.sum()) == 61 and not (m43.field_id == 515).any()
    assert np.array_equal(m43.field_id.values, m39.field_id.values) and np.array_equal(m43.year.values, m39.year.values)
    assert np.array_equal(np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :], np.load(os.path.join(D43, 'X_NP.npy')))
    log('  確認 (a) 段階43 と段階39 の件の順・NP の値が一致、120件・多収61')
    os.makedirs(NEW_DATA, exist_ok=True)
    for k in INPUTS:
        X = np.load(os.path.join(D43, f'X_{k}.npy')).astype(float)
        t0 = time.time()
        Z, npatch, dev = embed(X)
        np.save(os.path.join(NEW_DATA, f'Z_{k}.npy'), Z)
        sd = Z.std(0)
        log(f'  {k}: 入力 {X.shape} → 埋め込み {Z.shape}、観測パッチ数 {sorted(set(npatch.astype(int)))}、'
            f'列の標準偏差 0 の列 {int((sd < 1e-8).sum())}、1件ずつとの最大差 {dev:.1e}、'
            f'件どうしの相関の中央値 {np.median(np.corrcoef(Z)[np.triu_indices(len(Z), 1)]):.3f}  [{time.time() - t0:.1f}s]')
    log('  確認 (b) 決定的・有限、(c) 1件ずつとバッチが一致')


# ---------------------------------------------------------------- 評価(venv_rocket)
def evaluate(log, out_dir, P, n_boot):
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A093'))
    import run_A039 as a39
    import run_A093 as a93
    from src.evaluation import make_splits, permute_within
    s39, s38, s6, s13, s27 = a39.s39, a39.s38, a39.s6, a39.s13, a39.s27
    s6.N_JOBS = s13.N_JOBS

    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([115, i])) for i in range(P)]).reshape(P, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(min(P, 5)) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g

    res_all = {}
    for k in INPUTS:
        Z = np.load(os.path.join(NEW_DATA, f'Z_{k}.npy')).astype(np.float64)
        assert Z.shape[0] == 120
        log(f'\n[CB_{k}](埋め込み {Z.shape})')
        res_all[f'CB_{k}'] = a93.run_config(f'CB_{k}', Z, meta, sp, PI, log, out_dir, a39, s6, s13)

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    S_mt = np.load(os.path.join(OUT93, 'scores_MT_NP.npy'))
    null_mt = np.load(os.path.join(OUT93, 'null_MT_NP.npy'))
    sm93 = pd.read_csv(os.path.join(OUT93, 'summary.csv'), encoding='utf-8-sig')
    auc_mt = float(sm93.loc[sm93.config == 'MT_NP', 'auc'].iloc[0])
    log(f'  参照 MT_NP(A093)の保存 AUC {auc_mt:.4f}、スコア {S_mt.shape}、帰無 {null_mt.shape}')
    res_b = {k: {'S': np.repeat(v['S'], nref, axis=0), 'seed': v['seed']} for k, v in res_all.items()}
    res_b['NP'] = ref
    res_b['MT_NP'] = {'S': np.repeat(S_mt, nref, axis=0), 'seed': [{'all_auc': auc_mt}]}

    same = g[:, None] == g[None, :]
    yr = meta.year.to_numpy()
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm in [f'CB_{k}' for k in INPUTS] + ['NP']:
        src = res_all[nm] if nm != 'NP' else ref
        a = np.mean([x['all_auc'] for x in src['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in src['seed']]),
             'alpha_at_max': np.mean([x['alpha_at_max'] for x in src['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm != 'NP':
            null = res_all[nm]['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'n_perm': P, 'null_mean': np.nanmean(null[:, 1]), 'auc_null_q95': np.nanquantile(null[:, 1], .95),
                      'p': p, 'wilson_lo': lo, 'wilson_hi': hi, 'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), res_all[nm]['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))

    # 参考 max-T(MT_NP・CB_NP、同じ置換)。本番(P = 1000)のときだけ A093 の帰無と並べられる
    if P == null_mt.shape[0]:
        null_cb = res_all['CB_NP']['null'][:, 1]
        mx = np.maximum(null_cb, null_mt[:, 1])
        a_cb = float(sm.loc[sm.config == 'CB_NP', 'auc'].iloc[0])
        p_max = {'CB_NP': (int(np.sum(mx >= a_cb)) + 1) / (P + 1), 'MT_NP': (int(np.sum(mx >= auc_mt)) + 1) / (P + 1)}
        log(f'\n[参考 max-T(MT_NP・CB_NP の2設定、同じ置換 {P} 回)] {p_max}  帰無の相関 {np.corrcoef(null_cb, null_mt[:, 1])[0, 1]:.3f}')
        pd.DataFrame([p_max]).to_csv(os.path.join(out_dir, 'maxT_ref.csv'), index=False, encoding='utf-8-sig')

    pairs = [(f'CB_{k}', 'NP') for k in INPUTS] + [('CB_NP', 'MT_NP')]
    dd, boot = s39.diffs(res_b, pairs, meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回)]\n' + dd.round(4).to_string(index=False))
    Sm = pd.DataFrame({k: v['S'].mean(axis=(0, 1)) for k, v in res_b.items()})
    log('\n[OOF スコアの相関(記述、Spearman)]\n' + Sm.corr(method='spearman').round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='embed', choices=['embed', 'trial', 'main'])
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f'run_log_{args.part}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A121({args.part})  設定は plan_queue.md の Q-142')
    if args.part == 'embed':
        part_embed(log)
    elif args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, 1000, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
