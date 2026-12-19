"""
A104(AEXP-104): 小さな1次元 CNN を端から端まで学習して NP を分類(Q-125、計算の前に plan_queue.md に記入)。

  入力      NP(段階39 の NP_X.npy、120件 × 59日)を、外側の学習 fold の全ての値の SD(スカラー)で割る
  モデル    Conv1d(1→8, k7)→BN→ReLU→Conv1d(8→16, k5)→BN→ReLU→Conv1d(16→8, k3)→BN→ReLU→時間の平均→Linear(8→1)
            (Wang et al. 2017 の FCN を16分の1に縮めた自作の形。忠実な再現ではない)
  学習      全件1バッチ、BCEWithLogits、Adam(lr 0.005、weight_decay 1e-3)、300 エポック固定、最後のモデル
  工夫      置換のラベルごとのモデルをグループ畳み込みで同時に学習(各モデルは独立。check で確かめる)
  評価      make_splits(y, muniCd, 5, 20, 0)、市町村×年の中の置換(default_rng([125, i]))、置換でも学習し直す
  差        CNN_NP − NP(段階39 の保存スコア)を市町村単位のクラスターブートストラップ2000回

実行(rocket/ から):
  venv_rocket/Scripts/python auto/stages/A104/run_A104.py --part splits            (分割・置換を保存)
  auto/venv_auto/Scripts/python auto/stages/A104/run_A104.py --part check          (独立性の確認・所要時間。乱数のラベル)
  auto/venv_auto/Scripts/python auto/stages/A104/run_A104.py --part train --rows R (fold ごとに行 0〜R−1 のモデルを学習)
  venv_rocket/Scripts/python auto/stages/A104/run_A104.py --part trial             (置換20・ブートストラップ100)
  venv_rocket/Scripts/python auto/stages/A104/run_A104.py --part main --perm P     (置換 P・ブートストラップ2000)
出力: rocket/auto/outputs/A104/(試運転は trial/)、学習したスコアは rocket/auto/data/A104/dec/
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
D39 = os.path.join(ROCKET_DIR, 'data', 'processed', 'stage39')
NEW_DATA = os.path.join(ROCKET_DIR, 'auto', 'data', 'A104')
DEC_DIR = os.path.join(NEW_DATA, 'dec')
OUT_MAIN = os.path.join(ROCKET_DIR, 'auto', 'outputs', 'A104')
NM = 'CNN_NP'
P_MAX = 1000
LR, WD, EPOCHS = 0.005, 1e-3, 300
CH = (8, 16, 8)
KS = (7, 5, 3)
CHUNK = 128


def load_meta():
    meta = pd.read_csv(os.path.join(D39, 'meta.csv'), encoding='utf-8-sig', dtype={'muniCd': str})
    if len(meta) != 120 or int(meta.y.sum()) != 61:
        raise SystemExit('件数・クラスの数が想定(120件、多収61)と違う。止めて報告する')
    return meta


# ---------------------------------------------------------------- 分割(venv_rocket)
def part_splits(log):
    sys.path.insert(0, ROCKET_DIR)
    from src.evaluation import make_splits, permute_within
    meta = load_meta()
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, 5, 20, 0)
    X = np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :].astype(float)
    assert X.shape == (120, 59)
    g = meta.muniyear.to_numpy(dtype=str)
    PI = np.array([permute_within(np.arange(len(meta)), g, np.random.default_rng([125, i])) for i in range(P_MAX)])
    PI = PI.reshape(P_MAX, len(meta))
    ok_g = all(np.array_equal(np.sort(PI[i][g == k]), np.flatnonzero(g == k)) for i in range(5) for k in set(g))
    log(f'  確認 置換は市町村×年の中だけで並べ替える: {ok_g}')
    assert ok_g
    d = {'X': X, 'Yall': np.vstack([y, y[PI]]).astype(np.int8), 'PI': PI}
    for k, (r, f, tr, te) in enumerate(sp):
        d[f'r{k}'] = np.array([r, f])
        d[f'tr{k}'] = tr
        d[f'te{k}'] = te
    os.makedirs(NEW_DATA, exist_ok=True)
    np.savez(os.path.join(NEW_DATA, 'splits.npz'), n=len(sp), **d)
    log(f'  分割 {len(sp)} fold、ラベルの行 {P_MAX + 1}(0 行目が本物)')


# ---------------------------------------------------------------- CNN(venv_auto、torch)
def init_params(seed_key):
    """1つのモデルの初期値(PyTorch の既定と同じ一様分布 ±1/√fan_in)。"""
    rng = np.random.default_rng(seed_key)
    p, cin = {}, 1
    for i, (c, k) in enumerate(zip(CH, KS)):
        b = 1.0 / np.sqrt(cin * k)
        p[f'w{i}'] = rng.uniform(-b, b, size=(c, cin, k))
        p[f'b{i}'] = rng.uniform(-b, b, size=c)
        cin = c
    b = 1.0 / np.sqrt(CH[-1])
    p['lw'] = rng.uniform(-b, b, size=CH[-1])
    p['lb'] = rng.uniform(-b, b, size=1)
    return p


def build(K, plist, dtype):
    import torch
    from torch import nn

    class MultiCNN(nn.Module):
        def __init__(self):
            super().__init__()
            convs, bns, cin = [], [], 1
            for c, k in zip(CH, KS):
                convs.append(nn.Conv1d(cin * K, c * K, k, padding=k // 2, groups=K))
                bns.append(nn.BatchNorm1d(c * K))
                cin = c
            self.convs, self.bns = nn.ModuleList(convs), nn.ModuleList(bns)
            self.lw = nn.Parameter(torch.zeros(K, CH[-1]))
            self.lb = nn.Parameter(torch.zeros(K))

        def forward(self, x):                      # x: (B, L)
            h = x[:, None, :].expand(-1, K, -1)
            for cv, bn in zip(self.convs, self.bns):
                h = torch.relu(bn(cv(h)))
            h = h.mean(-1).view(x.shape[0], K, CH[-1])
            return (h * self.lw).sum(-1) + self.lb   # (B, K)

    m = MultiCNN().to(dtype)
    with torch.no_grad():
        for i, cv in enumerate(m.convs):
            cv.weight.copy_(torch.as_tensor(np.concatenate([p[f'w{i}'] for p in plist]), dtype=dtype))
            cv.bias.copy_(torch.as_tensor(np.concatenate([p[f'b{i}'] for p in plist]), dtype=dtype))
        m.lw.copy_(torch.as_tensor(np.stack([p['lw'] for p in plist]), dtype=dtype))
        m.lb.copy_(torch.as_tensor(np.concatenate([p['lb'] for p in plist]), dtype=dtype))
    return m


def train_group(Xtr, Ytr, Xte, plist, dtype_name='float32', epochs=EPOCHS):
    """K 個のモデル(ラベル Ytr の列ごと)を同時に学習し、テストのロジット (K, n_te) と学習の記録を返す。"""
    import torch
    dtype = getattr(torch, dtype_name)
    K = len(plist)
    m = build(K, plist, dtype)
    xtr = torch.as_tensor(Xtr, dtype=dtype)
    ytr = torch.as_tensor(Ytr, dtype=dtype)              # (n_tr, K)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.BCEWithLogitsLoss(reduction='none')
    m.train()
    last = np.full(K, np.nan)
    for _ in range(epochs):
        opt.zero_grad()
        l = lossf(m(xtr), ytr).mean(0)                   # モデルごとの平均
        l.sum().backward()
        opt.step()
        last = l.detach().numpy().astype(float)
    m.eval()
    with torch.no_grad():
        dte = m(torch.as_tensor(Xte, dtype=dtype)).numpy().T.astype(float)
        dtr = m(xtr).numpy().T.astype(float)
    return dte, dtr, last


def _train_fold(k, X, Yall, tr, te, rows):
    import torch
    torch.set_num_threads(1)
    f = os.path.join(DEC_DIR, f'fold{k:03d}.npz')
    if os.path.exists(f):
        z = np.load(f)
        if z['dec'].shape[0] >= rows:
            return k, None
    t0 = time.time()
    sd = X[tr].std()
    Xs = X / sd
    dec = np.empty((rows, len(te)))
    dtr = np.empty((rows, len(tr)))
    last = np.empty(rows)
    for a in range(0, rows, CHUNK):
        js = list(range(a, min(rows, a + CHUNK)))
        plist = [init_params([125, k, j]) for j in js]
        d1, d2, l1 = train_group(Xs[tr], Yall[js][:, tr].T, Xs[te], plist)
        dec[js], dtr[js], last[js] = d1, d2, l1
    if not np.isfinite(dec).all() or not np.isfinite(last).all():
        raise SystemExit(f'fold {k}: 損失かスコアが有限でない。止めて記録する')
    np.savez(f, dec=dec, dtr=dtr, last=last, sd=sd, sec=time.time() - t0)
    return k, time.time() - t0


def part_check(log):
    import torch
    torch.set_num_threads(1)
    log(f'  torch {torch.__version__}')
    S = np.load(os.path.join(NEW_DATA, 'splits.npz'))
    X = S['X']
    tr, te = S['tr0'], S['te0']
    Xs = X / X[tr].std()
    rng = np.random.default_rng(999)                    # 本物のラベルは使わない
    Yr = rng.integers(0, 2, size=(40, len(tr))).astype(float)
    # 独立性(float64): モデル 3 を、まとまり 40 個の中と、まとまり 2 個(モデル 3・7)で学習して比べる
    plist = [init_params([999, j]) for j in range(40)]
    # 300 エポックでは丸め誤差が学習の中で増幅されて一致しない(diag_independence.py、report の注)ので、
    # 構造の確認は 1 エポックで完全に一致すること(< 1e-12)で行い、300 エポックの差は記述として残す
    for ep, tol in [(1, 1e-12), (EPOCHS, None)]:
        dA, _, lA = train_group(Xs[tr], Yr.T, Xs[te], plist, 'float64', epochs=ep)
        dB, _, lB = train_group(Xs[tr], Yr[[3, 7]].T, Xs[te], [plist[3], plist[7]], 'float64', epochs=ep)
        dev = max(np.abs(dA[3] - dB[0]).max(), np.abs(dA[7] - dB[1]).max())
        log(f'  独立性(float64、{ep} エポック): まとまり 40 と 2 のテストのロジットの最大絶対差 {dev:.2e}'
            f'(ロジットの SD {dB.std():.3f})')
        if tol is not None and dev >= tol:
            raise SystemExit('独立性(構造)の確認が合わない。止めて記録する')
    log(f'  乱数のラベルの最後の学習損失(float64、40 モデルの平均){np.mean(lA):.4f}')
    # float32 と float64 の違い(記述)
    dC, _, _ = train_group(Xs[tr], Yr[[3, 7]].T, Xs[te], [plist[3], plist[7]], 'float32')
    log(f'  float32 と float64 のテストのロジットの最大絶対差 {np.abs(dC - dB).max():.2e}(ロジットの SD {dB.std():.2f})')
    # 所要時間(float32、まとまり CHUNK 個)
    Yc = rng.integers(0, 2, size=(CHUNK, len(tr))).astype(float)
    pc = [init_params([998, j]) for j in range(CHUNK)]
    t0 = time.time()
    train_group(Xs[tr], Yc.T, Xs[te], pc)
    t1 = time.time() - t0
    for P in (1000, 200):
        n_chunk = int(np.ceil((P + 1) / CHUNK))
        est = 100 * n_chunk * t1 / 24 / 60
        log(f'  置換 {P}: 1 fold {n_chunk} まとまり × {t1:.1f} 秒、100 fold を 24 並列で約 {est:.0f} 分の見込み')


def part_train(log, rows):
    from joblib import Parallel, delayed
    S = np.load(os.path.join(NEW_DATA, 'splits.npz'))
    n = int(S['n'])
    os.makedirs(DEC_DIR, exist_ok=True)
    t0 = time.time()
    res = Parallel(n_jobs=24, verbose=0)(delayed(_train_fold)(k, S['X'], S['Yall'], S[f'tr{k}'], S[f'te{k}'], rows)
                                         for k in range(n))
    secs = [s for _, s in res if s is not None]
    log(f'  {n} fold、行 0〜{rows - 1}、新しく学習した fold {len(secs)}(1 fold 中央値 '
        f'{np.median(secs) if secs else 0:.0f} 秒)  [{time.time() - t0:.0f}s]')


# ---------------------------------------------------------------- 評価(venv_rocket)
def evaluate(log, out_dir, P, n_boot):
    sys.path.insert(0, ROCKET_DIR)
    sys.path.insert(0, os.path.join(ROCKET_DIR, 'auto', 'stages', 'A039'))
    import run_A039 as a39
    from sklearn.metrics import roc_auc_score
    from src.evaluation import make_splits
    s39, s38, s6, s27 = a39.s39, a39.s38, a39.s6, a39.s27

    meta = load_meta()
    y = meta.y.values
    sp = make_splits(y, meta.muniCd.values, s6.N_SPLITS, s6.N_REPEATS, s6.SEED0)
    s38.check_splits(meta, sp, log, '主 120件')
    S = np.load(os.path.join(NEW_DATA, 'splits.npz'))
    assert int(S['n']) == len(sp)
    assert all(np.array_equal(S[f'tr{k}'], tr) and np.array_equal(S[f'te{k}'], te) for k, (r, f, tr, te) in enumerate(sp))
    assert np.array_equal(S['X'], np.load(os.path.join(D39, 'NP_X.npy'))[:, 0, :])
    assert np.array_equal(S['Yall'][0], y)
    log('  確認 保存した分割・入力・ラベルが venv_rocket の make_splits・段階39 と一致')
    Yall = S['Yall'][:P + 1].astype(int)
    E = [np.load(os.path.join(DEC_DIR, f'fold{k:03d}.npz')) for k in range(len(sp))]
    assert all(e['dec'].shape[0] >= P + 1 for e in E)

    Sc = np.full((1, s6.N_REPEATS, len(y)), np.nan)
    A = np.full((len(sp), P + 1), np.nan)
    Bc = np.full((len(sp), P + 1), np.nan)
    tr_auc, last0, last_p = [], [], []
    for k, ((r, f, tr, te), e) in enumerate(zip(sp, E)):
        dec = e['dec'][:P + 1]
        Sc[0, r, te] = dec[0]
        Yte = Yall[:, te]
        A[k] = [a39.auc_or_nan(Yte[j], dec[j]) for j in range(P + 1)]
        Bc[k] = a39.bacc_rows(dec, Yte)
        tr_auc.append(roc_auc_score(y[tr], e['dtr'][0]))
        last0.append(float(e['last'][0]))
        last_p.append(float(e['last'][1:P + 1].mean()))
    row = {'config': NM, 'seed': 0, 'all_auc': np.nanmean(A[:, 0]), 'all_bacc': np.nanmean(Bc[:, 0]),
           'train_auc_mean': np.mean(tr_auc), 'train_loss_last': np.mean(last0), 'train_loss_last_perm': np.mean(last_p),
           'fold_auc_sd': np.nanstd(A[:, 0]), 'alpha_at_max': np.nan}
    log(f'  {NM}: 全体 AUC {row["all_auc"]:.4f}  bacc {row["all_bacc"]:.4f}  学習 AUC {row["train_auc_mean"]:.3f}  '
        f'最後の学習損失 {row["train_loss_last"]:.3f}(置換 {row["train_loss_last_perm"]:.3f})')
    out = {'S': Sc, 'seed': [row], 'null': np.c_[np.nanmean(Bc[:, 1:], 0), np.nanmean(A[:, 1:], 0)]}

    ref = a39.load_ref(list(range(10)))
    nref = ref['S'].shape[0]
    res_b = {NM: {'S': np.repeat(out['S'], nref, axis=0), 'seed': out['seed']}, 'NP': ref}
    g = meta.muniyear.to_numpy(dtype=str)
    yr = meta.year.to_numpy()
    same = g[:, None] == g[None, :]
    between = (yr[:, None] == yr[None, :]) & ~same
    rows = []
    for nm, v in [(NM, out), ('NP', ref)]:
        a = np.mean([x['all_auc'] for x in v['seed']])
        C, Nn = s27.pair_sums(res_b[nm]['S'], meta, sp)
        r = {'config': nm, 'auc': a, 'bacc': np.mean([x['all_bacc'] for x in v['seed']]),
             'W_pooled': (C * same).sum() / (Nn * same).sum(), 'B_pooled': (C * between).sum() / (Nn * between).sum()}
        if nm == NM:
            null = out['null']
            p = (int(np.sum(null[:, 1] >= a)) + 1) / (P + 1)
            lo, hi = a39.wilson(p, P)
            r.update({'train_auc_mean': row['train_auc_mean'], 'n_perm': P, 'null_mean': np.nanmean(null[:, 1]),
                      'auc_null_q95': np.nanquantile(null[:, 1], .95), 'p': p, 'wilson_lo': lo, 'wilson_hi': hi,
                      'p_lt_005': p < 0.05})
            np.save(os.path.join(out_dir, f'null_{nm}.npy'), null)
            np.save(os.path.join(out_dir, f'scores_{nm}.npy'), out['S'])
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(out_dir, 'summary.csv'), index=False, encoding='utf-8-sig')
    dd, boot = s39.diffs(res_b, [(NM, 'NP')], meta, sp, n_boot, '主 120件')
    dd.to_csv(os.path.join(out_dir, 'diff_bootstrap.csv'), index=False, encoding='utf-8-sig')
    log('\n[まとめ]\n' + sm.round(4).to_string(index=False))
    log(f'\n[差(市町村単位のクラスターブートストラップ {n_boot} 回、ペア合算の差)]\n' + dd.round(4).to_string(index=False))
    fa = A[:, 0]  # fold ごとの AUC(記述)
    log(f'  fold の AUC: 平均 {np.nanmean(fa):.4f}、SD {np.nanstd(fa):.4f}')
    Sm = pd.DataFrame({NM: out['S'].mean(axis=(0, 1)), 'NP': ref['S'].mean(axis=(0, 1))})
    for nm2, fn in [('GAK_NP', 'A096/scores_GAK_NP.npy'), ('DIU3', 'A101/scores_DIU3.npy'), ('MT_NP', 'A093/scores_MT_NP.npy')]:
        fp = os.path.join(ROCKET_DIR, 'auto', 'outputs', fn)
        if os.path.exists(fp):
            Sm[nm2] = np.load(fp).mean(axis=(0, 1))
    log('\n[OOF スコアの相関(記述、Spearman。繰り返しで平均したスコアどうし)]\n' + Sm.corr(method='spearman').round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='splits', choices=['splits', 'check', 'train', 'trial', 'main'])
    ap.add_argument('--rows', type=int, default=21)
    ap.add_argument('--perm', type=int, default=1000)
    args = ap.parse_args()
    out_dir = os.path.join(OUT_MAIN, 'trial') if args.part == 'trial' else OUT_MAIN
    os.makedirs(out_dir, exist_ok=True)
    suffix = f'train_{args.rows}' if args.part == 'train' else args.part
    logf = open(os.path.join(out_dir, f'run_log_{suffix}.txt'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log(f'A104({suffix})  設定は plan_queue.md の Q-125')
    if args.part == 'splits':
        part_splits(log)
    elif args.part == 'check':
        part_check(log)
    elif args.part == 'train':
        part_train(log, args.rows)
    elif args.part == 'trial':
        evaluate(log, out_dir, 20, 100)
    else:
        evaluate(log, out_dir, args.perm, 2000)
    log(f'\n全体 {time.time() - t0:.0f} 秒。出力: {out_dir}')
    logf.close()


if __name__ == '__main__':
    main()
