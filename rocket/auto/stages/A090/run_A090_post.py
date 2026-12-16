"""A090 の追加(探索(事後)、主の結果を見た後): 刻みが 0.00085 / k(k = 1, 2, 3)の系列と、集団ごとのシートの数

主の結果で EC-5 の30系列がすべて刻み 0.00085、0.000283(= 0.00085/3)が「1圃場3点測定の平均値」のシートに出たため、
「機種の文字が不明」の系列のうち 0.00085/k の刻みのものを数える(機種の推定ではなく、刻みの型の記述)。
主の出力(series_model_step.csv・fieldyear_model_step.csv)だけを読む。ラベルは読まない。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROCKET_DIR = Path(__file__).resolve().parents[3]
OUT_DIR = ROCKET_DIR / "auto" / "outputs" / "A090"
LOG = []


def log(s=""):
    print(s)
    LOG.append(str(s))


ser = pd.read_csv(OUT_DIR / "series_model_step.csv", encoding="utf-8-sig")
fy = pd.read_csv(OUT_DIR / "fieldyear_model_step.csv", encoding="utf-8-sig")


def k_type(x):
    if not np.isfinite(x):
        return "値なし"
    for k in (1, 2, 3):
        if abs(x / (0.000850 / k) - 1) <= 0.02:
            return f"0.00085/{k}"
    return "その他"


ser["k_type"] = ser["q_mode"].map(k_type)
log("[a] 系列: 機種 × 年 × 刻みの型(0.00085/k)")
log(pd.crosstab([ser.model, ser.year], ser.k_type, margins=True).to_string())
log("")
log("[b] 「その他」の系列の q_mode の分布(機種ごと)")
log(ser[ser.k_type == "その他"].groupby("model").q_mode.describe().to_string())
log("")
log("[c] 「その他」の系列の q_mode の最頻値の割合(q_mode_share)の中央値(機種ごと)")
log(ser[ser.k_type == "その他"].groupby("model").q_mode_share.median().round(3).to_string())
log("")
ser_idx = ser.set_index("series_id")
fy120 = fy[fy.in120].copy()


def kt(s):
    ids = [int(i) for i in str(s).split(";")]
    return "+".join(sorted({ser_idx.at[i, "k_type"] for i in ids}))


fy120["k_type"] = fy120["series"].map(kt)
log("[d] 120件: 機種 × 刻みの型")
log(pd.crosstab(fy120.model, fy120.k_type, margins=True).to_string())
log("")
g = fy120.groupby("muniyear").agg(n=("field_id", "size"), n_k=("k_type", "nunique"),
                                  ks=("k_type", lambda x: ",".join(sorted(set(x)))),
                                  n_sheet=("sheet", "nunique"), n_file=("source_file", "nunique"))
log("[e] 120件の集団: シートの数・ファイルの数・刻みの型の数")
log(f"集団 {len(g)}: シートが1つ {int((g.n_sheet == 1).sum())}、ファイルが1つ {int((g.n_file == 1).sum())}、刻みの型が1種類 {int((g.n_k == 1).sum())}")
log(g[g.n_k > 1].to_string())
(OUT_DIR / "run_log_post.txt").write_text("\n".join(LOG), encoding="utf-8")
