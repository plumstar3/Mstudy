"""A076: EXP-056・EXP-057 と A014・A015・A047 の転記の照合(計算なし)。

(a) ユーザーの数値が docs/experiments.md にそのままあるか
(b) 自律側の数値が保存 CSV を小数第3位(SD は第3位、日数は第1位)に丸めた値と一致するか
(c) (a)・(b) の文字列が A076 の report.md にあるか
学習・置換・ブートストラップの新しい計算はしない。
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
ROCKET_DIR = AUTO_DIR.parent
OUT_DIR = AUTO_DIR / "outputs" / "A076"
OUT_DIR.mkdir(parents=True, exist_ok=True)

exp_text = (ROCKET_DIR / "docs" / "experiments.md").read_text(encoding="utf-8")
report_text = (AUTO_DIR / "stages" / "A076" / "report.md").read_text(encoding="utf-8")

lines = []
n_ok = n_ng = 0


def log(s):
    print(s)
    lines.append(s)


def check(label, ok, detail=""):
    global n_ok, n_ng
    if ok:
        n_ok += 1
    else:
        n_ng += 1
    log(f"[{'OK' if ok else 'NG'}] {label} {detail}")


def fmt(x, nd=3, sign=False):
    s = f"{abs(x):.{nd}f}"
    if x < 0:
        return "−" + s
    return ("+" + s) if sign else s


# (a) ユーザーの数値(docs/experiments.md の文字列)と (c) report にあるか
user_in_exp = [
    "OR 0.915 [0.629, 1.330]",
    "OR 1.020 [0.754, 1.379]",
    "0.60 [0.40, 0.91]",
    "1.56 [1.04, 2.36]",
    "| 0.331 |",
    "| 0.492 |",
    "AUC 0.522",
    "| 0.341 |",
    "H1 0.789、H2 0.785",
    "多収53 / 低収52",
    "NP 0.582(p 0.060)",
    "NP 0.621(p 0.030)",
    "0.646(0.005)",
    "0.605(0.035)",
    "−0.042 [−0.087, −0.002]",
    "NP −0.006",
]
# report での書き方(同じ数値を report の文の形で)
user_in_report = [
    "OR 0.915 [0.629, 1.330]",
    "OR 1.020 [0.754, 1.379]",
    "0.60 [0.40, 0.91]",
    "1.56 [1.04, 2.36]",
    "| 0.331 |",
    "| 0.492 |",
    "AUC 0.522",
    "| 0.341 |",
    "H1 0.789、H2 0.785",
    "多収53 / 低収52",
    "0.582、p 0.060",
    "0.621(p 0.030)",
    "今の NP 0.646",
    "詰めた NP 0.605(p 0.035)",
    "−0.042 [−0.087, −0.002]",
    "差 −0.006",
]
log("== (a) ユーザーの数値が docs/experiments.md にあるか")
for s in user_in_exp:
    check("exp:", s in exp_text, s)

# (b) 自律側の保存値
log("== (b) 自律側の数値と保存 CSV")
a014 = pd.read_csv(AUTO_DIR / "outputs" / "A014" / "auc_summary.csv").set_index("config")
a014d = pd.read_csv(AUTO_DIR / "outputs" / "A014" / "diff_bootstrap.csv").set_index("comparison")
a015 = pd.read_csv(AUTO_DIR / "outputs" / "A015" / "order_summary.csv").set_index("metric")
a047 = pd.read_csv(AUTO_DIR / "outputs" / "A047" / "auc_summary.csv").set_index("config")
a047d = pd.read_csv(AUTO_DIR / "outputs" / "A047" / "diff_bootstrap.csv").set_index("comparison")
a047i = pd.read_csv(AUTO_DIR / "outputs" / "A047" / "input_desc.csv")

d_msk = a047d.loc["NP − MSK"]
d_sort = a014d.loc["NP − NP_sort"]
auto_vals = {
    "A047 MSK AUC": (a047.loc["MSK", "auc"], "0.575"),
    "A047 MSK p": (a047.loc["MSK", "p_auc"], "0.091"),
    "A047 NP − MSK 点": (d_msk["point_fold_mean"], "+0.077"),
    "A047 NP − MSK 下端": (d_msk["boot_q025"], "−0.043"),
    "A047 NP − MSK 上端": (d_msk["boot_q975"], "+0.205"),
    "A014 NP_sort AUC": (a014.loc["NP_sort", "auc"], "0.602"),
    "A014 NP_sort p": (a014.loc["NP_sort", "p_auc"], "0.035"),
    "A014 NP − NP_sort 点": (d_sort["point_fold_mean"], "+0.051"),
    "A014 NP − NP_sort 下端": (d_sort["boot_q025"], "+0.020"),
    "A014 NP − NP_sort 上端": (d_sort["boot_q975"], "+0.086"),
    "A015 並べ替え平均": (a015.loc["all_auc", "shuf_mean"], "0.628"),
    "A015 並べ替え SD": (a015.loc["all_auc", "shuf_sd"], "0.026"),
    "A015 p_order": (a015.loc["all_auc", "p_order"], "0.174"),
    "A015 NP 乱数0": (a015.loc["all_auc", "NP_seed0"], "0.652"),
}
for k, (v, s) in auto_vals.items():
    got = fmt(v, 3, sign=s.startswith(("+", "−")))
    check(k, got == s, f"保存値 {v:.5f} → {got} / 転記 {s}")
days = a047i.loc[0, "post_days_per_case"]
check("A047 件あたりの日数", f"{days:.1f}" == "24.8", f"保存値 {days}")

# (c) report にあるか
log("== (c) report.md にあるか")
for s in user_in_report:
    check("report(ユーザー):", s in report_text, s)
auto_in_report = [
    "MSK(NP の日を −1、ほかは0): 0.575、p 0.091",
    "NP − MSK +0.077 [−0.043, +0.205]",
    "NP_sort 0.602(p 0.035)",
    "NP − NP_sort +0.051 [+0.020, +0.086]",
    "平均 0.628・SD 0.026、p_order 0.174(乱数0 の NP 0.652)",
    "MSK 24.8日",
]
for s in auto_in_report:
    check("report(自律側):", s in report_text, s)

log(f"== 合計: 一致 {n_ok} / 不一致 {n_ng}")
(OUT_DIR / "check_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
