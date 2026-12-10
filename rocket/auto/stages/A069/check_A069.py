"""A069(AEXP-069): NP_S 系列(A063〜A068)のまとめのための転記の照合。

新しい計算はしない。各段階の report.md から転記した数値について、
(1) 文字列が auto/stages/A0XX/report.md(無ければ experiments_auto.md の一覧の行)にそのまま現れるか、
(2) 置換の AUC・p と差の点推定・区間は、保存済みの auto/outputs/A0XX/summary.csv・diff_bootstrap.csv の値を
    小数第3位に丸めた値と一致するか(小数第4位で丸めてから第3位に丸めた値と一致するものは「二重の丸め」と書く)
を確かめ、区間の半幅 (上端 - 下端)/2 を計算して表を書き出す。

実行: venv_rocket/Scripts/python auto/stages/A069/check_A069.py (rocket/ から)
出力: auto/outputs/A069/tables.md, check.csv, run_log.txt
"""
import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = AUTO_DIR / "outputs" / "A069"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXP_TEXT = (AUTO_DIR / "experiments_auto.md").read_text(encoding="utf-8")


def exp_row(aexp):
    for line in EXP_TEXT.splitlines():
        if line.startswith(f"| AEXP-{aexp:03d} |"):
            return line
    return ""


def report_text(aexp):
    p = AUTO_DIR / "stages" / f"A{aexp:03d}" / "report.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def to_float(s):
    return float(s.replace("−", "-").replace("+", ""))


def rnd(x, nd):
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def read_csv(aexp, name):
    with open(AUTO_DIR / "outputs" / f"A{aexp:03d}" / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


checks = []  # (aexp, 値, 文字列の照合, 数値の照合)


def check_str(aexp, s):
    if s in report_text(aexp):
        return "report"
    if s in exp_row(aexp):
        return "一覧"
    return "照合できず"


def check_num(s, x):
    """転記した文字列 s と保存値 x を比べる"""
    v = to_float(s)
    if rnd(x, 3) == v:
        return "一致"
    if rnd(rnd(x, 4), 3) == v:
        return "二重の丸め"
    return f"不一致({x:.5f})"


def record(aexp, s, x=None):
    w = check_str(aexp, s)
    n = check_num(s, x) if x is not None else "—"
    checks.append((aexp, s, w, n))
    return w, n


# (a) 置換ありの判定(NP_S 系列の全部)。(AEXP, 設定, 役割, AUC, p, 区分)
PERM = [
    (63, "NP_L", "主", "0.626", "0.011", "NP の部分"),
    (63, "NP_S", "主", "0.670", "0.001", "NP の部分"),
    (63, "NP_L12", "参考", "0.630", "0.009", "NP の部分"),
    (64, "NP_S_ni", "主", "0.601", "0.033", "NP_S の部分集合(灌水なし102件)"),
    (65, "NP_S", "主", "0.655", "0.001", "NP_S の再確認(乱数10〜19・分割20〜39)"),
    (65, "MSK_S", "参考", "0.583", "0.049", "対照(位置と数だけ)"),
    (65, "SHF_S", "参考", "0.478", "0.638", "対照(位置を壊す、並べ替え1回)"),
    (65, "CNT", "参考", "0.517", "0.382", "対照(数だけ + LR)"),
    (66, "LS2", "主", "0.681", "0.001", "NP_L と NP_S の組み合わせ(事後)"),
    (66, "LSsum", "参考", "0.692", "0.001", "同 決定関数の和(事後)"),
]

# (b) 差(市町村単位のクラスターブートストラップ2000回)。(AEXP, 比較, 点推定, 区間, 点推定の列)
DIFF = [
    (63, "NP_S − NP", "+0.018", "[−0.123, +0.127]", "point_fold_mean"),
    (63, "NP_L − NP", "−0.026", "[−0.064, +0.020]", "point_fold_mean"),
    (63, "NP_L − NP_S", "−0.044", "[−0.150, +0.109]", "point_fold_mean"),
    (64, "NP_S_ni − NP_ni", "−0.022", "[−0.126, +0.099]", "point_pooled_pairs"),
    (65, "NP_S − NP", "+0.004", "[−0.097, +0.108]", "point_fold_mean"),
    (65, "NP_S − CNT", "+0.138", "[+0.039, +0.226]", "point_fold_mean"),
    (65, "NP_S − MSK_S", "+0.072", "[+0.014, +0.156]", "point_fold_mean"),
    (65, "NP_S − SHF_S", "+0.177", "[+0.080, +0.239]", "point_fold_mean"),
    (65, "MSK_S − CNT", "+0.066", "[−0.048, +0.155]", "point_fold_mean"),
    (66, "LS2 − NP", "+0.029", "[−0.045, +0.090]", "point_fold_mean"),
    (66, "LSsum − NP", "+0.039", "[−0.024, +0.104]", "point_fold_mean"),
    (66, "LS2 − NP_S", "+0.011", "[−0.055, +0.086]", "point_fold_mean"),
    (66, "LS2 − NP_L", "+0.055", "[−0.034, +0.117]", "point_fold_mean"),
    (66, "LSsum − LS2", "+0.010", "[−0.007, +0.040]", "point_fold_mean"),
]

# (c) 記述(置換なし)。(種類, AEXP, 内容, 照合する文字列)
DESC = [
    ("マスク", 63, "NP のイベント 1257個のうち S 467個、S の日 691日(NP の日の23%)、件あたり NP_S の0でない日は平均5.8日(0の件が3)", ["467", "691", "5.8"]),
    ("スコアの相関", 63, "OOF スコアの相関: NP と NP_S 0.075、NP_L と NP_S 0.050", ["0.075", "0.050"]),
    ("スコアの相関", 65, "乱数10〜19・分割20〜39 でも NP と NP_S 0.096", ["0.096"]),
    ("スコアの相関", 64, "灌水なし102件で NP_S_ni と NP_ni 0.181", ["0.181"]),
    ("alpha", 63, "alpha が上限に張り付く割合: NP_S 0.01、NP_L 0.34、NP_L12 0.76", ["1%", "34%", "76%"]),
    ("alpha", 65, "同 NP_S 0.03、MSK_S 0.92、SHF_S 0.96", ["0.03", "0.92", "0.96"]),
    ("数", 65, "S イベントの数 / S の日数の平均: 多収 3.74 / 5.61、低収 4.05 / 5.92", ["3.74", "5.61", "4.05", "5.92"]),
    ("灌水", 64, "S イベントの数: 灌水あり 2.56・なし 4.13(灌水ありの方が少ない)", ["2.56", "4.13"]),
    ("灌水", 64, "S の次の上昇の日に降水なし: 灌水あり 0.022(46個中1個)・なし 0.002(421個中1個)", ["0.022", "0.002"]),
    ("灌水", 64, "全件モデルの灌水ありを含むペア NP 0.714・NP_S 0.696、灌水なしどうし 0.623・0.637(集中の基準は満たさない)", ["0.714", "0.696", "0.623", "0.637"]),
    ("灌水", 64, "NP_S_ni と NP_ni の p が 0.05 の両側に分かれたのは帰無の95%点の違い(0.586 / 0.601)", ["0.586 / 0.601"]),
    ("時期", 67, "S の減少の和 / 10日の多収 − 低収: W1 +0.0039 [−0.0014, +0.0105]", ["+0.0039 [−0.0014, +0.0105]"]),
    ("時期", 67, "同 W2 −0.0043 [−0.0076, −0.0001](差が最大、上端は0にほぼ接する)", ["−0.0043 [−0.0076, −0.0001]"]),
    ("時期", 67, "同 W3 +0.0029 [−0.0029, +0.0080]", ["+0.0029 [−0.0029, +0.0080]"]),
    ("時期", 67, "W2 のスコアとの層内 ρ −0.180 / −0.151(A063 / A065、3窓で最大)", ["−0.180 / −0.151"]),
    ("時期", 67, "W2 の1日あたりの減少 +0.0007 [−0.0043, +0.0065]、S イベントの数 +0.108 [−0.025, +0.248](どちらも区別できず)", ["+0.0007 [−0.0043, +0.0065]", "+0.108 [−0.025, +0.248]"]),
    ("反応のしやすさ", 68, "NP_S のスコアと反応率 RR_1 の層内 ρ −0.045 [−0.269, +0.175](A065 の組 −0.052)", ["−0.045 [−0.269, +0.175]", "−0.052"]),
    ("反応のしやすさ", 68, "NP のスコアと RR_1 の層内 ρ +0.143 [−0.061, +0.328](A065 の組 +0.150)", ["+0.143 [−0.061, +0.328]", "+0.150"]),
    ("反応のしやすさ", 68, "|ρ(NP_S)| − |ρ(NP)|(RR_1)−0.098 [−0.415, +0.230]", ["−0.098 [−0.415, +0.230]"]),
    ("反応のしやすさ", 68, "参考 RR_5: NP +0.451 [+0.255, +0.612]、NP_S +0.091、差 −0.360 [−0.600, −0.143]", ["+0.451 [+0.255, +0.612]", "+0.091", "−0.360 [−0.600, −0.143]"]),
    ("反応のしやすさ", 68, "ラベルなし: frac_S と RR_1 の層内 ρ +0.426(反応しやすい圃場ほど S が多い)", ["+0.426"]),
    ("反応のしやすさ", 68, "RR_1 の多収 − 低収 −0.011 [−0.040, +0.021](区別できず)", ["−0.011", "[−0.040, +0.021]"]),
    ("降水", 68, "≥ 1 mm の日の並びが集団の1件目と同じ件の割合 0.418(APCPRA は集団の中でも完全には共通でない)", ["0.418"]),
]

lines = []
summ = {}
lines.append("## (a) 置換ありの判定(NP_S 系列の全部、市町村×年の中の置換1000回)\n")
lines.append("| AEXP | 設定 | 役割 | 区分 | AUC | p | p < 0.05 | 文字列 | 保存値 |")
lines.append("|---|---|---|---|---|---|---|---|---|")
n_lt = 0
for a, cfg, role, auc, p, kind in PERM:
    rows = {r["config"]: r for r in read_csv(a, "summary.csv")}
    r = rows[cfg]
    wa, na = record(a, auc, float(r["auc"]))
    wp, np_ = record(a, p, float(r["p"]))
    lt = float(r["p"]) < 0.05
    n_lt += lt
    s_str = wa if wa == wp else f"{wa}/{wp}"
    s_num = na if na == np_ else f"{na}/{np_}"
    lines.append(f"| AEXP-{a:03d} | {cfg} | {role} | {kind} | {auc} | {p} | {'はい' if lt else 'いいえ'} | {s_str} | {s_num} |")
summ["perm"] = (len(PERM), n_lt)
lines.append(f"\n置換ありの p: {len(PERM)} 個、p < 0.05: {n_lt} 個(保存値の p で数えた)\n")

lines.append("## (b) 差(市町村単位のクラスターブートストラップ2000回の95%区間)\n")
lines.append("| AEXP | 比較 | 差 | 95%区間 | 半幅 | 区間 | 文字列 | 保存値 |")
lines.append("|---|---|---|---|---|---|---|---|")
for a, comp, d, ci, col in DIFF:
    rows = {r["comparison"]: r for r in read_csv(a, "diff_bootstrap.csv")}
    r = rows[comp]
    lo_s, hi_s = re.findall(r"[−+]?\d\.\d+", ci)
    ws = [record(a, d, float(r[col])), record(a, ci)]
    nl = check_num(lo_s, float(r["boot_q025"]))
    nh = check_num(hi_s, float(r["boot_q975"]))
    checks.append((a, f"{ci} の下端", "—", nl))
    checks.append((a, f"{ci} の上端", "—", nh))
    lo, hi = to_float(lo_s), to_float(hi_s)
    pos = "0より上" if lo > 0 else ("0より下" if hi < 0 else "0を含む")
    s_str = "/".join(sorted({w for w, _ in ws}))
    s_num = "/".join(sorted({ws[0][1], nl, nh}))
    lines.append(f"| AEXP-{a:03d} | {comp} | {d} | {ci} | {(hi - lo) / 2:.3f} | {pos} | {s_str} | {s_num} |")

lines.append("\n## (c) 記述(置換なし)\n")
lines.append("| 種類 | AEXP | 内容 | 文字列 |")
lines.append("|---|---|---|---|")
for kind, a, text, vals in DESC:
    ws = [record(a, v)[0] for v in vals]
    lines.append(f"| {kind} | AEXP-{a:03d} | {text} | {'/'.join(sorted(set(ws)))} |")

# 累計の数の確認
cum_ok = "| 置換ありの設定の数(累計) | 124 |" in EXP_TEXT and "| そのうち補正前 p < 0.05 | 76 |" in EXP_TEXT
lines.append(f"\n累計の表(experiments_auto.md)が 124 / 76 であること: {'確認' if cum_ok else '不一致'}")

(OUT_DIR / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
with open(OUT_DIR / "check.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["aexp", "value", "string_found_in", "numeric_check"])
    w.writerows(checks)

str_checks = [c for c in checks if c[2] != "—"]
num_checks = [c for c in checks if c[3] != "—"]
cnt = lambda xs, k, i: sum(1 for c in xs if c[i] == k)
summary = (
    f"文字列の照合 {len(str_checks)} 個: report で一致 {cnt(str_checks, 'report', 2)}、一覧の行だけ {cnt(str_checks, '一覧', 2)}、"
    f"照合できず {cnt(str_checks, '照合できず', 2)}\n"
    f"保存値との照合 {len(num_checks)} 個: 一致 {cnt(num_checks, '一致', 3)}、二重の丸め {cnt(num_checks, '二重の丸め', 3)}、"
    f"不一致 {sum(1 for c in num_checks if c[3].startswith('不一致'))}\n"
    f"置換ありの p {summ['perm'][0]} 個、p < 0.05 {summ['perm'][1]} 個。累計の表 124 / 76: {'確認' if cum_ok else '不一致'}"
)
print(summary)
odd = [c for c in checks if c[2] not in ("report", "—") or c[3] not in ("一致", "—")]
for c in odd:
    print("  ", c)
(OUT_DIR / "run_log.txt").write_text(summary + "\n" + "\n".join(str(c) for c in odd) + "\n", encoding="utf-8")
