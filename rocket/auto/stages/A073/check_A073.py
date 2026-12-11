"""A073(AEXP-073): NP_S 系列のまとめの更新版(A063〜A072)のための転記の照合。

A069 の check_A069.py と同じ照合を、A070・A071・A072 を足して行う。新しい計算はしない。
(1) 転記した文字列が auto/stages/A0XX/report.md(無ければ experiments_auto.md の一覧の行)にそのまま現れるか
(2) AUC・p・差・区間・層内 ρ は、保存済みの CSV(summary.csv・diff_bootstrap.csv・maxT.csv・score_feature_rho.csv)の
    値を小数第3位に丸めた値と一致するか(小数第4位で丸めてから第3位に丸めた値と一致するものは「二重の丸め」)
を確かめ、区間の半幅 (上端 - 下端)/2 を計算して表を書き出す。
ユーザーの「次のステップ」45 に当たる値(A071 の NP のスコアと longstretch1 などの相関)は転記しない(レビュー 2026-12-11 §4)。

実行: venv_rocket/Scripts/python auto/stages/A073/check_A073.py (rocket/ から)
出力: auto/outputs/A073/tables.md, check.csv, run_log.txt
"""
import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = AUTO_DIR / "outputs" / "A073"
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


def parse_ci(ci):
    lo_s, hi_s = re.findall(r"[−+]?\d\.\d+", ci)
    return lo_s, hi_s


# (a) 置換ありの判定。(AEXP, 設定, 役割, AUC, p, 区分)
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
    (70, "DTW_S", "主", "0.611", "0.017", "別の手法(1-NN DTW 窓 0.1、A065 と同じ分割・置換)"),
]

# (a') 選択の補正(A072、保存済みの帰無の max-T)。(設定の CSV 名, 役割, 補正後 p, z 版 p)
MAXT = [
    ("NP_S(A063)", "主", "0.003", "0.002"),
    ("NP_L(A063)", "参考", "0.016", "0.018"),
    ("NP_L12(A063)", "参考", "0.011", "0.019"),
    ("NP_S(A065)", "参考", "0.009", "0.007"),
    ("MSK_S(A065)", "参考", "0.169", "0.173"),
    ("SHF_S(A065)", "参考", "0.947", "0.935"),
    ("DTW_S(A070)", "参考", "0.059", "0.054"),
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
    (70, "DTW_S − NP_S", "−0.044", "[−0.147, +0.039]", "point_fold_mean"),
    (70, "EUC_S − NP_S", "−0.135", "[−0.230, −0.046]", "point_fold_mean"),
    (70, "DTW_S − EUC_S", "+0.091", "[−0.032, +0.187]", "point_fold_mean"),
]

# (c-1) A071 の層内 ρ(NP_S・DTW_S の列だけ。NP の列はユーザーの次のステップ45 に当たるので転記しない)
RHO = [
    ("longstretch1", "NP_S_A063", "−0.122 [−0.357, +0.105]"),
    ("longstretch1", "NP_S_A065", "−0.135 [−0.364, +0.094]"),
    ("FirstMin_ac", "NP_S_A063", "+0.156 [−0.106, +0.437]"),
    ("FirstMin_ac", "NP_S_A065", "+0.133 [−0.114, +0.407]"),
    ("G1", "NP_S_A063", "+0.251 [+0.051, +0.440]"),
    ("G1", "NP_S_A065", "+0.245 [+0.041, +0.435]"),
    ("longstretch1", "DTW_S_A070", "−0.245 [−0.461, −0.003]"),
    ("NP_mag_early", "DTW_S_A070", "+0.260 [+0.084, +0.429]"),
]

# (c-2) 記述(置換なし)。(種類, AEXP, 内容, 照合する文字列)
DESC = [
    ("マスク", 63, "NP のイベント 1257個のうち S 467個、S の日 691日(NP の日の23%)、件あたり NP_S の0でない日は平均5.8日(0の件が3)", ["467", "691", "5.8"]),
    ("スコアの相関", 63, "OOF スコアの相関: NP と NP_S 0.075、NP_L と NP_S 0.050", ["0.075", "0.050"]),
    ("スコアの相関", 65, "乱数10〜19・分割20〜39 でも NP と NP_S 0.096", ["0.096"]),
    ("スコアの相関", 64, "灌水なし102件で NP_S_ni と NP_ni 0.181", ["0.181"]),
    ("スコアの相関", 70, "DTW_S と NP_S(MiniRocket)0.160、DTW_S と EUC_S 0.394", ["0.160", "0.394"]),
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
    ("手法", 70, "1-NN の fold の AUC の SD 0.138、0.5 未満の fold は 100 中22", ["0.138", "100 中22"]),
    ("選択の補正", 72, "A063 の族の置換ごとの最大 M の95%点 0.599、NP_S 0.670 以上の M は1000回中2回", ["0.599", "1000回中2回"]),
    ("選択の補正", 72, "帰無の AUC の相関: NP_L と NP_L12 0.81、NP_S とほかの2つ 0.04・0.05", ["0.81", "0.04・0.05"]),
]

lines = []
lines.append("## (a) 置換ありの判定(NP_S 系列、市町村×年の中の置換1000回)\n")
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
n_perm = len(PERM)
lines.append(f"\n置換ありの p: {n_perm} 個、p < 0.05: {n_lt} 個(保存値の p で数えた)\n")

lines.append("## (a') 選択の補正(AEXP-072、保存済みの帰無の single-step max-T)\n")
lines.append("| 族 | 設定 | 役割 | 補正前 p | max-T p | z 版 p | 文字列 | 保存値 |")
lines.append("|---|---|---|---|---|---|---|---|")
mrows = {r["config"]: r for r in read_csv(72, "maxT.csv")}
for cfg, role, pm, pz in MAXT:
    r = mrows[cfg]
    w1, n1 = record(72, pm, float(r["p_maxT_auc"]))
    w2, n2 = record(72, pz, float(r["p_maxT_z"]))
    s_str = "/".join(sorted({w1, w2}))
    s_num = "/".join(sorted({n1, n2}))
    lines.append(f"| {r['family']} | {cfg} | {role} | {float(r['p_unadj']):.3f} | {pm} | {pz} | {s_str} | {s_num} |")

lines.append("\n## (b) 差(市町村単位のクラスターブートストラップ2000回の95%区間)\n")
lines.append("| AEXP | 比較 | 差 | 95%区間 | 半幅 | 区間 | 文字列 | 保存値 |")
lines.append("|---|---|---|---|---|---|---|---|")
for a, comp, d, ci, col in DIFF:
    rows = {r["comparison"]: r for r in read_csv(a, "diff_bootstrap.csv")}
    r = rows[comp]
    lo_s, hi_s = parse_ci(ci)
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

lines.append("\n## (c-1) 段階46 の特徴量との層内 ρ(AEXP-071、NP_S・DTW_S の列だけ)\n")
lines.append("| 特徴量 | スコア | ρ [95%区間] | 区間 | 文字列 | 保存値 |")
lines.append("|---|---|---|---|---|---|")
rrows = {(r["feature"], r["score"]): r for r in read_csv(71, "score_feature_rho.csv")}
for feat, sc, txt in RHO:
    r = rrows[(feat, sc)]
    pt = txt.split(" ")[0]
    lo_s, hi_s = parse_ci(txt[len(pt):])
    w, _ = record(71, txt)
    n0 = check_num(pt, float(r["rho_group_mean"]))
    checks.append((71, f"{txt} の点推定", "—", n0))
    nl = check_num(lo_s, float(r["ci_lo"]))
    nh = check_num(hi_s, float(r["ci_hi"]))
    checks.append((71, f"{txt} の下端", "—", nl))
    checks.append((71, f"{txt} の上端", "—", nh))
    lo, hi = to_float(lo_s), to_float(hi_s)
    pos = "0より上" if lo > 0 else ("0より下" if hi < 0 else "0を含む")
    lines.append(f"| {feat} | {sc} | {txt} | {pos} | {w} | {'/'.join(sorted({n0, nl, nh}))} |")

lines.append("\n## (c-2) 記述(置換なし)\n")
lines.append("| 種類 | AEXP | 内容 | 文字列 |")
lines.append("|---|---|---|---|")
for kind, a, text, vals in DESC:
    ws = [record(a, v)[0] for v in vals]
    lines.append(f"| {kind} | AEXP-{a:03d} | {text} | {'/'.join(sorted(set(ws)))} |")

cum_ok = "| 置換ありの設定の数(累計) | 126 |" in EXP_TEXT and "| そのうち補正前 p < 0.05 | 78 |" in EXP_TEXT
lines.append(f"\n累計の表(experiments_auto.md)が 126 / 78 であること: {'確認' if cum_ok else '不一致'}")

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
    f"置換ありの p {n_perm} 個、p < 0.05 {n_lt} 個。累計の表 126 / 78: {'確認' if cum_ok else '不一致'}"
)
print(summary)
odd = [c for c in checks if c[2] not in ("report", "—") or c[3] not in ("一致", "—")]
for c in odd:
    print("  ", c)
(OUT_DIR / "run_log.txt").write_text(summary + "\n" + "\n".join(str(c) for c in odd) + "\n", encoding="utf-8")
