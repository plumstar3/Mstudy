"""A084: 記述のみ(置換なし)の段階の棚卸し(計算なし、Q-103)。

experiments_auto.md の一覧の表から、累計の表の「記述のみ」に挙がった22個の行を
機械的に取り出し、事前 / 事後・主指標・読み方の番号・計算なしか・結果の欄の「事後」の有無を
auto/outputs/A084/desc_stages.csv に書く。学習・置換・スコアの読み直しはしない。
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
EXP_MD = AUTO_DIR / "experiments_auto.md"
OUT_DIR = AUTO_DIR / "outputs" / "A084"

TARGET = ["013", "018", "019", "020", "021", "029", "058", "060", "061", "062", "067",
          "068", "069", "071", "073", "076", "078", "079", "080", "081", "082", "083"]
NO_CALC = {"062", "069", "073", "076", "079", "083"}


def main():
    lines = EXP_MD.read_text(encoding="utf-8").splitlines()

    # 累計の表の「記述のみ」の行と照合する
    desc_line = [l for l in lines if l.startswith("| 記述のみ(置換なし)の実験 |")]
    assert len(desc_line) == 1, "記述のみの行が1つでない"
    listed = re.findall(r"AEXP-(\d{3})", desc_line[0])
    listed += re.findall(r"・(\d{3})", desc_line[0].split("(累計")[0])
    # A084 自身(記録の後で累計の表に足した)は対象に入れない
    listed = sorted(set(listed) - {"084"})
    assert listed == sorted(TARGET), f"累計の表と対象が違う: {listed}"
    no_calc_note = re.search(r"。(\d{3}(?:・\d{3})*) は計算なし", desc_line[0])
    assert no_calc_note is not None
    assert set(no_calc_note.group(1).split("・")) - {"084"} == NO_CALC, "計算なしの注と違う"

    # 一覧の表の行(| AEXP-XXX | AXXX | 日付 | 概要 | 事前 / 事後 | 主指標 | 結果 |)
    rows = {}
    for l in lines:
        m = re.match(r"^\| AEXP-(\d{3}) \|", l)
        if not m:
            continue
        cells = [c.strip() for c in l.strip().strip("|").split(" | ")]
        assert len(cells) == 7, f"AEXP-{m.group(1)} の列の数が7でない: {len(cells)}"
        assert m.group(1) not in rows, f"AEXP-{m.group(1)} が重複"
        rows[m.group(1)] = cells

    out = []
    for k in TARGET:
        assert k in rows, f"AEXP-{k} が一覧に無い"
        _id, stage, date, summary, prepost, metric, result = rows[k]
        if "事後" in prepost and "探索" in prepost:
            cls = "事後"
        elif "事前に決定" in prepost or "計算の前に記入" in prepost:
            cls = "事前"
        else:
            cls = "その他"
        readings = sorted(set(re.findall(r"読み方(\d)", result)))
        out.append({
            "aexp": f"AEXP-{k}", "stage": stage, "date": date,
            "prepost_class": cls, "prepost": prepost,
            "judged": "判定なし" not in prepost and "判定なし" not in metric and len(readings) > 0,
            "readings": "・".join(readings),
            "no_calc": k in NO_CALC,
            "posthoc_in_result": "事後" in result,
            "metric": metric,
        })
    df = pd.DataFrame(out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "desc_stages.csv", index=False, encoding="utf-8-sig")

    print("件数", len(df), "重複", df["aexp"].duplicated().sum())
    print("計算なし", int(df["no_calc"].sum()))
    print(df["prepost_class"].value_counts().to_string())
    print("判定あり(読み方の番号あり)", int(df["judged"].sum()))
    print("結果に「事後」あり", int(df["posthoc_in_result"].sum()))
    rd = df.loc[df["readings"] != "", "readings"].value_counts()
    print("読み方の番号\n" + rd.to_string())
    print(df[["aexp", "date", "prepost_class", "judged", "readings", "no_calc",
              "posthoc_in_result"]].to_string(index=False))
    summ = pd.DataFrame([
        {"item": "対象の段階", "n": len(df)},
        {"item": "計算なし", "n": int(df["no_calc"].sum())},
        {"item": "事前", "n": int((df["prepost_class"] == "事前").sum())},
        {"item": "事後", "n": int((df["prepost_class"] == "事後").sum())},
        {"item": "その他", "n": int((df["prepost_class"] == "その他").sum())},
        {"item": "判定あり", "n": int(df["judged"].sum())},
        {"item": "結果に事後あり", "n": int(df["posthoc_in_result"].sum())},
    ])
    summ.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
