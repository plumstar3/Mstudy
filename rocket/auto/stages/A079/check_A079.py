"""A079: 120件で評価した置換ありの設定の棚卸し(計算なし、転記の照合だけ)。

- counts_auto.csv: AEXP ごとの置換ありの設定の数(手で転記)。
  (1) 区分ごとの数の和が n・sig と一致するか
  (2) 全体の和が experiments_auto.md の累計(132 / 80)と一致するか
  (3) 各 AEXP の本文の「置換あり」「累計」「比較の数」の行に、n と sig の数字が出てくるか
      (本文に行が無い AEXP-065・066 は、累計の表の内訳の行の記述で照合する)
- counts_user.csv: ユーザーの EXP-048〜057 の数。quote の文字列が docs/experiments.md にあるか
結果は outputs/A079/ に書き出す。ユーザーのファイルは読むだけ。
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
AUTO_DIR = HERE.parents[1]
ROCKET_DIR = AUTO_DIR.parent
OUT = AUTO_DIR / "outputs" / "A079"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from extract_counts import bodies  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(("OK   " if cond else "NG   ") + msg)
    ok &= bool(cond)


# ---- 自律側 ----
a = pd.read_csv(HERE / "counts_auto.csv", encoding="utf-8")
for _, r in a.iterrows():
    check(r.n_a + r.n_b + r.n_c + r.n_d == r.n and r.sig_a + r.sig_b + r.sig_c + r.sig_d == r.sig,
          f"{r.aexp} 区分の和 {r.n}/{r.sig}")
    check(r.sig <= r.n, f"{r.aexp} sig <= n")

exp_text = (AUTO_DIR / "experiments_auto.md").read_text(encoding="utf-8")
m_n = re.search(r"置換ありの設定の数\(累計\) \| (\d+)", exp_text)
m_s = re.search(r"そのうち補正前 p < 0\.05 \| (\d+)", exp_text)
cum_n, cum_s = int(m_n.group(1)), int(m_s.group(1))
check(a.n.sum() == cum_n and a.sig.sum() == cum_s,
      f"自律側の和 {a.n.sum()} / {a.sig.sum()} と累計 {cum_n} / {cum_s}")

# 内訳の2行の数(再確認 41 / 33、新しい仮説 91 / 47)
m_rc = re.search(r"\| (\d+) 設定 / p < 0\.05 は (\d+) \|", exp_text)
rows = re.findall(r"\| (\d+) 設定 / p < 0\.05 は (\d+)", exp_text)
print("内訳の行:", rows)

b = bodies()
breakdown = "\n".join(l for l in exp_text.splitlines()[:20] if l.startswith("| 内訳"))
for _, r in a.iterrows():
    lines = [l for l in b.get(r.aexp, []) if ("置換あり" in l or "比較の数" in l or "累計に入れる" in l)]
    txt = " ".join(lines)
    if txt:
        nums = set(re.findall(r"\d+", txt))
        check(str(r.n) in nums and str(r.sig) in nums, f"{r.aexp} 本文の行に {r.n} と {r.sig}")
    else:
        hit = r.aexp in breakdown
        check(hit, f"{r.aexp} 本文に行なし → 累計の表の内訳に名前があるか(数は手で照合)")

# 区分ごと・行ごとの和
summ = pd.DataFrame({
    "区分": ["(a) 120件の全件・主の分割", "(b) 120件の部分集合", "(c) 120件の中の年をまたぐ評価", "(d) 120件 + 学習だけに足した件", "計"],
    "設定の数": [a.n_a.sum(), a.n_b.sum(), a.n_c.sum(), a.n_d.sum(), a.n.sum()],
    "p < 0.05": [a.sig_a.sum(), a.sig_b.sum(), a.sig_c.sum(), a.sig_d.sum(), a.sig.sum()],
})
print(summ.to_string(index=False))
summ.to_csv(OUT / "summary_auto_by_set.csv", index=False, encoding="utf-8-sig")
print("AEXP の数(置換あり):", len(a))

# ---- ユーザー側 ----
u = pd.read_csv(HERE / "counts_user.csv", encoding="utf-8")
user_text = (ROCKET_DIR / "docs" / "experiments.md").read_text(encoding="utf-8")
for _, r in u.iterrows():
    check(r.quote in user_text, f"{r.exp} の引用が docs/experiments.md にある: {r.quote}")
    check(f"## {r.exp}:" in user_text, f"{r.exp} の見出しがある")
u_in = u[u.in_120 == 1]
u_stated = u_in[u_in.source == "本文の記載"]
u_table = u_in[u_in.source == "表から数えた"]
print(f"ユーザー側 120件(EXP-048〜055・057): {u_in.n.sum()} / {u_in.sig.sum()}"
      f"(本文の記載 {u_stated.n.sum()} / {u_stated.sig.sum()}、表から数えた {u_table.n.sum()} / {u_table.sig.sum()})")
rev = u[u.exp.isin(["EXP-052", "EXP-053", "EXP-054", "EXP-055", "EXP-057"])]
check(rev.n.sum() == 138, f"レビュー §2 の EXP-052〜055・057 の和 138 と一致: {rev.n.sum()}")
out = u[u.in_120 == 0]
print(f"120件の外(EXP-056): {out.n.sum()} / {out.sig.sum()}")

tot = pd.DataFrame({
    "側": ["自律側(AEXP-001〜078)", "ユーザー側 EXP-048〜055・057(本文の記載)", "ユーザー側 EXP-048・049・051(表から数えた)", "計(同じ120件と部分集合)", "参考: EXP-056(120件の外)"],
    "設定の数": [a.n.sum(), u_stated.n.sum(), u_table.n.sum(), a.n.sum() + u_in.n.sum(), out.n.sum()],
    "p < 0.05": [a.sig.sum(), u_stated.sig.sum(), u_table.sig.sum(), a.sig.sum() + u_in.sig.sum(), out.sig.sum()],
})
print(tot.to_string(index=False))
tot.to_csv(OUT / "summary_total.csv", index=False, encoding="utf-8-sig")

print("全体の照合:", "すべて一致" if ok else "不一致あり")
