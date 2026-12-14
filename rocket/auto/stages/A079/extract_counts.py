"""A079: 各 AEXP の本文から、置換ありの p の数を書いた行を取り出して表示する(読むだけ)。

experiments_auto.md と archive/experiments_auto_archive.md の本文を AEXP ごとに分け、
「置換あり」を含む行を出す。棚卸しの表(counts_auto.csv)を手で作るときの照合用。
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
FILES = [AUTO_DIR / "experiments_auto.md", AUTO_DIR / "archive" / "experiments_auto_archive.md"]


def bodies():
    out = {}
    for f in FILES:
        cur = None
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^## (AEXP-\d{3})", line)
            if m:
                cur = m.group(1)
                out.setdefault(cur, [])
                continue
            if line.startswith("## "):
                cur = None
            if cur:
                out[cur].append(line)
    return out


if __name__ == "__main__":
    b = bodies()
    for k in sorted(b):
        hits = [l.strip() for l in b[k] if "置換あり" in l or "累計" in l]
        print(f"### {k}")
        for h in hits:
            print("  ", h[:400])
