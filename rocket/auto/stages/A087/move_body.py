"""experiments_auto.md の AEXP-087 の本文を AEXP-086 の本文の前へ移す(新しいものを上に)。内容は変えない。"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
P = Path(__file__).resolve().parents[2] / "experiments_auto.md"
text = P.read_text(encoding="utf-8")
h87 = "## AEXP-087: v2 の1時間値の2016年はすでに量子化されているか(ラベルを使わない記述)\n"
h86 = "## AEXP-086: 2016年の値の丸めが Δθ・N・NP・雨の日の判定に与える影響(ラベルを使わない記述)\n"
assert text.count(h87) == 1 and text.count(h86) == 1
i87 = text.index(h87)
end87 = text.index("\n---\n", i87) + len("\n---\n")
block = text[i87:end87]           # "## AEXP-087 ... ---\n"
rest = text[:i87] + text[end87:]
# 移した後に元の位置に空行が2つ続くのを1つに
rest = rest.replace("---\n\n\n## AEXP-085", "---\n\n## AEXP-085")
i86 = rest.index(h86)
new = rest[:i86] + block + "\n" + rest[i86:]
assert sorted(new.splitlines()) == sorted(text.splitlines()) or len(new.splitlines()) == len(text.splitlines())
P.write_text(new, encoding="utf-8")
print("lines", len(text.splitlines()), "->", len(new.splitlines()))
