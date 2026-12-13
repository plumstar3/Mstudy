"""split_experiments_20261213.py の結果を、改行を変換せずに読み直して照合する。

split_experiments_20261213.py は read_text(改行を \\n に変換)で読んだため、元の CRLF を
検出できず、最後の控えとのバイト比較で止まった(ファイルの書き出しは済んでいた)。
ここでは改行の違い(CRLF / LF)だけを除いて、元の行と新しい行が1字も違わないことを確かめる。
"""
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parent.parent
EX = AUTO_DIR / "experiments_auto.md"
EX_ARCH = AUTO_DIR / "archive" / "experiments_auto_archive.md"
B_EX = AUTO_DIR / "logs" / "experiments_auto_before_archive_20261213.md"
B_ARCH = AUTO_DIR / "logs" / "experiments_auto_archive_before_20261213.md"
SEP = "<!-- 以下: 2026-12-13 に auto/experiments_auto.md から移した AEXP-066〜047(Q-096) -->"
ADDED = ["", SEP, ""]


def raw_lines(p):
    b = p.read_bytes()
    t = b.decode("utf-8")
    n_crlf = t.count("\r\n")
    assert t.replace("\r\n", "").count("\r") == 0, f"{p.name} に単独の CR"
    return t.replace("\r\n", "\n").split("\n"), n_crlf


L, c1 = raw_lines(B_EX)
A0, c2 = raw_lines(B_ARCH)
K, c3 = raw_lines(EX)
A1, c4 = raw_lines(EX_ARCH)
print(f"CRLF の数: 元 {c1}、元 archive {c2}、新 {c3}、新 archive {c4}")

assert A1[:len(A0)] == A0, "archive の既存部分が変わった"
assert A1[len(A0):len(A0) + len(ADDED)] == ADDED
moved = A1[len(A0) + len(ADDED):]
i = L.index(moved[0])
assert L[i:i + len(moved)] == moved, "移した部分が元の連続した行と違う"
assert K == L[:i] + L[i + len(moved):], "残した部分が元と違う"
assert Counter(L) == Counter(K) + Counter(moved) and len(L) == len(K) + len(moved)
print(f"元 {len(L)} 行 = 残す {len(K)} + 移す {len(moved)}(元の {i + 1} 行目から)")
print(f"archive: 元 {len(A0)} + 足した {len(ADDED)} + 移した {len(moved)} = {len(A1)} 行")
print(f"サイズ: {EX.name} {EX.stat().st_size} バイト、{EX_ARCH.name} {EX_ARCH.stat().st_size} バイト")
print("照合: すべて一致(改行コードの違いのみ)")
