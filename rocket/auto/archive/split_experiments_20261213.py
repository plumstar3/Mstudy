"""experiments_auto.md の AEXP の本文のうち古いもの(AEXP-066〜047)を archive の末尾へ移す
(レビュー 2026-12-13 §6-2、Q-096。手順は 2026-12-07 の split_records.py と同じ)。

内容は1字も変えずに行を移すだけ。累計の比較数・一覧の表は残し、本文は新しい10件
(AEXP-076〜067)だけ残す。移す前後で、元の行がすべて残す側か archive 側のどちらかに
1回ずつあること(行の多重集合と順番)、archive の既存の部分が変わっていないことを確かめる。
一度だけ実行する(archive に区切りの行が既にあれば止まる)。元のファイルは logs/ に控える。
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parent.parent
EX = AUTO_DIR / "experiments_auto.md"
EX_ARCH = AUTO_DIR / "archive" / "experiments_auto_archive.md"
BACKUPS = {
    EX: AUTO_DIR / "logs" / "experiments_auto_before_archive_20261213.md",
    EX_ARCH: AUTO_DIR / "logs" / "experiments_auto_archive_before_20261213.md",
}

# archive に足す行(元に無い行。照合のときは除く)
SEP = "<!-- 以下: 2026-12-13 に auto/experiments_auto.md から移した AEXP-066〜047(Q-096) -->"
ADDED = ["", SEP, ""]
KEEP_IDS = list(range(76, 66, -1))   # 残す本文
MOVE_IDS = list(range(66, 46, -1))   # 移す本文


def read_lines(p):
    text = p.read_text(encoding="utf-8")
    assert "\r\n" not in text, f"{p} は CRLF"
    return text.split("\n")


def write_lines(p, lines):
    p.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def find(lines, prefix, start=0):
    for i in range(start, len(lines)):
        if lines[i].startswith(prefix):
            return i
    raise ValueError(prefix)


def aexp_ids(lines):
    return [int(m.group(1)) for s in lines if (m := re.match(r"## AEXP-(\d+):", s))]


def main():
    A0 = read_lines(EX_ARCH)
    if SEP in A0:
        sys.exit("archive に区切りの行が既にある。二重に移さないため止める")
    for p, b in BACKUPS.items():
        if b.exists():
            sys.exit(f"控え {b.name} が既にある。止める")
        b.write_bytes(p.read_bytes())

    L = read_lines(EX)
    i_first_move = find(L, "## AEXP-066:")
    i_tmpl = find(L, "<!-- ここから下にコピーして使う")
    assert aexp_ids(L[:i_first_move]) == KEEP_IDS, aexp_ids(L[:i_first_move])
    moved = L[i_first_move:i_tmpl]
    assert aexp_ids(moved) == MOVE_IDS, aexp_ids(moved)
    keep = [not (i_first_move <= i < i_tmpl) for i in range(len(L))]
    kept = [s for s, k in zip(L, keep) if k]
    arch = A0 + ADDED + moved

    # 照合: 元の行 = 残す + 移す(多重集合・行数・順番)、archive の既存部分は不変
    assert Counter(L) == Counter(kept) + Counter(moved)
    assert len(L) == len(kept) + len(moved)
    assert kept == [s for s, k in zip(L, keep) if k]
    assert moved == [s for s, k in zip(L, keep) if not k]
    assert arch[:len(A0)] == A0 and arch[len(A0) + len(ADDED):] == moved
    # 累計・一覧の表が残す側にあること
    for head in ("## 累計の比較数", "## 一覧"):
        assert any(s.startswith(head) for s in kept), head

    write_lines(EX_ARCH, arch)
    write_lines(EX, kept)

    # 書き出したファイルを読み直して、もう一度照合する
    ka, kb = read_lines(EX), read_lines(EX_ARCH)
    assert ka == kept and kb == arch
    rebuilt = ka[:i_first_move] + kb[len(A0) + len(ADDED):] + ka[i_first_move:]
    assert rebuilt == L
    assert BACKUPS[EX].read_bytes() == "\n".join(L).encode("utf-8")
    print(f"experiments_auto.md: 元 {len(L)} 行 = 残す {len(kept)} + 移す {len(moved)}")
    print(f"archive: 元 {len(A0)} 行 + 足した {len(ADDED)} 行 + 移した {len(moved)} 行 = {len(kb)} 行")
    print(f"残した本文: AEXP-{KEEP_IDS[0]:03d}〜{KEEP_IDS[-1]:03d}、移した本文: AEXP-{MOVE_IDS[0]:03d}〜{MOVE_IDS[-1]:03d}")
    print(f"サイズ: {EX.name} {EX.stat().st_size} バイト、{EX_ARCH.name} {EX_ARCH.stat().st_size} バイト")


if __name__ == "__main__":
    main()
