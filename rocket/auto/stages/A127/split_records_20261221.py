"""plan_queue.md と experiments_auto.md の完了分を archive の末尾へ移す
(レビュー 2026-12-21 §6-1、AEXP-127。手順は 2026-12-07 の archive/split_records.py と
2026-12-13 の archive/split_experiments_20261213.py と同じ)。

内容は1字も変えずに行を移すだけ。
- plan_queue.md: 「レビューからの提案」は 2026-12-20・2026-12-21 の日付の箇条書きだけ残す。
  表は状態が「完了」「中止」で始まる行を移す。「項目のメモ」は表で完了・中止の Q の節を移す
  (表に無い Q・テンプレートは残す)。依頼・相談・アイデアは残す
- experiments_auto.md: 累計・一覧の表は残し、AEXP の本文は新しい10件(126〜117)だけ残す。
  116〜067 を archive の末尾へ(archive の中は 046〜001、066〜047 の後に続く)
移す前後で、元の行がすべて残す側か archive 側のどちらかに1回ずつあること(行の多重集合・
行数・順番)と、archive の既存の部分が変わっていないことを確かめる。書き出した後に読み直して
元のファイルを組み立て直せることも確かめる。
一度だけ実行する(区切りの行か控えが既にあれば止まる)。元のファイルは logs/ に控える。
--dry-run では書き込まずに件数だけ出す。
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parent.parent.parent
PQ = AUTO_DIR / "plan_queue.md"
EX = AUTO_DIR / "experiments_auto.md"
PQ_ARCH = AUTO_DIR / "archive" / "plan_queue_done.md"
EX_ARCH = AUTO_DIR / "archive" / "experiments_auto_archive.md"
LOGS = AUTO_DIR / "logs"
BACKUPS = {
    PQ: LOGS / "plan_queue_before_archive_20261221.md",
    EX: LOGS / "experiments_auto_before_archive_20261221.md",
    PQ_ARCH: LOGS / "plan_queue_done_before_20261221.md",
    EX_ARCH: LOGS / "experiments_auto_archive_before_20261221.md",
}

KEEP_DATES = ("2026-12-20", "2026-12-21")
# archive に足す行(元に無い行。照合のときは除く)
PQ_SEP_REVIEW = "<!-- 以下: 2026-12-21 に auto/plan_queue.md の「レビューからの提案」から移した行(12-19 以前、AEXP-127) -->"
PQ_SEP_TABLE = "<!-- 以下: 2026-12-21 に「進行中・次にやること」の表から移した行(完了・中止、AEXP-127) -->"
PQ_SEP_MEMO = "<!-- 以下: 2026-12-21 に「項目のメモ」から移した節(完了・中止の Q、AEXP-127) -->"
EX_SEP = "<!-- 以下: 2026-12-21 に auto/experiments_auto.md から移した AEXP-116〜067(AEXP-127) -->"
KEEP_IDS = list(range(126, 116, -1))
MOVE_IDS = list(range(116, 66, -1))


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


def is_done(st):
    return st.startswith("完了") or st.startswith("中止")


def split_plan_queue(L):
    i_rev = find(L, "## レビューからの提案")
    i_tab = find(L, "## 進行中・次にやること")
    i_memo = find(L, "## 項目のメモ")
    i_idea = find(L, "## アイデア")
    keep = [None] * len(L)

    for i in range(0, i_rev + 1):
        keep[i] = True
    # レビューの節: 箇条書きを日付で分ける(字下げの続き・直後の空行は直前の箇条書きと一緒)
    cur = True
    seen_bullet = False
    for i in range(i_rev + 1, i_tab):
        s = L[i]
        m = re.match(r"^- (?:→ )?(\d{4}-\d{2}-\d{2})", s)
        if m:
            cur = m.group(1) in KEEP_DATES
            seen_bullet = True
            keep[i] = cur
        elif s.startswith("  ") and seen_bullet:
            keep[i] = cur
        elif s == "" and seen_bullet:
            keep[i] = cur
        else:  # 見出しの後の空行・コメント
            keep[i] = True
    # 節の最後の空行(次の見出しの直前)は残す
    if L[i_tab - 1] == "":
        keep[i_tab - 1] = True

    # 表
    status = {}
    for i in range(i_tab, i_memo):
        s = L[i]
        cells = s.split("|")
        if s.startswith("|") and len(cells) > 3 and re.match(r"Q-\d+", cells[2].strip()):
            qid, st = cells[2].strip(), cells[3].strip()
            assert qid not in status, qid
            status[qid] = st
            keep[i] = not is_done(st)
        else:
            keep[i] = True

    # 項目のメモ: テンプレート(<!-- 〜 -->)は残す。### Q-XXX の節ごとに分ける
    keep[i_memo] = True
    cur = True
    in_comment = False
    memo_unknown = []
    for i in range(i_memo + 1, i_idea):
        s = L[i]
        if s.startswith("<!--"):
            in_comment = True
        if in_comment:
            keep[i] = True
            if s.rstrip().endswith("-->"):
                in_comment = False
            continue
        if s.startswith("### "):
            m = re.match(r"### (Q-\d+[a-z]?)", s)
            if m and m.group(1) in status:
                cur = not is_done(status[m.group(1)])
            else:
                memo_unknown.append(s[:60])
                cur = True
        keep[i] = cur
    # 節の最後の空行(アイデアの見出しの直前)は残す
    if L[i_idea - 1] == "":
        keep[i_idea - 1] = True
    for i in range(i_idea, len(L)):
        keep[i] = True

    assert all(k is not None for k in keep)
    moved_review = [L[i] for i in range(len(L)) if not keep[i] and i < i_tab]
    moved_table = [L[i] for i in range(len(L)) if not keep[i] and i_tab <= i < i_memo]
    moved_memo = [L[i] for i in range(len(L)) if not keep[i] and i >= i_memo]
    kept = [s for s, k in zip(L, keep) if k]
    return kept, (moved_review, moved_table, moved_memo), keep, status, memo_unknown


def main():
    dry = "--dry-run" in sys.argv
    A_pq0, A_ex0 = read_lines(PQ_ARCH), read_lines(EX_ARCH)
    if PQ_SEP_REVIEW in A_pq0 or EX_SEP in A_ex0:
        sys.exit("archive に区切りの行が既にある。二重に移さないため止める")
    if not dry:
        for p, b in BACKUPS.items():
            if b.exists():
                sys.exit(f"控え {b.name} が既にある。止める")
        for p, b in BACKUPS.items():
            b.write_bytes(p.read_bytes())

    # ---- plan_queue.md ----
    L = read_lines(PQ)
    kept, (mr, mt, mm), keep, status, unknown = split_plan_queue(L)
    moved = mr + mt + mm
    added = ["", PQ_SEP_REVIEW, "", PQ_SEP_TABLE, "", PQ_SEP_MEMO, ""]
    arch = A_pq0 + ["", PQ_SEP_REVIEW] + mr + ["", PQ_SEP_TABLE] + mt + ["", PQ_SEP_MEMO] + mm
    assert Counter(L) == Counter(kept) + Counter(moved)
    assert len(L) == len(kept) + len(moved)
    assert kept == [s for s, k in zip(L, keep) if k]
    assert moved == [s for s, k in zip(L, keep) if not k]
    assert arch[:len(A_pq0)] == A_pq0
    for head in ("## ユーザーからの依頼", "## レビューからの提案", "## 進行中・次にやること",
                 "## 項目のメモ", "## アイデア", "## ユーザーへの相談"):
        assert any(s.startswith(head) for s in kept), head
    left = [q for q, st in status.items() if not is_done(st)]
    print(f"plan_queue.md: 元 {len(L)} 行 = 残す {len(kept)} + 移す {len(moved)}"
          f"(レビュー {len(mr)}、表 {len(mt)}、メモ {len(mm)})")
    print("  表に残した Q:", ", ".join(left))
    print("  表に無い / 照合できないメモの見出し(残した):", unknown)
    n_pq_bytes = len("\n".join(kept).encode("utf-8"))

    # ---- experiments_auto.md ----
    E = read_lines(EX)
    i_first_move = find(E, "## AEXP-116:")
    i_tmpl = find(E, "<!-- ここから下にコピーして使う")
    ids_keep = [int(m.group(1)) for s in E[:i_first_move] if (m := re.match(r"## AEXP-(\d+):", s))]
    assert ids_keep == KEEP_IDS, ids_keep
    emoved = E[i_first_move:i_tmpl]
    ids_move = [int(m.group(1)) for s in emoved if (m := re.match(r"## AEXP-(\d+):", s))]
    assert ids_move == MOVE_IDS, ids_move
    ekeep = [not (i_first_move <= i < i_tmpl) for i in range(len(E))]
    ekept = [s for s, k in zip(E, ekeep) if k]
    earch = A_ex0 + ["", EX_SEP, ""] + emoved
    assert Counter(E) == Counter(ekept) + Counter(emoved)
    assert len(E) == len(ekept) + len(emoved)
    for head in ("## 累計の比較数", "## 一覧"):
        assert any(s.startswith(head) for s in ekept), head
    print(f"experiments_auto.md: 元 {len(E)} 行 = 残す {len(ekept)} + 移す {len(emoved)}")
    n_ex_bytes = len("\n".join(ekept).encode("utf-8"))
    print(f"  残すファイルの大きさの見込み: plan_queue.md {n_pq_bytes} バイト、experiments_auto.md {n_ex_bytes} バイト")
    if dry:
        print("dry-run: 書き込みなし")
        return

    write_lines(PQ_ARCH, arch)
    write_lines(PQ, kept)
    write_lines(EX_ARCH, earch)
    write_lines(EX, ekept)

    # ---- 読み直して照合 ----
    ka, kb = read_lines(PQ), read_lines(PQ_ARCH)
    assert ka == kept and kb == arch
    body = kb[len(A_pq0):]
    for a in ["", PQ_SEP_REVIEW, "", PQ_SEP_TABLE, "", PQ_SEP_MEMO]:
        body.remove(a)  # 足した行を1回ずつ除く(先頭から)
    # 元の位置に戻して組み立て直す
    it_k, it_m = iter(ka), iter(mr + mt + mm)
    rebuilt = [next(it_k) if k else next(it_m) for k in keep]
    assert rebuilt == L
    assert Counter(body) == Counter(moved)
    ea, eb = read_lines(EX), read_lines(EX_ARCH)
    assert ea == ekept and eb == earch
    assert ea[:i_first_move] + eb[len(A_ex0) + 3:] + ea[i_first_move:] == E
    for p, b in BACKUPS.items():
        assert b.exists()
    assert BACKUPS[PQ].read_bytes() == "\n".join(L).encode("utf-8")
    assert BACKUPS[EX].read_bytes() == "\n".join(E).encode("utf-8")
    print(f"archive: plan_queue_done.md 元 {len(A_pq0)} 行 + 足した 6 行 + 移した {len(moved)} 行 = {len(kb)} 行")
    print(f"archive: experiments_auto_archive.md 元 {len(A_ex0)} 行 + 足した 3 行 + 移した {len(emoved)} 行 = {len(eb)} 行")
    for p in (PQ, EX, PQ_ARCH, EX_ARCH):
        print(f"サイズ: {p.name} {p.stat().st_size} バイト")
    print("照合: すべて通過")


if __name__ == "__main__":
    main()
