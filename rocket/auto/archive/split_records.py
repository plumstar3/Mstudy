"""plan_queue.md と experiments_auto.md の完了分を archive へ移す(2026-12-07 のユーザーの依頼)。

内容は1字も変えずに行を移すだけ。移す前後で、元の行がすべて残す側か archive 側の
どちらかに1回ずつあることを、行の多重集合と順番で確かめる。一度だけ実行する
(archive のファイルが既にあれば止まる)。
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parent.parent
ARCH_DIR = AUTO_DIR / "archive"
PQ = AUTO_DIR / "plan_queue.md"
EX = AUTO_DIR / "experiments_auto.md"
PQ_ARCH = ARCH_DIR / "plan_queue_done.md"
EX_ARCH = ARCH_DIR / "experiments_auto_archive.md"

HEAD = "ここは移した記録。開始時には読まない。必要な AEXP・Q の詳細はここを grep する"
PQ_HEAD = [f"<!-- {HEAD}(元: auto/plan_queue.md、2026-12-07 に移動) -->", ""]
EX_HEAD = [f"<!-- {HEAD}(元: auto/experiments_auto.md、2026-12-07 に移動) -->", ""]
# archive の中の区切り(元に無い行。照合のときは除く)
SEP_REVIEW = "<!-- 以下: 「レビューからの提案」から移した行(12-06 より前) -->"
SEP_TABLE = "<!-- 以下: 「進行中・次にやること」の表から移した行(完了・中止) -->"
SEP_MEMO = "<!-- 以下: 「項目のメモ」から移した節(完了・中止の Q) -->"

KEEP_DATES = ("2026-12-06", "2026-12-07")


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


def split_plan_queue(L):
    i_rev = find(L, "## レビューからの提案")
    i_tab = find(L, "## 進行中・次にやること")
    i_memo = find(L, "## 項目のメモ")
    i_tmpl = find(L, "<!--", i_memo)  # Q-XXX のテンプレート
    assert L[i_tmpl + 1].startswith("### Q-XXX")

    keep = [None] * len(L)  # True = 残す, False = 移す
    moved_review, moved_table, moved_memo = [], [], []

    # 1. 冒頭〜レビューの節の見出しとコメントは残す
    for i in range(0, i_rev + 1):
        keep[i] = True
    # 2. レビューの節: 箇条書きを日付で分ける(字下げの続きは親に付ける)
    cur = True
    for i in range(i_rev + 1, i_tab):
        s = L[i]
        m = re.match(r"^- (?:→ )?(\d{4}-\d{2}-\d{2})", s)
        if m:
            cur = m.group(1) in KEEP_DATES
            keep[i] = cur
        elif s.startswith("  "):
            keep[i] = cur
        elif s == "" and i > i_rev + 3:  # 箇条書きの後の空行は直前の箇条書きと一緒に扱う
            keep[i] = cur
        else:  # 見出しの後の空行・コメント
            keep[i] = True
    # 3. 表: 状態が完了・中止の行を移す
    status = {}
    for i in range(i_tab, i_memo):
        s = L[i]
        cells = s.split("|")
        if s.startswith("|") and len(cells) > 3 and re.match(r"Q-\d+", cells[2].strip()):
            qid, st = cells[2].strip(), cells[3].strip()
            assert qid not in status, qid
            status[qid] = st
            keep[i] = not (st.startswith("完了") or st.startswith("中止"))
        else:
            keep[i] = True
    # 4. 項目のメモ: 完了・中止の Q の節を移す
    for i in range(i_memo, i_memo + 1):
        keep[i] = True
    cur = True
    for i in range(i_memo + 1, i_tmpl):
        s = L[i]
        if s.startswith("### "):
            m = re.match(r"### (Q-\d+a?):", s)
            assert m, s
            qid = m.group(1)
            assert qid in status, f"表に無い {qid}"
            st = status[qid]
            cur = not (st.startswith("完了") or st.startswith("中止"))
        keep[i] = cur
    for i in range(i_tmpl, len(L)):
        keep[i] = True

    for i, k in enumerate(keep):
        assert k is not None
        if k:
            continue
        if i < i_tab:
            moved_review.append(L[i])
        elif i < i_memo:
            moved_table.append(L[i])
        else:
            moved_memo.append(L[i])
    kept = [s for s, k in zip(L, keep) if k]
    # 足す空行は冒頭の1行だけ(照合で list.remove が最初の空行 = 冒頭の空行を除くように)
    arch = (PQ_HEAD + [SEP_REVIEW] + moved_review + [SEP_TABLE] + moved_table
            + [SEP_MEMO] + moved_memo)
    added = PQ_HEAD + [SEP_REVIEW, SEP_TABLE, SEP_MEMO]
    return kept, arch, added, keep, status


def split_experiments(L):
    i_first_move = find(L, "## AEXP-046:")
    i_tmpl = find(L, "<!-- ここから下にコピーして使う")
    # 残す AEXP の本文が 047〜056 であることを確かめる
    ids = [int(m.group(1)) for s in L[:i_first_move] if (m := re.match(r"## AEXP-(\d+):", s))]
    assert ids == list(range(56, 46, -1)), ids
    keep = [not (i_first_move <= i < i_tmpl) for i in range(len(L))]
    kept = [s for s, k in zip(L, keep) if k]
    moved = L[i_first_move:i_tmpl]
    arch = EX_HEAD + moved
    return kept, arch, list(EX_HEAD), keep


def verify(orig, kept, arch, added, keep):
    arch_body = list(arch)
    for a in added:  # 足した行を1回ずつ除く
        arch_body.remove(a)
    c_orig, c_new = Counter(orig), Counter(kept) + Counter(arch_body)
    assert c_orig == c_new, (c_orig - c_new, c_new - c_orig)
    assert len(orig) == len(kept) + len(arch_body)
    # 順番も元のまま
    assert kept == [s for s, k in zip(orig, keep) if k]
    assert arch_body == [s for s, k in zip(orig, keep) if not k]
    return len(orig), len(kept), len(arch_body)


def main():
    backups = {p: AUTO_DIR / "logs" / f"{p.stem}_before_archive_20261207.md" for p in (PQ, EX)}
    if "--redo" in sys.argv:
        # 控えから元に戻してやり直す(1回目の分け方を直したとき)
        for p, b in backups.items():
            p.write_bytes(b.read_bytes())
    else:
        if PQ_ARCH.exists() or EX_ARCH.exists():
            sys.exit("archive のファイルが既にある。二重に移さないため止める")
        # 元のファイルの控え(logs/ は Git 管理外)
        for p, b in backups.items():
            b.write_bytes(p.read_bytes())

    L = read_lines(PQ)
    kept, arch, added, keep, status = split_plan_queue(L)
    n = verify(L, kept, arch, added, keep)
    write_lines(PQ_ARCH, arch)
    write_lines(PQ, kept)
    print(f"plan_queue.md: 元 {n[0]} 行 = 残す {n[1]} + 移す {n[2]}")
    left = [q for q, st in status.items() if not (st.startswith("完了") or st.startswith("中止"))]
    print("  表に残した Q:", ", ".join(left))

    L = read_lines(EX)
    kept, arch, added, keep = split_experiments(L)
    n = verify(L, kept, arch, added, keep)
    write_lines(EX_ARCH, arch)
    write_lines(EX, kept)
    print(f"experiments_auto.md: 元 {n[0]} 行 = 残す {n[1]} + 移す {n[2]}")

    # 書き出したファイルを読み直して、もう一度照合する
    for orig_lines, a, b, add in [
        (None, PQ, PQ_ARCH, PQ_HEAD + [SEP_REVIEW, SEP_TABLE, SEP_MEMO]),
        (None, EX, EX_ARCH, EX_HEAD),
    ]:
        ka, kb = read_lines(a), read_lines(b)
        assert kb[0].startswith("<!-- ここは移した記録")
        print(f"  読み直し: {a.name} {len(ka)} 行、{b.name} {len(kb)} 行(足した行 {len(add)})")


if __name__ == "__main__":
    main()
