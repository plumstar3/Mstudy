"""A127: 移した後のファイル(残す側 + archive)から元の plan_queue.md・experiments_auto.md を
組み立て直し、logs/ の控え(CRLF を LF にしたもの)とバイト単位で一致するかを確かめる。
archive の既存の部分が控えと同じであることも確かめる。書き込みはしない。
元の2ファイルはすべての行が CRLF で、split_records_20261221.py の最後の確認(控えのバイト列 ==
LF でつないだ行)はこの違いで止まった(行の照合・組み立て直しの確認はその前に通過)。
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AUTO_DIR = Path(__file__).resolve().parent.parent.parent
LOGS = AUTO_DIR / "logs"
PQ, EX = AUTO_DIR / "plan_queue.md", AUTO_DIR / "experiments_auto.md"
PQ_ARCH = AUTO_DIR / "archive" / "plan_queue_done.md"
EX_ARCH = AUTO_DIR / "archive" / "experiments_auto_archive.md"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_records_20261221 as S  # noqa: E402


def lf(b):
    assert b.count(b"\r") == b.count(b"\r\n")
    return b.replace(b"\r\n", b"\n")


def main():
    ok = True
    # archive の既存の部分
    for arch, bk in ((PQ_ARCH, "plan_queue_done_before_20261221.md"),
                     (EX_ARCH, "experiments_auto_archive_before_20261221.md")):
        old = (LOGS / bk).read_bytes()
        new = arch.read_bytes()
        r = new.startswith(old)
        print(f"{arch.name}: 既存の部分が控えと同じ {r}")
        ok &= r

    # plan_queue.md: 控えを同じ規則で分け直し、今のファイルと一致するか + 組み立て直し
    orig = lf((LOGS / "plan_queue_before_archive_20261221.md").read_bytes()).decode("utf-8").split("\n")
    kept, (mr, mt, mm), keep, _, _ = S.split_plan_queue(orig)
    cur = PQ.read_bytes().decode("utf-8").split("\n")
    r1 = cur == kept
    A0 = (LOGS / "plan_queue_done_before_20261221.md").read_bytes().decode("utf-8").split("\n")
    arch = PQ_ARCH.read_bytes().decode("utf-8").split("\n")
    tail = arch[len(A0):]
    exp_tail = ["", S.PQ_SEP_REVIEW] + mr + ["", S.PQ_SEP_TABLE] + mt + ["", S.PQ_SEP_MEMO] + mm
    r2 = tail == exp_tail
    it_k, it_m = iter(cur), iter(mr + mt + mm)
    rebuilt = "\n".join(next(it_k) if k else next(it_m) for k in keep)
    r3 = rebuilt.encode("utf-8") == lf((LOGS / "plan_queue_before_archive_20261221.md").read_bytes())
    print(f"plan_queue.md: 残す側一致 {r1}、archive の末尾一致 {r2}、組み立て直しが控え(LF)と一致 {r3}")
    ok &= r1 and r2 and r3

    # experiments_auto.md
    E = lf((LOGS / "experiments_auto_before_archive_20261221.md").read_bytes()).decode("utf-8").split("\n")
    ea = EX.read_bytes().decode("utf-8").split("\n")
    eb = EX_ARCH.read_bytes().decode("utf-8").split("\n")
    B0 = (LOGS / "experiments_auto_archive_before_20261221.md").read_bytes().decode("utf-8").split("\n")
    i_first = next(i for i, s in enumerate(E) if s.startswith("## AEXP-116:"))
    moved = eb[len(B0) + 3:]
    r4 = eb[len(B0):len(B0) + 3] == ["", S.EX_SEP, ""]
    r5 = "\n".join(ea[:i_first] + moved + ea[i_first:]).encode("utf-8") == \
        lf((LOGS / "experiments_auto_before_archive_20261221.md").read_bytes())
    ids = [int(m.group(1)) for s in ea if (m := re.match(r"## AEXP-(\d+):", s))]
    r6 = ids == S.KEEP_IDS
    print(f"experiments_auto.md: 区切り {r4}、組み立て直しが控え(LF)と一致 {r5}、残した本文 {ids[0]}〜{ids[-1]} {r6}")
    ok &= r4 and r5 and r6
    for p in (PQ, EX, PQ_ARCH, EX_ARCH):
        b = p.read_bytes()
        print(f"{p.name}: {len(b)} バイト、CR {b.count(b'\r')}")
    print("照合:", "すべて通過" if ok else "不一致あり")


if __name__ == "__main__":
    main()
