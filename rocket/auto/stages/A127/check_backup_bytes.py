"""A127: 控え(logs/*_20261221.md)のバイト列と、読み込んだ行を "\n" でつないだものの違いを調べる。
split_records_20261221.py の最後の確認(控え == "\n".join(元の行))で止まったため。書き込みはしない。
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
AUTO_DIR = Path(__file__).resolve().parent.parent.parent
LOGS = AUTO_DIR / "logs"

for name in ("plan_queue_before_archive_20261221.md", "experiments_auto_before_archive_20261221.md",
             "plan_queue_done_before_20261221.md", "experiments_auto_archive_before_20261221.md"):
    b = (LOGS / name).read_bytes()
    t = (LOGS / name).read_text(encoding="utf-8")
    print(name, "bytes", len(b), "CRLF", b.count(b"\r\n"), "CR", b.count(b"\r"), "LF", b.count(b"\n"),
          "BOM", b[:3] == b"\xef\xbb\xbf")
    re_enc = "\n".join(t.split("\n")).encode("utf-8")
    print("  read_text で読んで戻すと一致:", re_enc == b)
    if re_enc != b:
        for i, (x, y) in enumerate(zip(b, re_enc)):
            if x != y:
                print("  最初の違い: バイト位置", i, repr(b[max(0, i - 40):i + 10]))
                break
