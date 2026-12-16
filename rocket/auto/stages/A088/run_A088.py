"""A088 (AEXP-088, Q-107): A084 の「計算ありの記述16個は事前に基準を書いてから計算」を
実行ログ(auto/logs/*/run_*.jsonl)のツール呼び出しの順序で確かめる。

ラベル・収量・入力データは読まない。読むのはログのツール呼び出しと、plan_queue の表の行(AEXP → Q の対応)だけ。
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

AUTO_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = AUTO_DIR / "logs"
OUT_DIR = AUTO_DIR / "outputs" / "A088"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [13, 18, 19, 20, 21, 29, 58, 60, 61, 67, 68, 71, 78, 80, 81, 82]
CRIT_WORDS = ("読み方", "基準", "目安")


def aexp_to_q():
    """表の行(| 優先度 | Q-xxx | 状態 | ... | 結果 |)の結果の欄の先頭の AEXP 番号から対応を取る。"""
    mp = {}
    for f in [AUTO_DIR / "plan_queue.md", AUTO_DIR / "archive" / "plan_queue_done.md"]:
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\| \d \| (Q-\d+[a-z]?) \|", line)
            if not m:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            res = cells[-1]
            m2 = re.match(r"^\**AEXP-(\d{3})", res)
            if m2:
                n = int(m2.group(1))
                mp.setdefault(n, set()).add(m.group(1))
            m3 = re.search(r"完了\(A(\d{3})\)", cells[2]) if len(cells) > 2 else None
            if m3:
                mp.setdefault(int(m3.group(1)), set()).add(m.group(1))
    return mp


def load_events():
    """全ログのツール呼び出しを (日付, 起動, 順番) で並べる。"""
    ev = []
    for d in sorted(p for p in LOG_DIR.iterdir() if p.is_dir()):
        for f in sorted(d.glob("run_*.jsonl")):
            seq = 0
            for line in f.open(encoding="utf-8"):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if o.get("type") != "assistant":
                    continue
                for c in o.get("message", {}).get("content", []) or []:
                    if c.get("type") != "tool_use":
                        continue
                    seq += 1
                    ev.append({"date": d.name, "run": f.stem, "seq": seq,
                               "name": c.get("name"), "input": c.get("input", {})})
    for i, e in enumerate(ev):
        e["idx"] = i
    return ev


def is_exec(e, n):
    if e["name"] != "Bash":
        return False
    cmd = e["input"].get("command", "")
    tag = f"A{n:03d}"
    return "python" in cmd and (f"stages/{tag}/" in cmd or f"stages\\{tag}\\" in cmd
                                or f"stages\\\\{tag}" in cmd)


def memo_text(e):
    if e["name"] not in ("Edit", "Write"):
        return None
    fp = e["input"].get("file_path", "")
    if not fp.replace("\\", "/").endswith("auto/plan_queue.md"):
        return None
    return e["input"].get("new_string") or e["input"].get("content") or ""


def main():
    mp = aexp_to_q()
    ev = load_events()
    print(f"ツール呼び出し {len(ev)} 件、ログの日付 {sorted(set(e['date'] for e in ev))}")
    rows = []
    for n in TARGETS:
        qs = sorted(mp.get(n, []))
        execs = [e for e in ev if is_exec(e, n)]
        E = execs[0] if execs else None
        memos = []
        for e in ev:
            t = memo_text(e)
            if t is None:
                continue
            head = any(f"### {q}:" in t or f"### {q}(" in t or f"### {q} " in t for q in qs)
            body = any(re.search(rf"{q}(?![0-9a-z])", t) for q in qs)
            if head or body:
                memos.append((e, t, head))
        heads = [m for m in memos if m[2]]
        use = heads if heads else memos
        if E is None or not use:
            cls = "d"
            pre = post = []
        else:
            pre = [m for m in use if m[0]["idx"] < E["idx"]]
            post = [m for m in use if m[0]["idx"] > E["idx"]]
            pre_crit = [m for m in pre if any(w in m[1] for w in CRIT_WORDS)]
            cls = "a" if pre_crit else ("b" if pre else "c")
        post_nojigo = [m for m in post if "事後" not in m[1]]
        row = {
            "aexp": f"AEXP-{n:03d}", "q": ";".join(qs),
            "E_where": f"{E['date']}/{E['run']}#{E['seq']}" if E else "",
            "E_cmd": E["input"].get("command", "")[:160] if E else "",
            "n_exec": len(execs),
            "memo_kind": "見出し" if heads else ("本文" if memos else "なし"),
            "M_first": (f"{use[0][0]['date']}/{use[0][0]['run']}#{use[0][0]['seq']}" if use else ""),
            "n_pre": len(pre), "n_post": len(post), "n_post_no_jigo": len(post_nojigo),
            "class": cls,
        }
        rows.append(row)
        print(row)
        # 確認用: E の後の「事後」を含まない編集の先頭を書き出す
        for m in post_nojigo:
            print(f"  [E後・事後なし] {m[0]['date']}/{m[0]['run']}#{m[0]['seq']}: "
                  + m[1][:300].replace("\n", " / "))
    with open(OUT_DIR / "order_check.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # 追加(探索(事後)): 見出しを含まない本文の追記は上の M に入らないので、
    # 同じ起動の中で E より後の plan_queue の編集をすべて並べ、基準の語を含み「事後」を含まないものを数える
    print("\n--- 追加: 同じ起動で E より後の plan_queue の編集 ---")
    extra = []
    for n, r in zip(TARGETS, rows):
        execs = [e for e in ev if is_exec(e, n)]
        if not execs:
            continue
        E = execs[0]
        after = [e for e in ev if e["date"] == E["date"] and e["run"] == E["run"]
                 and e["idx"] > E["idx"] and memo_text(e) is not None]
        flag = [e for e in after if any(w in memo_text(e) for w in CRIT_WORDS)
                and "事後" not in memo_text(e)]
        extra.append({"aexp": r["aexp"], "n_after_same_run": len(after),
                      "n_crit_no_jigo": len(flag)})
        print(r["aexp"], "E後の編集", len(after), "基準の語あり・事後なし", len(flag))
        for e in flag:
            old = (e["input"].get("old_string") or "")[:150].replace("\n", " / ")
            new = memo_text(e)[:400].replace("\n", " / ")
            print(f"  #{e['seq']} OLD: {old}\n        NEW: {new}")
    with open(OUT_DIR / "after_edits.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(extra[0].keys()))
        w.writeheader()
        w.writerows(extra)

    cnt = {k: sum(r["class"] == k for r in rows) for k in "abcd"}
    print("分類の数:", cnt)
    with open(OUT_DIR / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "n"])
        for k, v in cnt.items():
            w.writerow([k, v])


if __name__ == "__main__":
    main()
