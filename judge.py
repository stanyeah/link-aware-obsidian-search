"""Step 5 helper: judge the pool, one note at a time, in the terminal.

For each query you see the note's title, folder and opening text, in shuffled
order, with no hint of which method found it. Grade it:

    2 = exactly what I wanted / directly answers the query
    1 = partly useful or related
    0 = not relevant

Every answer is saved immediately to qrels.tsv, so you can quit any time and
resume later. Already-judged notes are skipped.

Usage:
    python judge.py                      # judge everything left for queries.tsv
    python judge.py --query q07          # just one query
    python judge.py --queries queries_new.tsv --audit 0.15
                                         # audit: a random 15% of the pool for
                                         # these queries (same sample every time)
    python judge.py --rejudge q03 q11    # consistency check: grade again into
                                         # qrels_rejudge.tsv without seeing old grades
Keys:  0 / 1 / 2   grade      m  show more text      u  undo last
       s  skip for now       q  save and quit
"""


from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

from queries import load_queries
from vault_parser import load_vault

GRADES = {"0", "1", "2"}


def load_qrels(path: Path) -> dict[tuple[str, str], int]:
    qrels = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                qid, nid, grade = line.split("\t")
                qrels[(qid, nid)] = int(grade)
    return qrels


def save_qrels(path: Path, qrels: dict[tuple[str, str], int]) -> None:
    lines = ["# query_id\tnote_id\tgrade (0 not relevant, 1 partial, 2 exact)"]
    lines += [f"{q}\t{n}\t{g}" for (q, n), g in sorted(qrels.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def preview(text: str, chars: int) -> str:
    text = re.sub(r"[#>*_|`]+", " ", text)  # strip markdown symbols
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > chars:
        text = text[:chars].rsplit(" ", 1)[0] + " ..."
    return textwrap.fill(text, width=88, initial_indent="    ", subsequent_indent="    ")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Judge pooled results.")
    ap.add_argument("--queries", nargs="+", default=["queries.tsv", "queries_new.tsv"])
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--pool", default="pool.json")
    ap.add_argument("--qrels", default="qrels.tsv")
    ap.add_argument("--query", nargs="+", help="only judge these query ids")
    ap.add_argument("--rejudge", nargs="+", metavar="QID",
                    help="grade these queries again into qrels_rejudge.tsv")
    ap.add_argument("--audit", type=float, metavar="FRACTION",
                    help="judge only a random sample of the pool (e.g. 0.15)")
    ap.add_argument("--seed", type=int, default=410, help="random seed for --audit")
    args = ap.parse_args()

    queries = {q.id: q for f in args.queries for q in load_queries(f)}
    notes = load_vault(args.vault).notes
    pool: dict[str, list[str]] = json.loads(Path(args.pool).read_text())

    qrels_path = Path("qrels_rejudge.tsv" if args.rejudge else args.qrels)
    qrels = load_qrels(qrels_path)
    selected = [q for q in (args.rejudge or args.query or list(queries)) if q in queries]

    pairs = [(qid, nid) for qid in selected for nid in pool.get(qid, []) if nid in notes]
    if args.audit:
        import random
        rng = random.Random(args.seed)
        sample = set(rng.sample(sorted(pairs), round(len(pairs) * args.audit)))
        pairs = [p for p in pairs if p in sample]
    todo = [p for p in pairs if p not in qrels]
    if not todo:
        print(f"Nothing left to judge. {len(qrels)} judgments in {qrels_path}.")
        return

    print(__doc__.split("Usage:")[0])
    print(f"{len(todo)} notes to judge -> {qrels_path}\n")

    history: list[tuple[str, str]] = []
    i = 0
    while i < len(todo):
        qid, nid = todo[i]
        q = queries[qid]
        note = notes[nid]
        done_q = sum(1 for k in qrels if k[0] == qid)
        folder = nid.rsplit("/", 1)[0] if "/" in nid else "(top level)"

        print("=" * 88)
        print(f"[{qid}]  \"{q.text}\"   ({done_q + 1}/{len(pool[qid])} for this query, "
              f"{len(todo) - i} left overall)")
        if q.type == "known" and q.target:
            print(f"  known-item: you were looking for -> {q.target.split('/')[-1]}")
        else:
            print("  topic query: any note that helps counts")
        print(f"\n  NOTE: {note.title}      [{folder}]")
        if note.aliases:
            print(f"  aliases: {', '.join(note.aliases)}")
        print(preview(note.text, 400))

        while True:
            try:
                ans = input("\n  grade 0/1/2  (m more, u undo, s skip, q quit) > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "q"  # Ctrl+C / Ctrl+D: everything is already saved
            if ans in GRADES:
                qrels[(qid, nid)] = int(ans)
                save_qrels(qrels_path, qrels)
                history.append((qid, nid))
                i += 1
                break
            if ans == "m":
                print(preview(note.text, 2000))
            elif ans == "u" and history:
                last = history.pop()
                qrels.pop(last, None)
                save_qrels(qrels_path, qrels)
                i = todo.index(last)
                break
            elif ans == "s":
                i += 1
                break
            elif ans == "q":
                print(f"Saved {len(qrels)} judgments to {qrels_path}.")
                return
            else:
                print("  type 0, 1, 2, m, u, s or q")

    print(f"\nDone. {len(qrels)} judgments in {qrels_path}.")


if __name__ == "__main__":
    main()
