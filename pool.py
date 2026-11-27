"""Step 4: run every method on every query and pool the top results.

Runs (top `k` from each):
    BM25 only
    BM25 + in-degree  at each alpha in ALPHAS
    BM25 + PageRank   at each alpha in ALPHAS

The pool for a query = all unique notes from those top-k lists. Notes are
shuffled so you can't tell which method found them (blind judging).

Re-running is safe: notes already in pool.json are kept, new ones are added,
so you can widen the pool later (e.g. new alphas) and only judge the new notes.

Usage:
    python pool.py                        # uses queries.tsv
    python pool.py --alphas 0.1 0.3 0.7   # different alpha grid
Creates:
    pool.json   {query_id: [note ids to judge]}
"""

import json
import random
from pathlib import Path

from queries import load_queries
from search import Searcher

ALPHAS = [0.1, 0.2, 0.3, 0.5]


def runs(alphas):
    yield "none", 0.0
    for prior in ("indegree", "pagerank"):
        for a in alphas:
            yield prior, a


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build the judging pool.")
    ap.add_argument("--queries", default="queries.tsv")
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--out", default="pool.json")
    ap.add_argument("-k", type=int, default=10, help="top-k taken from each run")
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--seed", type=int, default=410)
    args = ap.parse_args()

    queries = load_queries(args.queries)
    searcher = Searcher(args.vault)
    out = Path(args.out)
    pool: dict[str, list[str]] = json.loads(out.read_text()) if out.exists() else {}
    rng = random.Random(args.seed)

    added = 0
    for q in queries:
        found: set[str] = set()
        for prior, alpha in runs(args.alphas):
            found.update(nid for nid, _ in searcher.search(q.text, prior, alpha, k=args.k))
        if q.target:
            if q.target not in searcher.notes:
                print(f"  warning: {q.id} target {q.target!r} is not a note id")
            else:
                found.add(q.target)  # always judge the note you had in mind
        existing = pool.get(q.id, [])
        new = sorted(found - set(existing))
        rng.shuffle(new)
        pool[q.id] = existing + new
        added += len(new)

    out.write_text(json.dumps(pool, indent=1))
    sizes = [len(v) for v in pool.values()]
    n_runs = 1 + 2 * len(args.alphas)
    print(f"{len(queries)} queries x {n_runs} runs, top {args.k} each")
    print(f"pool: {sum(sizes)} notes to judge ({added} new), "
          f"{min(sizes)}-{max(sizes)} per query, avg {sum(sizes) / len(sizes):.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
