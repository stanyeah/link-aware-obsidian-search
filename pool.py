"""Step 4: run every method on every query and pool the top results.

Runs (top `k` from each): every configuration in runs.py. Dense runs are
included when fastembed is installed (otherwise they are skipped, with a
warning, and can be added later by running pool.py again).

The pool for a query = all unique notes from those top-k lists. Notes are
shuffled so you can't tell which method found them (blind judging).

Re-running is safe: notes already in pool.json are kept, new ones are added,
so you can widen the pool later (e.g. new alphas) and only judge the new notes.

Usage:
    python pool.py                                   # queries.tsv
    python pool.py --queries queries.tsv queries_new.tsv
Creates:
    pool.json   {query_id: [note ids to judge]}
"""


from __future__ import annotations

import json
import random
from pathlib import Path

from dense import available as dense_available
from queries import load_queries
from runs import all_runs
from search import Searcher


def make_searchers(vault: str) -> dict[str, Searcher]:
    """One searcher per lexical setting used in runs.py."""
    return {"plus": Searcher(vault), "plain": Searcher(vault, heading_weight=1, prefix_weight=0.0)}


def run_search(searchers: dict[str, Searcher], run, query: str, k: int):
    return searchers[run.lexical].search(query, run.prior, run.alpha, k=k, prf=run.prf, lam=run.lam)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build the judging pool.")
    ap.add_argument("--queries", nargs="+", default=["queries.tsv", "queries_new.tsv"])
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--out", default="pool.json")
    ap.add_argument("-k", type=int, default=10, help="top-k taken from each run")
    ap.add_argument("--no-dense", action="store_true", help="skip dense runs")
    ap.add_argument("--seed", type=int, default=410)
    args = ap.parse_args()

    use_dense = not args.no_dense and dense_available()
    if not use_dense and not args.no_dense:
        print("warning: fastembed not installed, skipping dense runs (pip install fastembed)")
    runs = all_runs(dense=use_dense)
    queries = [q for f in args.queries for q in load_queries(f)]
    searchers = make_searchers(args.vault)
    notes = searchers["plus"].notes
    out = Path(args.out)
    pool: dict[str, list[str]] = json.loads(out.read_text()) if out.exists() else {}
    rng = random.Random(args.seed)

    added = 0
    for q in queries:
        found: set[str] = set()
        for run in runs:
            found.update(nid for nid, _ in run_search(searchers, run, q.text, args.k))
        if q.target:
            if q.target not in notes:
                print(f"  warning: {q.id} target {q.target!r} is not a note id")
            else:
                found.add(q.target)  # always judge the note you had in mind
        existing = pool.get(q.id, [])
        new = sorted(found - set(existing))
        rng.shuffle(new)
        pool[q.id] = existing + new
        added += len(new)

    out.write_text(json.dumps(pool, indent=1))
    sizes = [len(pool[q.id]) for q in queries]
    print(f"{len(queries)} queries x {len(runs)} runs, top {args.k} each")
    print(f"pool: {sum(sizes)} notes for these queries ({added} new), "
          f"{min(sizes)}-{max(sizes)} per query, avg {sum(sizes) / len(sizes):.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
