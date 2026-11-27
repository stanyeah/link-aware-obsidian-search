"""Step 4: run every method on every query and pool the top results.

Runs (top `k` from each): every configuration in runs.py, i.e. BM25, the v1
global priors (in-degree, PageRank), and the v2 methods (HITS, feedback), with
the link-prior families run at each alpha.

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


from __future__ import annotations

import json
import random
from pathlib import Path

from queries import load_queries
from runs import ALPHAS, all_runs
from search import Searcher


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
        for run in all_runs(args.alphas):
            found.update(nid for nid, _ in searcher.search(q.text, run.prior, run.alpha,
                                                           k=args.k, prf=run.prf))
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
    n_runs = len(all_runs(args.alphas))
    print(f"{len(queries)} queries x {n_runs} runs, top {args.k} each")
    print(f"pool: {sum(sizes)} notes to judge ({added} new), "
          f"{min(sizes)}-{max(sizes)} per query, avg {sum(sizes) / len(sizes):.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
