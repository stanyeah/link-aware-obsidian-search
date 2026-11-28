"""Link-aware search: BM25, optional dense retrieval, query expansion, and a
link-graph score.

Pipeline for one query:
    1. Feedback (optional, feedback.py): expand the query with terms from the
       top 3 notes.   prf = "off" | "always" | "gated"
       "gated" expands only when those notes are linked to each other.
    2. Text score, for the top `depth` candidates:
           text(q, d) = (1 - lam) * BM25_norm(q, d) + lam * dense_norm(q, d)
       BM25_norm   BM25 (on the expanded query) / best BM25 score (0..1)
       dense_norm  cosine similarity from dense.py, min-max scaled over the
                   vault for this query (0..1); uses the original query
       lam         0 = BM25 only, 1 = dense only. Needs fastembed.
                   The command line uses 0.7 when fastembed is installed.
    3. Fusion with a link score:
           final(q, d) = (1 - alpha) * text_norm(q, d) + alpha * link(d)
       link   "indegree" | "pagerank": global, the same for every query
              "hits": authority within this query's base set (hits.py)
       alpha  0 = text only, 1 = link score only

Only the text score's top `depth` notes are reranked, so a heavily linked note
that doesn't match the query can't reach the top.

Usage:
    python search.py "how do i sync my phone"          # hybrid (BM25 + dense), the best method
    python search.py "sync my phone" --explain          # show the scores behind each result
    python search.py                                    # interactive prompt
    python search.py "infinite whiteboard" --dense 0 --prior hits --alpha 0.1
"""


from __future__ import annotations

from dataclasses import dataclass, field

from bm25 import BM25
from dense import MODEL as DENSE_MODEL
from feedback import is_coherent, rocchio
from graph import hubs, in_links, priors
from hits import query_authority
from vault_parser import load_vault

PRIORS = ("none", "indegree", "pagerank", "hits")
PRF_MODES = ("off", "always", "gated")


@dataclass
class SearchInfo:
    """What happened inside the last search (for the CLI and the evaluation)."""
    prf_applied: bool = False
    coherent: bool | None = None
    added_terms: list[str] = field(default_factory=list)
    bm25: dict = field(default_factory=dict)    # note -> BM25_norm (0..1), last text ranking
    dense: dict = field(default_factory=dict)   # note -> dense_norm (0..1), if dense was used
    link: dict = field(default_factory=dict)    # note -> link score, if a prior was used


class Searcher:
    def __init__(self, vault_path: str, k1: float = 1.2, b: float = 0.75, title_weight: int = 3,
                 heading_weight: int = 2, prefix_weight: float = 0.5,
                 prf_docs: int = 3, prf_terms: int = 5, prf_beta: float = 0.5,
                 hits_root: int = 20, hits_max_in: int = 5,
                 dense_model: str = DENSE_MODEL, embedder=None):
        self.notes = load_vault(vault_path).notes
        self.bm25 = BM25(self.notes.values(), k1=k1, b=b, title_weight=title_weight,
                         heading_weight=heading_weight, prefix_weight=prefix_weight)
        self.priors = priors(self.notes)
        self.in_links = in_links(self.notes)
        self.hubs = hubs(self.notes)
        self.prf_docs, self.prf_terms, self.prf_beta = prf_docs, prf_terms, prf_beta
        self.hits_root, self.hits_max_in = hits_root, hits_max_in
        self.dense_model, self._embedder = dense_model, embedder
        self._dense = None
        self._dense_scores: dict[str, dict[str, float]] = {}
        self.last = SearchInfo()

    @property
    def dense(self):
        """Dense index, built on first use (so BM25-only use never needs fastembed)."""
        if self._dense is None:
            from dense import DenseIndex
            self._dense = DenseIndex(self.notes, self.dense_model, embedder=self._embedder)
        return self._dense

    def dense_scores(self, query: str) -> dict[str, float]:
        if query not in self._dense_scores:
            if len(self._dense_scores) > 256:
                self._dense_scores.clear()
            self._dense_scores[query] = self.dense.scores(query)
        return self._dense_scores[query]

    def text_ranking(self, terms: dict[str, float], query: str, lam: float,
                     depth: int) -> list[tuple[str, float]]:
        """BM25, or the BM25 + dense blend, as a ranked (id, score) list."""
        bm = self.bm25.search(terms, k=depth)
        bm_best = bm[0][1] if bm else 1.0
        bm_norm = {n: sc / bm_best for n, sc in bm}
        self.last.bm25, self.last.dense = bm_norm, {}
        if lam <= 0:
            return bm
        dense = self.dense_scores(query)
        lo, hi = min(dense.values()), max(dense.values())
        dense_norm = {n: (v - lo) / (hi - lo) if hi > lo else 0.0 for n, v in dense.items()}
        self.last.dense = dense_norm
        top_dense = sorted(dense_norm, key=lambda n: -dense_norm[n])[:depth]
        pool = set(bm_norm) | set(top_dense)
        mixed = [(n, (1 - lam) * bm_norm.get(n, 0.0) + lam * dense_norm.get(n, 0.0)) for n in pool]
        mixed.sort(key=lambda x: (-x[1], x[0]))
        return mixed[:depth]

    def expand(self, query: str, mode: str, lam: float = 0.0) -> dict[str, float]:
        terms = self.bm25.query_terms(query)
        self.last = SearchInfo()
        if mode == "off":
            return terms
        top = [nid for nid, _ in self.text_ranking(terms, query, lam, self.prf_docs)]
        if len(top) < 2:
            return terms
        self.last.coherent = is_coherent(self.notes, self.in_links, top, self.hubs)
        if mode == "gated" and not self.last.coherent:
            return terms
        expanded, added = rocchio(self.bm25, terms, top, self.prf_terms, self.prf_beta)
        self.last.prf_applied, self.last.added_terms = True, added
        return expanded

    def search(self, query: str, prior: str = "none", alpha: float = 0.0, k: int = 10,
               depth: int = 100, prf: str = "off", lam: float = 0.0) -> list[tuple[str, float]]:
        if prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}")
        if prf not in PRF_MODES:
            raise ValueError(f"prf must be one of {PRF_MODES}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lam (dense weight) must be between 0 and 1")

        terms = self.expand(query, prf, lam)
        candidates = self.text_ranking(terms, query, lam, depth)
        if not candidates:
            return []
        if prior == "none" or alpha == 0:
            return candidates[:k]

        if prior == "hits":
            link = query_authority(self.notes, self.in_links, candidates,
                                   self.hits_root, self.hits_max_in, skip=self.hubs)
        else:
            link = self.priors[prior]
        self.last.link = link
        best = candidates[0][1] or 1.0
        fused = [(nid, (1 - alpha) * s / best + alpha * link.get(nid, 0.0)) for nid, s in candidates]
        fused.sort(key=lambda x: -x[1])
        return fused[:k]


DEFAULT_LAMBDA = 0.7   # best setting in the evaluation (Hybrid, results/all100)


def snippet(text: str, width: int = 90) -> str:
    import re
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)          # [label](url) -> label
    one_line = " ".join(re.sub(r"(^|\s)#{1,6}\s|[*_`>|]+", " ", text).split())
    return one_line if len(one_line) <= width else one_line[:width - 3].rstrip() + "..."


def describe(args, s: Searcher, lam: float) -> str:
    parts = ["BM25 (plain)" if args.plain else "BM25"]
    if lam >= 1:
        parts = ["dense"]
    elif lam > 0:
        parts.append(f"dense (lambda={lam})")
    if args.prf != "off":
        if s.last.prf_applied:
            parts.append(f"feedback (+ {', '.join(s.last.added_terms)})")
        else:
            parts.append("feedback skipped: top results not linked")
    if args.prior != "none" and args.alpha > 0:
        parts.append(f"{args.prior} (alpha={args.alpha})")
    return " + ".join(parts)


def show(args, s: Searcher, query: str, lam: float) -> None:
    results = s.search(query, args.prior, args.alpha, args.k, prf=args.prf, lam=lam)
    print(f"\n{describe(args, s, lam)}\n")
    if not results:
        print("  no matching notes")
    for rank, (nid, score) in enumerate(results, 1):
        print(f"{rank:>3}. {score:6.3f}  {nid}")
        if args.explain:
            why = [f"BM25 {s.last.bm25.get(nid, 0.0):.2f}"]
            if s.last.dense:
                why.append(f"dense {s.last.dense.get(nid, 0.0):.2f}")
            if s.last.link:
                why.append(f"{args.prior} {s.last.link.get(nid, 0.0):.2f}")
            print(f"{'':12}{'  '.join(why)}")
        if not args.no_snippets:
            print(f"{'':12}{snippet(s.notes[nid].text)}")


def main() -> None:
    import argparse
    import sys

    import dense as dense_mod

    ap = argparse.ArgumentParser(
        description="Search an Obsidian vault. With no query, starts an interactive prompt.",
        epilog='examples:  python search.py "infinite whiteboard"\n'
               '           python search.py "sync my phone" --explain\n'
               '           python search.py --vault ~/Notes        (interactive, your own vault)',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="*", help="search words (leave out for interactive mode)")
    ap.add_argument("--vault", default="data/obsidian-help", help="folder of .md notes")
    ap.add_argument("-k", type=int, default=10, help="number of results (default 10)")
    ap.add_argument("--explain", action="store_true",
                    help="show the BM25 / dense / link scores behind each result")
    ap.add_argument("--no-snippets", action="store_true", help="hide the text preview lines")
    ap.add_argument("--dense", type=float, metavar="LAMBDA",
                    help=f"weight of dense retrieval, 0..1 (default {DEFAULT_LAMBDA} if fastembed "
                         "is installed, else 0 = BM25 only)")
    ap.add_argument("--prior", choices=PRIORS, default="none", help="link score to mix in")
    ap.add_argument("--alpha", type=float, default=0.0, help="weight of the link score, 0..1")
    ap.add_argument("--prf", choices=PRF_MODES, default="off",
                    help="query expansion from top results: off, always, or gated by links")
    ap.add_argument("--plain", action="store_true",
                    help="v1 BM25: no heading weights, no prefix matching")
    args = ap.parse_args()

    from pathlib import Path
    if not Path(args.vault).is_dir():
        hint = " Run: python download_data.py" if args.vault == "data/obsidian-help" else ""
        sys.exit(f"Vault folder not found: {args.vault}.{hint}")

    lam = args.dense
    if lam is None:
        lam = DEFAULT_LAMBDA if dense_mod.available() else 0.0
        if lam == 0:
            print("(fastembed not installed: using BM25 only. "
                  "pip install -r requirements.txt for hybrid search)", file=sys.stderr)
    elif lam > 0 and not dense_mod.available():
        sys.exit("--dense needs fastembed: pip install -r requirements.txt (Python 3.10+)")

    s = Searcher(args.vault, **({"heading_weight": 1, "prefix_weight": 0.0} if args.plain else {}))
    print(f"{len(s.notes)} notes loaded from {args.vault}", file=sys.stderr)
    if lam > 0:
        s.dense  # embed the vault now (first run only), not inside the first query
    if args.query:
        show(args, s, " ".join(args.query), lam)
        return

    print("Interactive search. Type a query, or press Enter on an empty line to quit.")
    while True:
        try:
            q = input("\nsearch> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break
        show(args, s, q, lam)


if __name__ == "__main__":
    main()
