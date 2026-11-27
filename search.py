"""Link-aware search: BM25 fused with a link-graph prior.

    final(q, d) = (1 - alpha) * BM25_norm(q, d) + alpha * prior(d)

    BM25_norm  BM25 divided by the best BM25 score for this query (0..1)
    prior      normalized in-degree or PageRank (0..1), see graph.py
    alpha      0 = pure BM25, 1 = pure link importance

Only BM25's top `depth` notes are reranked. Without this cutoff, a heavily
linked note with almost no text match could still reach the top.

Usage:
    python search.py "how do i sync my phone"
    python search.py "how do i sync my phone" --prior pagerank --alpha 0.2
"""

from bm25 import BM25
from graph import priors
from vault_parser import load_vault

PRIORS = ("none", "indegree", "pagerank")


class Searcher:
    def __init__(self, vault_path: str, k1: float = 1.2, b: float = 0.75, title_weight: int = 3):
        vault = load_vault(vault_path)
        self.notes = vault.notes
        self.bm25 = BM25(self.notes.values(), k1=k1, b=b, title_weight=title_weight)
        self.priors = priors(self.notes)

    def search(self, query: str, prior: str = "none", alpha: float = 0.0,
               k: int = 10, depth: int = 100) -> list[tuple[str, float]]:
        if prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")

        candidates = self.bm25.search(query, k=depth)
        if not candidates:
            return []
        if prior == "none" or alpha == 0:
            return candidates[:k]

        best = candidates[0][1]
        link = self.priors[prior]
        fused = [(nid, (1 - alpha) * s / best + alpha * link[nid]) for nid, s in candidates]
        fused.sort(key=lambda x: -x[1])
        return fused[:k]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Search a vault.")
    ap.add_argument("query")
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--prior", choices=PRIORS, default="none")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    s = Searcher(args.vault)
    label = "BM25 only" if args.prior == "none" or args.alpha == 0 else f"BM25 + {args.prior} (alpha={args.alpha})"
    print(f"{label}\n")
    for rank, (nid, score) in enumerate(s.search(args.query, args.prior, args.alpha, args.k), 1):
        print(f"{rank:>3}. {score:7.3f}  {nid}")
