"""The method configurations that pool.py and evaluate.py compare.

A "family" is one method; families with a link prior are run over a grid of
alpha values (the weight on the link score).
"""


from __future__ import annotations

from dataclasses import dataclass

ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]  # v1 showed alpha > 0.3 only hurts


@dataclass(frozen=True)
class Run:
    family: str
    prior: str = "none"   # none | indegree | pagerank | hits
    alpha: float = 0.0
    prf: str = "off"      # off | always | gated

    @property
    def label(self) -> str:
        return self.family if self.alpha == 0 else f"{self.family} @{self.alpha}"


# family -> (prior, prf mode, version it belongs to)
FAMILIES = {
    "BM25":             ("none", "off", "baseline"),
    "In-degree":        ("indegree", "off", "v1"),
    "PageRank":         ("pagerank", "off", "v1"),
    "HITS":             ("hits", "off", "v2"),
    "PRF always":       ("none", "always", "v2"),
    "PRF gated":        ("none", "gated", "v2"),
    "PRF gated + HITS": ("hits", "gated", "v2"),
}

# alpha = 0 version of each family (what leave-one-out may fall back to)
BASE_OF = {"In-degree": "BM25", "PageRank": "BM25", "HITS": "BM25",
           "PRF gated + HITS": "PRF gated"}


def all_runs(alphas: list[float] = ALPHAS) -> list[Run]:
    out = []
    for fam, (prior, prf, _) in FAMILIES.items():
        if prior == "none":
            out.append(Run(fam, prior, 0.0, prf))
        else:
            out += [Run(fam, prior, a, prf) for a in alphas]
    return out
