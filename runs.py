"""The method configurations that pool.py and evaluate.py compare (v3).

A "family" is one method. Families with a link score are run over a grid of
alpha values (weight on the link score); the "Hybrid" family is run over a grid
of lambda values (weight on dense retrieval). Families that combine dense
retrieval with links or feedback use a fixed lambda (LAM_FIXED), chosen before
any results were seen, so that judging stays manageable.

Every family uses BM25 with heading weights + prefix matching ("plus"), except
"BM25 (plain)", the v1/v2 lexical baseline kept for comparison. v2 families
that did not help (in-degree, always-on feedback) are left out; their results
are in the v2 commit.
"""

from __future__ import annotations

from dataclasses import dataclass

ALPHAS = [0.05, 0.1, 0.2]      # link weight grid
LAMBDAS = [0.3, 0.5, 0.7]      # dense weight grid for the Hybrid family
LAM_FIXED = 0.5                # dense weight inside the combined families


@dataclass(frozen=True)
class Run:
    family: str
    prior: str = "none"    # none | indegree | pagerank | hits
    alpha: float = 0.0
    prf: str = "off"       # off | always | gated
    lexical: str = "plus"  # plus = heading weights + prefix matching; plain = v1 BM25
    lam: float = 0.0       # dense weight: 0 = BM25 only, 1 = dense only

    @property
    def label(self) -> str:
        params = []
        if FAMILIES[self.family]["sweep"] == "lam":
            params.append(f"lambda={self.lam}")
        if self.prior != "none":
            params.append(f"alpha={self.alpha}")
        return self.family + (f" ({', '.join(params)})" if params else "")

    @property
    def needs_dense(self) -> bool:
        return self.lam > 0


# family -> settings; "sweep" says which parameter varies ("alpha", "lam" or None)
FAMILIES = {
    "BM25 (plain)":              dict(version="v1", lexical="plain", sweep=None),
    "BM25":                      dict(version="v3", sweep=None),
    "PageRank":                  dict(version="v1", prior="pagerank", sweep="alpha"),
    "HITS":                      dict(version="v2", prior="hits", sweep="alpha"),
    "PRF gated":                 dict(version="v2", prf="gated", sweep=None),
    "Dense":                     dict(version="v3", lam=1.0, sweep=None),
    "Hybrid":                    dict(version="v3", sweep="lam"),
    "Hybrid + HITS":             dict(version="v3", lam=LAM_FIXED, prior="hits", sweep="alpha"),
    "Hybrid + PRF gated":        dict(version="v3", lam=LAM_FIXED, prf="gated", sweep=None),
    "Hybrid + PRF gated + HITS": dict(version="v3", lam=LAM_FIXED, prf="gated", prior="hits",
                                      sweep="alpha"),
}

# the alpha = 0 version of each link family (leave-one-out may fall back to it)
BASE = {
    "PageRank": Run("BM25"),
    "HITS": Run("BM25"),
    "Hybrid + HITS": Run("Hybrid", lam=LAM_FIXED),
    "Hybrid + PRF gated + HITS": Run("Hybrid + PRF gated", prf="gated", lam=LAM_FIXED),
}


def family_runs(fam: str) -> list[Run]:
    spec = FAMILIES[fam]
    base = dict(prior=spec.get("prior", "none"), prf=spec.get("prf", "off"),
                lexical=spec.get("lexical", "plus"), lam=spec.get("lam", 0.0))
    if spec["sweep"] == "alpha":
        return [Run(fam, alpha=a, **base) for a in ALPHAS]
    if spec["sweep"] == "lam":
        return [Run(fam, **{**base, "lam": l}) for l in LAMBDAS]
    return [Run(fam, **base)]


def all_runs(dense: bool = True) -> list[Run]:
    runs = [r for fam in FAMILIES for r in family_runs(fam)]
    return runs if dense else [r for r in runs if not r.needs_dense]
