"""Pseudo-relevance feedback (Rocchio) with a link-aware confidence gate.

Rocchio (vector space model):
    q_new = alpha * q + beta * centroid(top-k feedback notes)
The feedback notes are BM25's top `k_docs` results, assumed relevant. Each is
represented as a TF-IDF vector, (1 + ln tf) * idf, scaled to unit length; the
centroid is their average. The query keeps all its own terms and gains the
`n_terms` strongest new terms from the centroid. Every kept term (original or
new) then gets beta * centroid(term) / max centroid, so the strongest one gains
`beta`; original terms keep their weight 1 on top of that.

Risk: if the top results are wrong, the new terms pull the query further off
topic ("query drift"). The gate below decides when to trust the top results.

Link-aware gate: apply feedback only when the top `k_docs` notes are linked to
each other, i.e. at least one pair is
    - directly linked (either direction), or
    - both linked from the same parent note,
ignoring navigation hubs (graph.hubs), which link to or from everything and so
say nothing about a shared topic. This applies the idea of coherence-based
query performance prediction (Diaz 2007; Arabzadeh et al. 2021), measuring
coherence with the vault's wikilinks instead of text similarity.
"""


from __future__ import annotations

import math
from itertools import combinations

from bm25 import BM25


def is_coherent(notes: dict, in_links: dict[str, set[str]], top: list[str],
                hubs: set[str]) -> bool:
    for a, b in combinations(top, 2):
        if a in hubs or b in hubs:
            continue
        if b in notes[a].links or a in notes[b].links:
            return True
        if (in_links[a] & in_links[b]) - hubs:  # shared parent that isn't a hub
            return True
    return False


def rocchio(bm25: BM25, query: dict[str, float], feedback_ids: list[str],
            n_terms: int = 5, beta: float = 0.5) -> tuple[dict[str, float], list[str]]:
    """Return (expanded weighted query, list of added terms)."""
    centroid: dict[str, float] = {}
    for nid in feedback_ids:
        counts = bm25.tf[bm25.index[nid]]
        vec = {t: (1 + math.log(f)) * bm25.idf[t] for t, f in counts.items() if len(t) > 2}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        for t, v in vec.items():
            centroid[t] = centroid.get(t, 0.0) + v / norm / len(feedback_ids)
    if not centroid:
        return dict(query), []

    new_terms = [t for t, _ in sorted(centroid.items(), key=lambda x: (-x[1], x[0]))
                 if t not in query][:n_terms]
    keep = set(query) | set(new_terms)
    top = max(centroid[t] for t in keep if t in centroid)
    expanded = dict(query)
    for t in keep:
        expanded[t] = expanded.get(t, 0.0) + beta * centroid.get(t, 0.0) / top
    return expanded, new_terms
