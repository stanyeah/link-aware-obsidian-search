"""Query-dependent link analysis: HITS (Kleinberg, 1999).

Each note gets two scores, computed only on notes related to the query:
    authority(p) = sum of hub(q) over notes q that link to p   ("good answer")
    hub(p)       = sum of authority(q) over notes q p links to ("good directory")
Both are normalized after every round and repeated until they stop changing.

Base set (Kleinberg's construction):
    root set  = BM25's top `root_size` notes for the query
    base set  = root set + every note a root note links to
                + up to `max_in` notes linking to each root note
                  (the ones that match the query best, so a note with 60
                  incoming links can't flood the set)

Unlike PageRank, the scores change with every query: a note only gets credit
from links among notes related to *this* query.

Navigation links are dropped. Kleinberg removed "intrinsic" (same-site,
navigational) links before running HITS; the equivalent here is links to or from
navigation hubs (graph.hubs: Settings, Command palette, ...), which almost every
note links to regardless of topic. Without this, Settings enters nearly every
base set and becomes the top authority for unrelated queries.
"""


from __future__ import annotations

import math


def base_set(notes: dict, in_links: dict[str, set[str]], root: list[str],
             text_score: dict[str, float], max_in: int = 5,
             skip: set[str] = frozenset()) -> set[str]:
    base = set(root)
    for r in root:
        base |= notes[r].links - skip
        linkers = sorted(in_links[r] - skip, key=lambda n: (-text_score.get(n, 0.0), n))
        base |= set(linkers[:max_in])
    return base


def hits(notes: dict, base: set[str], iters: int = 100, tol: float = 1e-10,
         skip: set[str] = frozenset()) -> tuple[dict[str, float], dict[str, float]]:
    """Return (authority, hub) scores for the notes in `base`, each scaled to 0..1.
    Links to or from notes in `skip` are ignored."""
    edges = {p: [q for q in notes[p].links if q in base and q != p and q not in skip]
             if p not in skip else [] for p in base}
    auth = {p: 1.0 for p in base}
    hub = {p: 1.0 for p in base}
    for _ in range(iters):
        new_auth = {p: 0.0 for p in base}
        for p, targets in edges.items():
            for q in targets:
                new_auth[q] += hub[p]
        new_hub = {p: sum(new_auth[q] for q in edges[p]) for p in base}
        for vec in (new_auth, new_hub):
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for p in vec:
                vec[p] /= norm
        delta = sum(abs(new_auth[p] - auth[p]) for p in base)
        auth, hub = new_auth, new_hub
        if delta < tol:
            break
    top_a, top_h = max(auth.values(), default=0) or 1.0, max(hub.values(), default=0) or 1.0
    return ({p: v / top_a for p, v in auth.items()}, {p: v / top_h for p, v in hub.items()})


def query_authority(notes: dict, in_links: dict[str, set[str]], ranked: list[tuple[str, float]],
                    root_size: int = 20, max_in: int = 5,
                    skip: set[str] = frozenset()) -> dict[str, float]:
    """Authority scores (0..1) for one query, from BM25's ranked (id, score) list.
    `skip`: navigation hubs whose links are ignored (see module docstring)."""
    text_score = dict(ranked)
    root = [nid for nid, _ in ranked[:root_size]]
    if not root:
        return {}
    base = base_set(notes, in_links, root, text_score, max_in, skip)
    auth, _ = hits(notes, base, skip=skip)
    return auth
