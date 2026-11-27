"""Link graph priors: in-degree and PageRank over wikilinks.

Edge A -> B means note A links to note B (duplicate links counted once).

In-degree(B) = number of notes linking to B.
PageRank(B)  = (1 - d)/N + d * sum over A->B of PR(A) / outdeg(A)
               Notes with no outgoing links spread their score evenly to all.

Both are query-independent ("priors") and normalized to 0..1 so they can be
mixed with normalized BM25 scores.
"""


from __future__ import annotations

import math


def in_degree(notes: dict) -> dict[str, int]:
    deg = {nid: 0 for nid in notes}
    for note in notes.values():
        for dest in note.links:
            deg[dest] += 1
    return deg


def in_links(notes: dict) -> dict[str, set[str]]:
    """Reverse index: note id -> ids of notes that link to it."""
    rev: dict[str, set[str]] = {nid: set() for nid in notes}
    for note in notes.values():
        for dest in note.links:
            rev[dest].add(note.id)
    return rev


def hubs(notes: dict, min_in: int = 30, min_out: int = 20) -> set[str]:
    """Navigation hubs: notes linked from or linking to a large part of the vault.

    In the Obsidian Help vault this is ~4% of notes (Settings, Command palette,
    Core plugins, ...). A link to or through one of these says little about
    whether two notes share a topic.
    """
    deg_in = in_degree(notes)
    return {nid for nid, note in notes.items()
            if deg_in[nid] >= min_in or len(note.links) >= min_out}


def pagerank(notes: dict, d: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> dict[str, float]:
    ids = list(notes)
    N = len(ids)
    pr = {nid: 1.0 / N for nid in ids}
    for _ in range(max_iter):
        dangling = sum(pr[n] for n in ids if not notes[n].links)
        new = {n: (1 - d) / N + d * dangling / N for n in ids}
        for n in ids:
            out = notes[n].links
            if out:
                share = d * pr[n] / len(out)
                for dest in out:
                    new[dest] += share
        diff = sum(abs(new[n] - pr[n]) for n in ids)
        pr = new
        if diff < tol:
            break
    return pr


def normalize(values: dict[str, float]) -> dict[str, float]:
    """Min-max scale to 0..1."""
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def priors(notes: dict) -> dict[str, dict[str, float]]:
    """Both priors, normalized: {'indegree': {...}, 'pagerank': {...}}.

    Both are log-scaled before normalizing. Link counts are heavy-tailed
    (a few hubs have 60+ links, most notes have 1-5), so on a linear scale
    one hub would get 1.0 and nearly every other note would be ~0.
    """
    return {
        "indegree": normalize({k: math.log1p(v) for k, v in in_degree(notes).items()}),
        "pagerank": normalize({k: math.log(v) for k, v in pagerank(notes).items()}),
    }


if __name__ == "__main__":
    import argparse
    from vault_parser import load_vault

    ap = argparse.ArgumentParser(description="Show the most linked notes.")
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    notes = load_vault(args.vault).notes
    deg, pr = in_degree(notes), pagerank(notes)
    zero = sum(1 for v in deg.values() if v == 0)
    print(f"{len(notes)} notes, {zero} with no incoming links\n")
    print("Top by in-degree:")
    for nid, v in sorted(deg.items(), key=lambda x: -x[1])[:args.top]:
        print(f"  {v:>4}  {nid}")
    print("\nTop by PageRank:")
    for nid, v in sorted(pr.items(), key=lambda x: -x[1])[:args.top]:
        print(f"  {v:.4f}  {nid}")
