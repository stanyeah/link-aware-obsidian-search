"""Step 6: score every method against the relevance judgments.

Metrics (per query, then averaged):
    nDCG@10  graded: gain = 2^grade - 1, discount = log2(rank + 1)
    MRR      1 / rank of the first note graded 2 ("exactly what I wanted")
Queries with no note graded >= 1 are left out of nDCG; queries with no note
graded 2 are left out of MRR.

Methods: BM25 alone, and BM25 + in-degree / PageRank over a grid of alphas.

Also reports
    - judged coverage@10: share of top-10 results that have a judgment
    - leave-one-out alpha: alpha picked on 39 queries, scored on the 40th,
      so the "best alpha" number is not tuned on the queries it is scored on
    - paired randomization test vs BM25 (two-sided, per-query differences)
    - wins / losses / ties per query vs BM25
    - failure cases: queries where the link prior hurt most, with the notes
      that jumped above the right answer
    - agreement with a second assessor (--qrels2), Cohen's kappa

Usage:
    python evaluate.py
    python evaluate.py --qrels2 qrels_claude.tsv
Creates results/ with results.csv, per_query.csv, alpha_sweep.png, report.txt
"""

import csv
import math
import random
from pathlib import Path

from judge import load_qrels
from queries import load_queries
from search import Searcher

ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
PRIORS = ("indegree", "pagerank")


# --- metrics -----------------------------------------------------------------
def ndcg_at_10(ranking: list[str], grades: dict[str, int]) -> float | None:
    ideal = sorted(grades.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg == 0:
        return None
    dcg = sum((2 ** grades.get(n, 0) - 1) / math.log2(i + 2) for i, n in enumerate(ranking[:10]))
    return dcg / idcg


def reciprocal_rank(ranking: list[str], grades: dict[str, int]) -> float | None:
    if 2 not in grades.values():
        return None
    for i, n in enumerate(ranking):
        if grades.get(n, 0) == 2:
            return 1 / (i + 1)
    return 0.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def randomization_test(a: list[float], b: list[float], trials: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization test on the mean difference."""
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = sum(1 for _ in range(trials)
               if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12)
    return (hits + 1) / (trials + 1)


def cohen_kappa(pairs: list[tuple[int, int]], weighted: bool = False) -> float:
    cats = [0, 1, 2]
    n = len(pairs)
    w = (lambda i, j: abs(i - j) / 2) if weighted else (lambda i, j: float(i != j))
    obs = sum(w(a, b) for a, b in pairs) / n
    pa = {c: sum(1 for a, _ in pairs if a == c) / n for c in cats}
    pb = {c: sum(1 for _, b in pairs if b == c) / n for c in cats}
    exp = sum(w(i, j) * pa[i] * pb[j] for i in cats for j in cats)
    return 1 - obs / exp


# --- main --------------------------------------------------------------------
def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate all methods.")
    ap.add_argument("--queries", default="queries.tsv")
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--qrels", default="qrels.tsv")
    ap.add_argument("--qrels2", help="second assessor's judgments, for agreement")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    report: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        report.append(line)

    queries = load_queries(args.queries)
    qtype = {q.id: q.type for q in queries}
    qrels_flat = load_qrels(Path(args.qrels))
    qrels: dict[str, dict[str, int]] = {}
    for (qid, nid), g in qrels_flat.items():
        qrels.setdefault(qid, {})[nid] = g
    searcher = Searcher(args.vault)

    runs = [("bm25", 0.0)] + [(p, a) for p in PRIORS for a in ALPHAS]

    # per_query[(prior, alpha)][qid] = (ndcg, rr, ranking)
    per_query: dict[tuple[str, float], dict[str, tuple]] = {}
    coverage: dict[tuple[str, float], float] = {}
    for prior, alpha in runs:
        judged = total = 0
        per_query[(prior, alpha)] = {}
        for q in queries:
            ranking = [n for n, _ in searcher.search(q.text, "none" if prior == "bm25" else prior,
                                                     alpha, k=100)]
            grades = qrels.get(q.id, {})
            per_query[(prior, alpha)][q.id] = (ndcg_at_10(ranking, grades),
                                               reciprocal_rank(ranking, grades), ranking)
            judged += sum(1 for n in ranking[:10] if n in grades)
            total += len(ranking[:10])
        coverage[(prior, alpha)] = judged / total if total else 1.0

    def scores(run, metric, qids=None):
        idx = 0 if metric == "ndcg" else 1
        return [per_query[run][q][idx] for q in (qids or [q.id for q in queries])]

    # --- main table
    say(f"{len(queries)} queries ({sum(t == 'known' for t in qtype.values())} known-item, "
        f"{sum(t == 'topic' for t in qtype.values())} topic), {len(qrels_flat)} judgments")
    no_rel = [q.id for q in queries if not any(g > 0 for g in qrels.get(q.id, {}).values())]
    no_exact = [q.id for q in queries if 2 not in qrels.get(q.id, {}).values()]
    if no_rel:
        say(f"no relevant note judged (left out of nDCG): {', '.join(no_rel)}")
    if no_exact:
        say(f"no note graded 2 (left out of MRR): {', '.join(no_exact)}")
    say("unjudged notes in a top 10 count as not relevant; coverage column shows how many were judged\n")

    rows = []
    for run in runs:
        rows.append({"prior": run[0], "alpha": run[1],
                     "ndcg10": mean(scores(run, "ndcg")), "mrr": mean(scores(run, "rr")),
                     "ndcg10_known": mean(scores(run, "ndcg", [q for q in qtype if qtype[q] == "known"])),
                     "ndcg10_topic": mean(scores(run, "ndcg", [q for q in qtype if qtype[q] == "topic"])),
                     "coverage10": coverage[run]})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    say(f"{'method':<11}{'alpha':>6}{'nDCG@10':>10}{'MRR':>8}{'known':>8}{'topic':>8}{'judged@10':>11}")
    for r in rows:
        say(f"{r['prior']:<11}{r['alpha']:>6}{r['ndcg10']:>10.3f}{r['mrr']:>8.3f}"
            f"{r['ndcg10_known']:>8.3f}{r['ndcg10_topic']:>8.3f}{r['coverage10']:>10.0%}")

    # --- best alpha per prior (in-sample) + leave-one-out
    base = ("bm25", 0.0)
    say("\nBest alpha per prior vs BM25 (nDCG@10)")
    best = {}
    for p in PRIORS:
        cand = [(p, a) for a in ALPHAS]
        best[p] = max(cand, key=lambda r: mean(scores(r, "ndcg")))
        a = scores(best[p], "ndcg")
        b = scores(base, "ndcg")
        wins = sum(1 for x, y in zip(a, b) if x is not None and x > y + 1e-9)
        losses = sum(1 for x, y in zip(a, b) if x is not None and x < y - 1e-9)
        ties = sum(1 for x in a if x is not None) - wins - losses
        say(f"  {p:<9} best alpha={best[p][1]:<5} nDCG@10 {mean(a):.3f} vs {mean(b):.3f} "
            f"(diff {mean(a) - mean(b):+.3f}, p={randomization_test(a, b):.3f}); "
            f"wins/losses/ties vs BM25: {wins}/{losses}/{ties}")

        # leave-one-out: choose alpha (including 0 = BM25) without the held-out query
        grid = [base] + cand
        loo = []
        for q in queries:
            others = [o.id for o in queries if o.id != q.id]
            pick = max(grid, key=lambda r: mean(scores(r, "ndcg", others)))
            loo.append(per_query[pick][q.id][0])
        say(f"  {'':<9} leave-one-out nDCG@10 {mean(loo):.3f} "
            f"(alpha chosen without the scored query; {mean(loo) - mean(b):+.3f} vs BM25)")

    # --- per-query file
    with open(out / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "type", "query", "bm25_ndcg10", "bm25_rr",
                    *[f"{p}@{best[p][1]}_{m}" for p in PRIORS for m in ("ndcg10", "rr")]])
        for q in queries:
            row = [q.id, q.type, q.text, *[round(x, 4) if x is not None else "" for x in per_query[base][q.id][:2]]]
            for p in PRIORS:
                row += [round(x, 4) if x is not None else "" for x in per_query[best[p]][q.id][:2]]
            w.writerow(row)

    # --- failure cases: biggest nDCG drops for the best PageRank run
    say("\nLargest losses vs BM25 (best PageRank run): what jumped above the answer")
    run = best["pagerank"]
    drops = []
    for q in queries:
        a, b = per_query[run][q.id][0], per_query[base][q.id][0]
        if a is not None and a < b - 1e-9:
            drops.append((b - a, q))
    for d, q in sorted(drops, key=lambda x: -x[0])[:5]:
        grades = qrels.get(q.id, {})
        old, new = per_query[base][q.id][2][:10], per_query[run][q.id][2][:10]
        say(f"  {q.id} \"{q.text}\"  nDCG {per_query[base][q.id][0]:.2f} -> {per_query[run][q.id][0]:.2f}")
        # notes that moved up past a better-graded note
        risers = [n for n in new if n in old and new.index(n) < old.index(n)
                  and any(grades.get(m, 0) > grades.get(n, 0) for m in old[new.index(n):old.index(n)])]
        risers += [n for n in new if n not in old]
        def fmt(n):
            pos = f"{old.index(n) + 1}->{new.index(n) + 1}" if n in old else f"new->{new.index(n) + 1}"
            return f"{n.split('/')[-1]} (grade {grades.get(n, '?')}, rank {pos})"
        say(f"      moved up past better notes: {'; '.join(fmt(n) for n in risers[:3]) or '-'}")

    # --- alpha sweep plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
        xs = [0.0] + ALPHAS
        for ax, metric, label in [(axes[0], "ndcg", "nDCG@10"), (axes[1], "rr", "MRR")]:
            for p, color in zip(PRIORS, ("#2a6fdb", "#d9822b")):
                ys = [mean(scores(base, metric))] + [mean(scores((p, a), metric)) for a in ALPHAS]
                ax.plot(xs, ys, marker="o", color=color, label={"indegree": "In-degree", "pagerank": "PageRank"}[p])
            ax.axhline(mean(scores(base, metric)), color="gray", ls="--", lw=1, label="BM25 only")
            ax.set_xlabel("alpha (weight on link prior)")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.suptitle("Effect of the link prior weight")
        fig.tight_layout()
        fig.savefig(out / "alpha_sweep.png", dpi=150)
        say(f"\nplot saved: {out / 'alpha_sweep.png'}")
    except ImportError:
        say("\n(matplotlib not installed: skipped alpha_sweep.png)")

    # --- second assessor
    if args.qrels2:
        q2 = load_qrels(Path(args.qrels2))
        common = [k for k in qrels_flat if k in q2]
        pairs = [(qrels_flat[k], q2[k]) for k in common]
        agree = sum(a == b for a, b in pairs) / len(pairs)
        binary = sum((a > 0) == (b > 0) for a, b in pairs) / len(pairs)
        say(f"\nAgreement with second assessor ({args.qrels2}, {len(pairs)} shared judgments)")
        say(f"  exact grade match {agree:.1%}, relevant-vs-not match {binary:.1%}")
        say(f"  Cohen's kappa {cohen_kappa(pairs):.3f}, linearly weighted kappa {cohen_kappa(pairs, True):.3f}")
        say("  confusion (rows = primary, cols = second):  0    1    2")
        for g in (0, 1, 2):
            say(f"                                        {g}  " +
                "".join(f"{sum(1 for a, b in pairs if a == g and b == h):>4} " for h in (0, 1, 2)))

        # do the conclusions hold under the second assessor's judgments?
        qrels_b: dict[str, dict[str, int]] = {}
        for (qid, nid), g in q2.items():
            qrels_b.setdefault(qid, {})[nid] = g
        say("  same runs scored with the second assessor's judgments (nDCG@10):")
        for r in [base, best["indegree"], best["pagerank"]]:
            vals = [ndcg_at_10(per_query[r][q.id][2], qrels_b.get(q.id, {})) for q in queries]
            say(f"    {r[0]:<9} alpha={r[1]:<5} {mean(vals):.3f}")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nsaved {out}/results.csv, per_query.csv, report.txt")


if __name__ == "__main__":
    main()
