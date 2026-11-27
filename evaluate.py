"""Step 6: score every method against the relevance judgments.

Metrics (per query, then averaged):
    nDCG@10  graded: gain = 2^grade - 1, discount = log2(rank + 1)
    MRR      1 / rank of the first note graded 2 ("exactly what I wanted")
Queries with no note graded >= 1 are left out of nDCG; queries with no note
graded 2 are left out of MRR. Unjudged notes count as not relevant; the
judged@10 column shows how much of each run's top 10 was judged.

Methods: see runs.py. Families with a link prior are run over a grid of alphas.

Also reports
    - leave-one-out alpha: alpha picked on 39 queries, scored on the 40th, so the
      number for a family is not tuned on the queries it is scored on
    - paired randomization test vs BM25 (two-sided, per-query nDCG differences)
    - wins / losses / ties per query vs BM25
    - feedback gate: does "linked top results" pick the queries where
      feedback helps?
    - failure cases for the best method
    - agreement with a second assessor (--qrels2), Cohen's kappa

Usage:
    python evaluate.py --qrels2 qrels_claude.tsv
Creates results/ with results.csv, per_query.csv, alpha_sweep.png, report.txt
"""


from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from judge import load_qrels
from queries import load_queries
from runs import ALPHAS, BASE_OF, FAMILIES, Run, all_runs
from search import Searcher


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


def randomization_test(a: list, b: list, trials: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization test on the mean difference."""
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = sum(1 for _ in range(trials)
               if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12)
    return (hits + 1) / (trials + 1)


def win_loss(a: list, b: list) -> tuple[int, int, int]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    w = sum(1 for x, y in pairs if x > y + 1e-9)
    l = sum(1 for x, y in pairs if x < y - 1e-9)
    return w, l, len(pairs) - w - l


def cohen_kappa(pairs: list[tuple[int, int]], weighted: bool = False) -> float:
    cats = [0, 1, 2]
    n = len(pairs)
    w = (lambda i, j: abs(i - j) / 2) if weighted else (lambda i, j: float(i != j))
    obs = sum(w(a, b) for a, b in pairs) / n
    pa = {c: sum(1 for a, _ in pairs if a == c) / n for c in cats}
    pb = {c: sum(1 for _, b in pairs if b == c) / n for c in cats}
    exp = sum(w(i, j) * pa[i] * pb[j] for i in cats for j in cats)
    return 1 - obs / exp


def nested(flat: dict[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (qid, nid), g in flat.items():
        out.setdefault(qid, {})[nid] = g
    return out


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
    qids = [q.id for q in queries]
    qtype = {q.id: q.type for q in queries}
    qrels_flat = load_qrels(Path(args.qrels))
    qrels = nested(qrels_flat)
    searcher = Searcher(args.vault)
    runs = all_runs()

    # res[run][qid] = (ndcg, rr, ranking); applied[run][qid] = feedback used?
    res: dict[Run, dict[str, tuple]] = {}
    applied: dict[Run, dict[str, bool]] = {}
    coverage: dict[Run, float] = {}
    for run in runs:
        res[run], applied[run] = {}, {}
        judged = total = 0
        for q in queries:
            ranking = [n for n, _ in searcher.search(q.text, run.prior, run.alpha, k=100, prf=run.prf)]
            applied[run][q.id] = searcher.last.prf_applied
            grades = qrels.get(q.id, {})
            res[run][q.id] = (ndcg_at_10(ranking, grades), reciprocal_rank(ranking, grades), ranking)
            judged += sum(1 for n in ranking[:10] if n in grades)
            total += len(ranking[:10])
        coverage[run] = judged / total if total else 1.0

    def nd(run, ids=None):
        return [res[run][q][0] for q in (ids or qids)]

    def rr(run, ids=None):
        return [res[run][q][1] for q in (ids or qids)]

    family_runs = {f: [r for r in runs if r.family == f] for f in FAMILIES}
    bm25 = family_runs["BM25"][0]

    # --- header
    say(f"{len(queries)} queries ({sum(t == 'known' for t in qtype.values())} known-item, "
        f"{sum(t == 'topic' for t in qtype.values())} topic), {len(qrels_flat)} judgments")
    no_rel = [q for q in qids if not any(g > 0 for g in qrels.get(q, {}).values())]
    no_exact = [q for q in qids if 2 not in qrels.get(q, {}).values()]
    if no_rel:
        say(f"no relevant note judged (left out of nDCG): {', '.join(no_rel)}")
    if no_exact:
        say(f"no note graded 2 (left out of MRR): {', '.join(no_exact)}")

    # --- full sweep to CSV
    known = [q for q in qids if qtype[q] == "known"]
    topic = [q for q in qids if qtype[q] == "topic"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "version", "alpha", "ndcg10", "mrr", "ndcg10_known", "ndcg10_topic", "judged10"])
        for r in runs:
            w.writerow([r.family, FAMILIES[r.family][2], r.alpha,
                        *(round(x, 4) for x in (mean(nd(r)), mean(rr(r)), mean(nd(r, known)),
                                                mean(nd(r, topic)), coverage[r]))])

    # --- summary: best alpha per family + leave-one-out
    best: dict[str, Run] = {}
    loo: dict[str, list] = {}
    for fam, fr in family_runs.items():
        best[fam] = max(fr, key=lambda r: mean(nd(r)))
        grid = fr + ([family_runs[BASE_OF[fam]][0]] if fam in BASE_OF else [])
        if len(grid) == 1:
            loo[fam] = nd(grid[0])
            continue
        loo[fam] = []
        for q in qids:
            others = [o for o in qids if o != q]
            pick = max(grid, key=lambda r: mean(nd(r, others)))
            loo[fam].append(res[pick][q][0])

    say("\nSummary (nDCG@10 and MRR at each family's best alpha; LOO = alpha chosen"
        " without the scored query)")
    say(f"{'method':<18}{'ver':<9}{'alpha':>6}{'nDCG@10':>9}{'MRR':>7}{'known':>7}{'topic':>7}"
        f"{'LOO':>7}{'vs BM25':>9}{'p':>7}{'W/L/T':>10}{'judged':>8}")
    for fam, r in best.items():
        diff = mean(loo[fam]) - mean(nd(bm25))
        p = randomization_test(loo[fam], nd(bm25)) if fam != "BM25" else float("nan")
        wl = "/".join(map(str, win_loss(loo[fam], nd(bm25)))) if fam != "BM25" else "-"
        say(f"{fam:<18}{FAMILIES[fam][2]:<9}{(r.alpha if r.prior != 'none' else '-'):>6}"
            f"{mean(nd(r)):>9.3f}{mean(rr(r)):>7.3f}{mean(nd(r, known)):>7.3f}{mean(nd(r, topic)):>7.3f}"
            f"{mean(loo[fam]):>7.3f}{diff:>+9.3f}{p:>7.3f}{wl:>10}{coverage[r]:>8.0%}")
    say("  vs BM25, p and W/L/T compare the LOO scores with BM25 (randomization test, 10k trials)")

    # --- feedback gate analysis
    always, gated = family_runs["PRF always"][0], family_runs["PRF gated"][0]
    say("\nFeedback gate: does 'top 3 results are linked' pick the queries where feedback helps?")
    for label, on in (("gate on (linked)", True), ("gate off (not linked)", False)):
        ids = [q for q in qids if applied[gated][q] == on and nd(bm25, [q])[0] is not None]
        if not ids:
            continue
        deltas = [res[always][q][0] - res[bm25][q][0] for q in ids]
        helped = sum(d > 1e-9 for d in deltas)
        hurt = sum(d < -1e-9 for d in deltas)
        say(f"  {label:<22} {len(ids):>2} queries: always-on feedback changes nDCG by "
            f"{mean(deltas):+.3f} on average (helped {helped}, hurt {hurt}, same {len(ids) - helped - hurt})")

    # --- per-query file
    cols = [bm25] + [best[f] for f in FAMILIES if f != "BM25"]
    with open(out / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "type", "query", "feedback_gate_on",
                    *[f"{r.label}_ndcg10" for r in cols], *[f"{r.label}_rr" for r in cols]])
        for q in queries:
            fmt = lambda x: "" if x is None else round(x, 4)
            w.writerow([q.id, q.type, q.text, applied[gated][q.id],
                        *[fmt(res[r][q.id][0]) for r in cols], *[fmt(res[r][q.id][1]) for r in cols]])

    # --- failure cases for the best v2 method
    v2_best = max((f for f in FAMILIES if FAMILIES[f][2] == "v2"), key=lambda f: mean(loo[f]))
    run = best[v2_best]
    say(f"\nLargest losses vs BM25 for the best v2 method ({run.label})")
    drops = sorted(((res[bm25][q][0] - res[run][q][0], q) for q in qids
                    if res[run][q][0] is not None and res[run][q][0] < res[bm25][q][0] - 1e-9),
                   reverse=True)
    for d, qid in drops[:5]:
        q = next(x for x in queries if x.id == qid)
        grades = qrels.get(qid, {})
        old, new = res[bm25][qid][2][:10], res[run][qid][2][:10]
        risers = [n for n in new if n not in old or new.index(n) < old.index(n)]
        risers = [n for n in risers if grades.get(n, 0) == 0][:3]
        lost = [n for n in old if grades.get(n, 0) > 0 and n not in new][:2]
        note = f"; feedback added: {', '.join(searcher.last.added_terms)}" if run.prf != "off" else ""
        if run.prf != "off":
            searcher.search(q.text, run.prior, run.alpha, prf=run.prf)
            note = (f"; feedback added: {', '.join(searcher.last.added_terms)}"
                    if searcher.last.prf_applied else "; feedback skipped")
        say(f"  {qid} \"{q.text}\"  nDCG {res[bm25][qid][0]:.2f} -> {res[run][qid][0]:.2f}{note}")
        say(f"      moved up (not relevant): {', '.join(n.split('/')[-1] for n in risers) or '-'}"
            f"   dropped out of top 10 (relevant): {', '.join(n.split('/')[-1] for n in lost) or '-'}")

    # --- alpha sweep plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        xs = [0.0] + ALPHAS
        lines = [("In-degree", "#9aa5b1", "BM25"), ("PageRank", "#5b6b7c", "BM25"),
                 ("HITS", "#2a6fdb", "BM25"), ("PRF gated + HITS", "#d9822b", "PRF gated")]
        for ax, metric, label in [(axes[0], nd, "nDCG@10"), (axes[1], rr, "MRR")]:
            for fam, color, base in lines:
                ys = [mean(metric(family_runs[base][0]))] + [mean(metric(r)) for r in family_runs[fam]]
                ax.plot(xs, ys, marker="o", ms=4, color=color, label=fam)
            for fam, ls in (("BM25", "--"), ("PRF always", ":"), ("PRF gated", "-.")):
                ax.axhline(mean(metric(family_runs[fam][0])), color="gray", ls=ls, lw=1, label=fam)
            ax.set_xlabel("alpha (weight on link score)")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("Link score weight, v1 (global priors) vs v2 (HITS, feedback)")
        fig.tight_layout()
        fig.savefig(out / "alpha_sweep.png", dpi=150)
        say(f"\nplot saved: {out / 'alpha_sweep.png'}")
    except ImportError:
        say("\n(matplotlib not installed: skipped alpha_sweep.png)")

    # --- second assessor
    if args.qrels2:
        q2 = load_qrels(Path(args.qrels2))
        pairs = [(qrels_flat[k], q2[k]) for k in qrels_flat if k in q2]
        say(f"\nAgreement with second assessor ({args.qrels2}, {len(pairs)} shared judgments)")
        say(f"  exact grade match {sum(a == b for a, b in pairs) / len(pairs):.1%}, "
            f"relevant-vs-not match {sum((a > 0) == (b > 0) for a, b in pairs) / len(pairs):.1%}")
        say(f"  Cohen's kappa {cohen_kappa(pairs):.3f}, linearly weighted kappa {cohen_kappa(pairs, True):.3f}")
        say("  confusion (rows = primary, cols = second):  0    1    2")
        for g in (0, 1, 2):
            say(f"                                        {g}  " +
                "".join(f"{sum(1 for a, b in pairs if a == g and b == h):>4} " for h in (0, 1, 2)))
        qrels_b = nested(q2)
        say("  each family's best run scored with the second assessor's judgments (nDCG@10):")
        for fam, r in best.items():
            vals = [ndcg_at_10(res[r][q][2], qrels_b.get(q, {})) for q in qids]
            say(f"    {r.label:<24} {mean(vals):.3f}")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nsaved {out}/results.csv, per_query.csv, report.txt")


if __name__ == "__main__":
    main()
