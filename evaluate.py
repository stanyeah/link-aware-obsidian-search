"""Step 6: score every method against the relevance judgments.

Metrics (per query, then averaged):
    nDCG@10  graded: gain = 2^grade - 1, discount = log2(rank + 1)
    MRR      1 / rank of the first note graded 2 ("exactly what I wanted")
Queries with no note graded >= 1 are left out of nDCG; queries with no note
graded 2 are left out of MRR. Unjudged notes count as not relevant; the
judged@10 column shows how much of each run's top 10 was judged.

Methods: see runs.py. Link families are run over a grid of alphas, the Hybrid
family over a grid of dense weights (lambda). Dense runs need fastembed; without
it they are skipped.

Also reports
    - leave-one-out alpha: alpha picked on 39 queries, scored on the 40th, so the
      number for a family is not tuned on the queries it is scored on
    - paired randomization test vs BM25 (two-sided, per-query nDCG differences)
    - wins / losses / ties per query vs BM25
    - feedback gate: how often it fires and what it does when it does
    - failure cases for the best v3 method
    - agreement with a second assessor (--qrels2), Cohen's kappa

Usage:
    python evaluate.py                       # main result: 100 queries -> results/all100/
    python evaluate.py --queries queries.tsv --qrels qrels.tsv \
        --qrels2 qrels_claude.tsv --out results/orig40_human   # original 40, human judgments
Writes results.csv, per_query.csv, alpha_sweep.png and report.txt to --out.
"""


from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from dense import available as dense_available
from judge import load_qrels
from pool import make_searchers, run_search
from queries import load_queries
from runs import ALPHAS, BASE, FAMILIES, LAM_FIXED, Run, all_runs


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
    ap.add_argument("--queries", nargs="+", default=["queries.tsv", "queries_new.tsv"])
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("--qrels", default="qrels_claude.tsv",
                    help="judgments to score against (default: full set, all 100 queries)")
    ap.add_argument("--qrels2", default="qrels.tsv",
                    help="second assessor's judgments, for agreement (\"\" to skip)")
    ap.add_argument("--no-dense", action="store_true", help="skip dense runs")
    ap.add_argument("--out", default="results/all100")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        report.append(line)

    use_dense = not args.no_dense and dense_available()
    if not use_dense and not args.no_dense:
        say("warning: fastembed not installed, dense runs skipped (pip install fastembed)")
    runs = all_runs(dense=use_dense)
    fams = [f for f in FAMILIES if any(r.family == f for r in runs)]
    fam_runs = {f: [r for r in runs if r.family == f] for f in fams}

    query_files = {f: [q.id for q in load_queries(f)] for f in args.queries}
    queries = [q for f in args.queries for q in load_queries(f)]
    qids = [q.id for q in queries]
    qtype = {q.id: q.type for q in queries}
    qrels_flat = {k: g for k, g in load_qrels(Path(args.qrels)).items() if k[0] in qtype}
    qrels = nested(qrels_flat)
    searchers = make_searchers(args.vault)

    # res[run][qid] = (ndcg, rr, ranking); applied[run][qid] = feedback used?
    res: dict[Run, dict[str, tuple]] = {}
    applied: dict[Run, dict[str, bool]] = {}
    coverage: dict[Run, float] = {}
    for run in runs:
        res[run], applied[run] = {}, {}
        judged = total = 0
        for q in queries:
            ranking = [n for n, _ in run_search(searchers, run, q.text, 100)]
            applied[run][q.id] = searchers[run.lexical].last.prf_applied
            grades = qrels.get(q.id, {})
            res[run][q.id] = (ndcg_at_10(ranking, grades), reciprocal_rank(ranking, grades), ranking)
            judged += sum(1 for n in ranking[:10] if n in grades)
            total += len(ranking[:10])
        coverage[run] = judged / total if total else 1.0

    def nd(run, ids=None):
        return [res[run][q][0] for q in (ids or qids)]

    def rr(run, ids=None):
        return [res[run][q][1] for q in (ids or qids)]

    bm25 = Run("BM25")

    # --- header
    say(f"{len(queries)} queries ({sum(t == 'known' for t in qtype.values())} known-item, "
        f"{sum(t == 'topic' for t in qtype.values())} topic) from {', '.join(args.queries)}; "
        f"{len(qrels_flat)} judgments from {args.qrels}")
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
        w.writerow(["run", "family", "version", "alpha", "lambda", "ndcg10", "mrr",
                    "ndcg10_known", "ndcg10_topic", "judged10"])
        for r in runs:
            w.writerow([r.label, r.family, FAMILIES[r.family]["version"], r.alpha, r.lam,
                        *(round(x, 4) for x in (mean(nd(r)), mean(rr(r)), mean(nd(r, known)),
                                                mean(nd(r, topic)), coverage[r]))])

    # --- summary: best setting per family + leave-one-out
    best: dict[str, Run] = {}
    loo: dict[str, list] = {}
    for fam in fams:
        fr = fam_runs[fam]
        best[fam] = max(fr, key=lambda r: mean(nd(r)))
        grid = fr + ([BASE[fam]] if fam in BASE and BASE[fam] in res else [])
        if len(grid) == 1:
            loo[fam] = nd(grid[0])
            continue
        loo[fam] = []
        for q in qids:
            others = [o for o in qids if o != q]
            pick = max(grid, key=lambda r: mean(nd(r, others)))
            loo[fam].append(res[pick][q][0])

    say("\nSummary: each family at its best setting; LOO = setting chosen without the scored query")
    say(f"{'method':<27}{'ver':<4}{'setting':>13}{'nDCG@10':>9}{'MRR':>7}{'known':>7}{'topic':>7}"
        f"{'LOO':>7}{'vs BM25':>9}{'p':>7}{'W/L/T':>10}{'judged':>8}")
    for fam in fams:
        r = best[fam]
        sweep = FAMILIES[fam]["sweep"]
        setting = f"a={r.alpha}" if sweep == "alpha" else f"l={r.lam}" if sweep == "lam" else "-"
        is_base = fam == "BM25"
        diff = mean(loo[fam]) - mean(nd(bm25))
        p = float("nan") if is_base else randomization_test(loo[fam], nd(bm25))
        wl = "-" if is_base else "/".join(map(str, win_loss(loo[fam], nd(bm25))))
        say(f"{fam:<27}{FAMILIES[fam]['version']:<4}{setting:>13}{mean(nd(r)):>9.3f}{mean(rr(r)):>7.3f}"
            f"{mean(nd(r, known)):>7.3f}{mean(nd(r, topic)):>7.3f}{mean(loo[fam]):>7.3f}"
            f"{diff:>+9.3f}{p:>7.3f}{wl:>10}{coverage[r]:>8.0%}")
    say("  vs BM25 / p / W/L/T: LOO scores vs BM25 with heading weights + prefix matching"
        " (paired randomization test, 10k trials)")
    say(f"  combined dense families use lambda={LAM_FIXED} (fixed in advance)")

    # --- do links still help once dense retrieval is in? (same lambda, same feedback)
    pairs = [("Hybrid + HITS", Run("Hybrid", lam=LAM_FIXED)),
             ("Hybrid + PRF gated", Run("Hybrid", lam=LAM_FIXED)),
             ("Hybrid + PRF gated + HITS", Run("Hybrid + PRF gated", prf="gated", lam=LAM_FIXED))]
    lines = []
    for fam, base in pairs:
        if fam in loo and base in res:
            a, b = loo[fam], nd(base)
            lines.append(f"  {fam:<27} vs {base.label:<28} {mean(a) - mean(b):+.3f} "
                         f"(p={randomization_test(a, b):.3f}, W/L/T {'/'.join(map(str, win_loss(a, b)))})")
    if lines:
        say("\nOn top of dense retrieval: does adding links or link-gated feedback help? (LOO nDCG@10)")
        for line in lines:
            say(line)

    # --- feedback gate
    gated = Run("PRF gated", prf="gated")
    if gated in res:
        on = [q for q in qids if applied[gated][q] and res[bm25][q][0] is not None]
        off = [q for q in qids if not applied[gated][q] and res[bm25][q][0] is not None]
        deltas = [res[gated][q][0] - res[bm25][q][0] for q in on]
        say(f"\nFeedback gate: fired on {len(on)} of {len(on) + len(off)} queries; where it fired, "
            f"nDCG changed by {mean(deltas):+.3f} on average (helped {sum(d > 1e-9 for d in deltas)}, "
            f"hurt {sum(d < -1e-9 for d in deltas)})")

    # --- per-query file
    cols = [bm25] + [best[f] for f in fams if f != "BM25"]
    with open(out / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "type", "query", *[f"{r.label} ndcg10" for r in cols],
                    *[f"{r.label} rr" for r in cols]])
        fmt = lambda x: "" if x is None else round(x, 4)
        for q in queries:
            w.writerow([q.id, q.type, q.text, *[fmt(res[r][q.id][0]) for r in cols],
                        *[fmt(res[r][q.id][1]) for r in cols]])

    # --- failure cases for the best v3 method
    v3 = [f for f in fams if FAMILIES[f]["version"] == "v3" and f != "BM25"]
    if v3:
        top_fam = max(v3, key=lambda f: mean(loo[f]))
        run = best[top_fam]
        say(f"\nLargest losses vs BM25 for the best v3 method ({run.label})")
        drops = sorted(((res[bm25][q][0] - res[run][q][0], q) for q in qids
                        if res[run][q][0] is not None and res[run][q][0] < res[bm25][q][0] - 1e-9),
                       reverse=True)
        for _, qid in drops[:5]:
            q = next(x for x in queries if x.id == qid)
            grades = qrels.get(qid, {})
            old, new = res[bm25][qid][2][:10], res[run][qid][2][:10]
            risers = [n for n in new if (n not in old or new.index(n) < old.index(n))
                      and grades.get(n, 0) == 0][:3]
            lost = [n for n in old if grades.get(n, 0) > 0 and n not in new][:2]
            say(f"  {qid} \"{q.text}\"  nDCG {res[bm25][qid][0]:.2f} -> {res[run][qid][0]:.2f}")
            say(f"      moved up (not relevant): {', '.join(n.split('/')[-1] for n in risers) or '-'}"
                f"   dropped out of top 10 (relevant): {', '.join(n.split('/')[-1] for n in lost) or '-'}")

    # --- plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
        xs = [0.0] + ALPHAS
        lines = [("PageRank", "#9aa5b1"), ("HITS", "#2a6fdb"), ("Hybrid + HITS", "#d9822b"),
                 ("Hybrid + PRF gated + HITS", "#7a4fd1")]
        flat = [("BM25 (plain)", ":"), ("BM25", "--"), ("PRF gated", "-."), ("Dense", (0, (1, 3))),
                ("Hybrid", "-"), ("Hybrid + PRF gated", (0, (5, 2, 1, 2)))]
        for ax, metric, label in [(axes[0], nd, "nDCG@10"), (axes[1], rr, "MRR")]:
            for fam, color in lines:
                if fam in fam_runs:
                    ys = [mean(metric(BASE[fam]))] + [mean(metric(r)) for r in fam_runs[fam]]
                    ax.plot(xs, ys, marker="o", ms=4, color=color, label=fam)
            for fam, ls in flat:
                if fam in fam_runs:
                    r = Run("Hybrid", lam=LAM_FIXED) if fam == "Hybrid" else fam_runs[fam][0]
                    ax.axhline(mean(metric(r)), color="gray", ls=ls, lw=1, label=r.label)
            ax.set_xlabel("alpha (weight on link score)")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"Link score weight on top of BM25 and of hybrid retrieval ({len(queries)} queries)")
        fig.tight_layout()
        fig.savefig(out / "alpha_sweep.png", dpi=150)
        say(f"\nplot saved: {out / 'alpha_sweep.png'}")
    except ImportError:
        say("\n(matplotlib not installed: skipped alpha_sweep.png)")

    # --- second assessor
    if args.qrels2:
        q2_all = load_qrels(Path(args.qrels2))
        say(f"\nAgreement with second assessor ({args.qrels2})")
        for fname, ids in list(query_files.items()) + ([("all", qids)] if len(query_files) > 1 else []):
            ids = set(ids)
            pairs = [(qrels_flat[k], q2_all[k]) for k in qrels_flat if k in q2_all and k[0] in ids]
            if not pairs:
                continue
            say(f"  {fname}: {len(pairs)} shared judgments, exact match "
                f"{sum(a == b for a, b in pairs) / len(pairs):.1%}, relevant-vs-not "
                f"{sum((a > 0) == (b > 0) for a, b in pairs) / len(pairs):.1%}, "
                f"kappa {cohen_kappa(pairs):.3f}, weighted kappa {cohen_kappa(pairs, True):.3f}")
        q2 = {k: g for k, g in q2_all.items() if k[0] in qtype}
        cov2 = len(q2) / max(len(qrels_flat), 1)
        if cov2 > 0.9:
            qrels_b = nested(q2)
            say("  each family's best run scored with the second assessor's judgments (nDCG@10):")
            for fam in fams:
                r = best[fam]
                vals = [ndcg_at_10(res[r][q][2], qrels_b.get(q, {})) for q in qids]
                say(f"    {r.label:<40} {mean(vals):.3f}")
        else:
            say(f"  (second assessor judged {cov2:.0%} as many pairs; skipping full re-scoring)")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nsaved {out}/results.csv, per_query.csv, report.txt")


if __name__ == "__main__":
    main()
