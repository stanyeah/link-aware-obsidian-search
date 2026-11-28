# Link-Aware Retrieval for Obsidian Vaults

CS 410 (Text Information Systems), Fall 2026 course project. Stan Lee (sl170).

A local search engine for [Obsidian](https://obsidian.md)-style markdown vaults,
plus an evaluation of one question: **do a vault's `[[wikilinks]]` make search
better?**

The engine combines BM25, a small local embedding model and link-graph
signals (in-degree, PageRank, query-dependent HITS, and link-gated query
expansion). It was evaluated on the Obsidian Help vault with 100 queries and
about 2,300 graded relevance judgments.

**Main finding:** hybrid retrieval (BM25 + embeddings) beats BM25 by **+0.13 nDCG@10**
(0.630 → 0.759, p < 0.001). Link signals add nothing measurable on top of it.
HITS gives +0.010 (p = 0.41), and link-gated query expansion *hurts* (−0.027, p = 0.02).
Once retrieval understands meaning, the links in this vault carry no extra
ranking signal.

Everything runs on your own computer. No note text is ever sent to an API.

---

## Quick start

Requires Python 3.10+ and git. The core search also works on Python 3.8+
with no packages, but then it runs BM25 only.

```bash
git clone https://github.com/stanyeah/link-aware-obsidian-search.git
cd link-aware-obsidian-search
python -m pip install -r requirements.txt   # fastembed (embeddings) + matplotlib (plot)
python download_data.py                     # fetch the Obsidian Help vault (181 notes, a few MB)
python search.py "how do i sync my phone"
```

The first hybrid search downloads the embedding model (about 70 MB) and
embeds the vault (1,686 chunks, about a minute on a laptop CPU). Both are cached in
`.cache/`, so later searches take about half a second.

> On macOS, `python3` may point at an old system Python. Use the `python`
> from your conda env or venv, and run `python --version` to check.

## Usage

```bash
python search.py "how do i add a plugin someone else made"   # hybrid search, top 10 with previews
python search.py "star a note" --explain          # show the BM25 / dense scores behind each rank
python search.py                                  # interactive prompt (loads the index once)
python search.py --vault ~/Documents/MyVault      # search your own Obsidian vault
```

Example (`--explain`):

```
$ python search.py "how do i add a plugin someone else made" --explain -k 2
BM25 + dense (lambda=0.7)

  1.  0.735  Extending Obsidian/Community plugins
            BM25 0.12  dense 1.00
            Learn how to extend Obsidian with plugins built by the community. Use plugins to...
  2.  0.725  Getting started/Glossary
            BM25 0.10  dense 0.99
            This glossary includes common Obsidian terminology. Alias An alias is a type of...
```

BM25 alone ranks *Community plugins* 68th here, because the note says "community"
and the query says "someone else made". The embedding model recognizes that the two mean the same thing.

All options (`python search.py --help`):

| Option | What it does |
|---|---|
| `--vault PATH` | Folder of `.md` notes (default: `data/obsidian-help`) |
| `-k N` | Number of results (default 10) |
| `--explain` | Show each result's component scores |
| `--no-snippets` | Hide the preview lines |
| `--dense λ` | Embedding weight, 0 to 1. Default 0.7 with fastembed installed, otherwise 0 (BM25 only) |
| `--prior {indegree,pagerank,hits}` + `--alpha α` | Mix a link score into the ranking |
| `--prf {always,gated}` | Pseudo-relevance feedback (query expansion); `gated` uses links to decide when |
| `--plain` | v1 BM25: no heading weights, no prefix matching |

The defaults are the best method from the evaluation. The other options exist to
reproduce the methods that were compared.

## How it works

```
query ──► BM25 (title ×3, headings ×2, stemming, prefix matching) ─┐
      └─► dense: bge-small-en-v1.5, best-matching chunk per note ──┴─► blend ──► (optional) link rerank ──► top k
```

**1. Parse the vault** (`vault_parser.py`). This reads every note and strips
frontmatter, code and HTML. It keeps titles, aliases and headings, and resolves
`[[wikilinks]]`, `![[embeds]]` and markdown links the way Obsidian does (same
folder first, then shortest path). The help vault has 181 notes and 1,082 links.

**2. BM25** (`bm25.py`, `porter.py`). k1 = 1.2, b = 0.75, with a Porter stemmer.
Title and aliases count 3× and headings count 2×. Query words of 4+ letters
also match indexed words that start with them, at half weight ("config" →
"configuration").

**3. Dense retrieval** (`dense.py`). [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
(33M parameters, 384-dimensional vectors) runs locally through
[fastembed](https://github.com/qdrant/fastembed) on ONNX Runtime. Notes are
split at headings into ~200-word chunks, each embedded as
`Title > Heading: text`. A note's score is the cosine similarity of its best chunk.

**4. Hybrid blend** (`search.py`). Over the union of BM25's and dense's top 100:

```
text(q, d) = (1 − λ) · BM25(q, d) / max BM25  +  λ · dense_minmax(q, d),    λ = 0.7
```

Example: BM25 = 0.6 of the top score and dense = 0.9 gives
0.3 · 0.6 + 0.7 · 0.9 = 0.18 + 0.63 = 0.81.

**5. Link signals (evaluated; off by default)**

| Method | File | Idea |
|---|---|---|
| In-degree, PageRank | `graph.py` | Global "importance" priors (d = 0.85), log-scaled to 0..1 |
| HITS | `hits.py` | Authority scores computed *per query* over the top 20 results plus their link neighbours. Navigation hubs (Settings, Core plugins, …) are excluded |
| Link-gated PRF | `feedback.py` | Rocchio expansion from the top 3 notes, applied only when those notes link to each other (a link-based query-performance predictor) |

A link score is fused as `final = (1 − α) · text + α · link`, reranking the top 100.

## Evaluation

### Setup

| | |
|---|---|
| Vault | English [Obsidian Help](https://github.com/obsidianmd/obsidian-help) docs, pinned commit, 181 notes |
| Queries | 100 (`queries.tsv` original 40 + `queries_new.tsv` 60): 60 known-item, 40 topic |
| Pooling | Top 10 of every method, shuffled and judged blind (`pool.py`, `judge.py`) |
| Judgments | 0 = not relevant, 1 = partially, 2 = exactly what I wanted |
| `qrels_claude.tsv` | 2,341 judgments covering all 100 queries (Claude, an LLM, as assessor) |
| `qrels.tsv` | 792 judgments for the original 40 queries (by me, the author) |
| Metrics | nDCG@10 (gain 2^grade − 1), MRR (first grade-2 result) |
| Fair tuning | Weights (α, λ) chosen by leave-one-out: each query is scored with the setting picked on the other 99 |
| Significance | Paired randomization test, 10,000 trials, two-sided |

### Results (100 queries)

| Method | nDCG@10 | MRR | Δ vs BM25 (LOO) | p | Wins / losses / ties |
|---|---|---|---|---|---|
| BM25 (v1: plain) | 0.649 | 0.606 | +0.019 | 0.11 | 34 / 17 / 49 |
| BM25 (v3: headings + prefix) | 0.630 | 0.583 | — | — | — |
| + PageRank | 0.629 | 0.574 | −0.017 | 0.03 | 0 / 6 / 94 |
| + HITS | 0.637 | 0.605 | +0.002 | 0.85 | 32 / 30 / 38 |
| + link-gated PRF | 0.616 | 0.524 | −0.014 | 0.24 | 20 / 25 / 55 |
| Dense only | 0.706 | 0.708 | +0.076 | 0.03 | 55 / 35 / 10 |
| **Hybrid (λ = 0.7)** | **0.759** | **0.744** | **+0.129** | **< 0.001** | **60 / 25 / 15** |
| Hybrid + HITS | 0.752 | 0.735 | +0.122 | < 0.001 | 61 / 20 / 19 |
| Hybrid + link-gated PRF | 0.714 | 0.656 | +0.085 | < 0.001 | 57 / 23 / 20 |

Do links help *on top of* hybrid retrieval?

| Added to Hybrid (λ = 0.5) | Δ nDCG@10 | p |
|---|---|---|
| HITS | +0.010 | 0.41 |
| Link-gated PRF | −0.027 | 0.02 |
| HITS on top of hybrid + PRF | +0.001 | 0.94 |

![nDCG and MRR vs link weight](results/all100/alpha_sweep.png)

Full reports, per-query scores and failure cases are in [`results/`](results/):

| Folder | Queries | Judgments |
|---|---|---|
| `all100/` | all 100 | `qrels_claude.tsv` (main result) |
| `orig40_human/` | original 40 | `qrels.tsv` (author) |
| `orig40_claude/` | original 40 | `qrels_claude.tsv` |
| `new60/` | new 60 | `qrels_claude.tsv` |

### Checking the LLM judgments

The 60 newer queries were judged only by an LLM, so the main result was re-checked
against my own judgments on the original 40. Hybrid still beats BM25 there
(+0.130 nDCG@10, p = 0.004). That holds even though ~30% of its top 10 was
never judged by me and so counts as not relevant, which works against hybrid.
On the 792 pairs both assessors judged, they agreed exactly on 81.8%
(Cohen's κ = 0.47, linearly weighted κ = 0.60).

### What I learned

- **Vocabulary mismatch was the real problem.** In v2, 19 of 40 queries
  missed the exact answer in the top 2 because one key word differed from the note's
  wording. Embeddings fix most of these ("a plugin someone else made" →
  *Community plugins*, rank 68 → 1). Links and feedback only patched the problem, and badly.
- **Global link priors promote hubs.** PageRank and in-degree boost Settings and
  Core plugins for every query. Above α ≈ 0.3 they hurt (v1).
- **Small gains don't survive a second judge.** HITS and gated PRF looked slightly
  positive in v2 under my own judgments. Under the second assessor, both vanished.
- **Hybrid's remaining failures are short, single-keyword queries.** In "star a note",
  BM25 finds Bookmarks because "star" appears in it, but embeddings rank the
  general Glossary higher. Run `--explain` on it to see why.
- **Heading weights and prefix matching didn't help** (plain BM25 was 0.019
  higher, not significant). A negative result, kept in for honesty.

### Reproducing

```bash
python evaluate.py      # all 100 queries -> results/all100/  (~10 s once the vault is embedded)
python evaluate.py --queries queries.tsv --qrels qrels.tsv \
    --qrels2 qrels_claude.tsv --out results/orig40_human   # original 40, author judgments
python pool.py          # rebuild the judging pool (top 10 of every method)
python judge.py         # judge unjudged pool entries in the terminal (0/1/2)
```

`evaluate.py --no-dense` runs everything except the embedding methods (no fastembed needed).

## Project history

| Version | Branch | Approach | Outcome |
|---|---|---|---|
| v1 | tag `v1-global-prior` | BM25 + global link prior (in-degree, PageRank) | +0.011, not significant; hubs promoted |
| v2 | `v2` | Query-dependent HITS, Rocchio PRF with a link-based gate | Small, non-significant gains; diagnosed vocabulary mismatch |
| v3 | `v3`, `main` | Heading weights, prefix matching, local dense retrieval, hybrid; 60 new queries | Hybrid +0.13; links add nothing on top |

## Limitations and future work

- **One vault.** The Obsidian Help docs link for *navigation*. Personal vaults link
  by meaning, and links might matter more there. Testing on real personal vaults is
  the most important next step.
- **Judgments.** The full 100-query set has one (LLM) assessor, cross-checked on 40
  queries against a human. About 100 queries can detect differences of about 0.02 nDCG.
- **Not built:** a cross-encoder reranker, typo-tolerant (fuzzy) matching,
  learning from clicks, query-length-adaptive λ, and packaging as an Obsidian plugin.

## Code map

| File | Role |
|---|---|
| `search.py` | Search engine (`Searcher`) and command-line interface |
| `vault_parser.py`, `porter.py`, `bm25.py`, `dense.py` | Parsing, stemming, BM25, embeddings |
| `graph.py`, `hits.py`, `feedback.py` | Link priors, query-dependent HITS, link-gated feedback |
| `runs.py` | Every evaluated method and its parameter grid |
| `pool.py`, `judge.py`, `queries.py` | Pooling, judging tool, query loading |
| `evaluate.py` | Metrics, leave-one-out tuning, significance tests, plots, agreement |
| `download_data.py` | Fetches the evaluation vault (not redistributed here) |

## References

- Robertson & Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
- Porter (1980). An algorithm for suffix stripping.
- Page, Brin, Motwani & Winograd (1999). The PageRank citation ranking.
- Kleinberg (1999). Authoritative sources in a hyperlinked environment (HITS).
- Rocchio (1971). Relevance feedback in information retrieval.
- Diaz (2007). Performance prediction using spatial autocorrelation; Arabzadeh et al. (2021). Query performance prediction through retrieval coherency. These are the basis for the link-based feedback gate.
- Xiao et al. (2023). C-Pack: Packaged resources for general Chinese embeddings (BGE models).
- The hybrid BM25 + local-embedding baseline is the same idea used by existing
  Obsidian search plugins (e.g. Seek); this project's contribution is measuring
  whether link signals add anything on top of it.
