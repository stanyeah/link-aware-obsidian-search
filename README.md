# Link-Aware Retrieval for Obsidian Vaults

CS 410 (Text Information Systems), Fall 2026 course project. Stan Lee (sl170).

Search for Obsidian-style markdown vaults that combines BM25 text ranking with
the vault's `[[wikilink]]` graph. Pure Python 3.10+, no external libraries
(matplotlib is optional, only for the evaluation plot).

> **Status:** work in progress. This snapshot (tag `v1-global-prior`) is the
> first approach: BM25 fused with a *global* link prior (in-degree or
> PageRank). Full documentation comes with the final submission.

## Quick start

```bash
python3 download_data.py                       # fetch the Obsidian Help vault (181 notes)
python3 search.py "how do i sync my phone"      # BM25 only
python3 search.py "how do i sync my phone" --prior pagerank --alpha 0.1
python3 evaluate.py --qrels2 qrels_claude.tsv   # metrics, plot, agreement -> results/
```

`--vault path/to/your/vault` points any script at your own Obsidian vault.

## How it works (v1)

| File | Role |
|---|---|
| `vault_parser.py` | Reads notes, strips frontmatter/code/link syntax, resolves wikilinks Obsidian-style |
| `porter.py` | Porter stemmer (Porter, 1980), no dependencies |
| `bm25.py` | BM25 (k1 = 1.2, b = 0.75); title and aliases counted 3x |
| `graph.py` | In-degree and PageRank (d = 0.85), log-scaled to 0..1 |
| `search.py` | `final = (1 - alpha) * BM25_norm + alpha * prior`, reranking BM25's top 100 |

## Evaluation

| File | Role |
|---|---|
| `queries.tsv` | 40 queries (24 known-item, 16 topic) |
| `pool.py` | Runs every method and pools the top 10s for judging |
| `judge.py` | Terminal tool for blind 0/1/2 relevance judging |
| `qrels.tsv` | Primary judgments (625, by the author) |
| `qrels_claude.tsv` | Second assessor (LLM, graded independently) for agreement |
| `evaluate.py` | nDCG@10, MRR, alpha sweep, leave-one-out alpha, significance, failure cases |
| `results/` | Output of `evaluate.py` |

### v1 results (Obsidian Help vault, 40 queries)

| Method | Best alpha | nDCG@10 | MRR | Leave-one-out vs BM25 |
|---|---|---|---|---|
| BM25 | - | 0.596 | 0.554 | - |
| + In-degree | 0.05 | 0.608 | 0.559 | -0.021 |
| + PageRank | 0.05 | 0.613 | 0.562 | +0.011 |

Neither gain is significant (paired randomization test, p > 0.2), and weights
above ~0.3 hurt: global hub notes (Settings, Core plugins) get promoted for
every query. The main remaining error is vocabulary mismatch (e.g. "infinite
whiteboard" vs. the note "Canvas"), which a global prior cannot fix.
Inter-assessor agreement: 80% exact, Cohen's kappa 0.47.

## Data

The evaluation vault is the English
[Obsidian Help](https://github.com/obsidianmd/obsidian-help) docs, pinned to a
fixed commit and downloaded by `download_data.py`; it is not included in this
repository.
