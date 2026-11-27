"""BM25 text ranking over vault notes (no external libraries).

score(q, d) = sum over query terms t of
    IDF(t) * f(t,d) * (k1 + 1) / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )
    IDF(t) = ln( (N - n_t + 0.5) / (n_t + 0.5) + 1 )

Field weights (as in Omnisearch, but milder): a note's title and aliases are
counted `title_weight` times, words in its #/##/### headings `heading_weight`
times, and body words once. A heading names what its section is about, so a
query word in a heading is stronger evidence than the same word in passing.

Prefix matching: a query word of at least `prefix_min` letters also matches
indexed words that start with it ("multi" -> "multipl" from "multiple"), at
`prefix_weight` of the credit. Per note, a query word counts its exact match or
its best prefix match, whichever is higher, so a short word that is the prefix
of many words can't pile up score.

Tokens are lowercased, stopwords removed, then Porter-stemmed (porter.py), so
"importing", "imports" and "imported" all match "import".
"""


from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter

from porter import stem

STOPWORDS = set("""
a an and are as at be but by can do does for from how i if in into is it its
me my of on or so that the their them then there these this to was we what
when where which who why will with you your im ive dont
""".split())

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, notes, k1: float = 1.2, b: float = 0.75, title_weight: int = 3,
                 heading_weight: int = 2, prefix_weight: float = 0.5, prefix_min: int = 4):
        """notes: iterable of vault_parser.Note.
        heading_weight=1 and prefix_weight=0 give plain BM25 with a title boost."""
        self.k1, self.b = k1, b
        self.prefix_weight, self.prefix_min = prefix_weight, prefix_min
        self.ids: list[str] = []
        self.tf: list[Counter] = []
        self.lengths: list[int] = []
        df: Counter = Counter()

        for note in notes:
            title_text = " ".join([note.title, *note.aliases])
            heading_text = " ".join(getattr(note, "headings", []))
            tokens = (tokenize(title_text) * title_weight
                      + tokenize(heading_text) * (heading_weight - 1)  # body already has them once
                      + tokenize(note.text))
            counts = Counter(tokens)
            self.ids.append(note.id)
            self.tf.append(counts)
            self.lengths.append(len(tokens))
            df.update(counts.keys())

        self.N = len(self.ids)
        self.avgdl = sum(self.lengths) / max(self.N, 1)
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}

        self.index = {nid: i for i, nid in enumerate(self.ids)}
        self.vocab = sorted(self.idf)

    def prefix_matches(self, term: str) -> list[str]:
        """Indexed words that start with `term` (not `term` itself)."""
        if self.prefix_weight <= 0 or len(term) < self.prefix_min:
            return []
        out, i = [], bisect_left(self.vocab, term)
        while i < len(self.vocab) and self.vocab[i].startswith(term):
            if self.vocab[i] != term:
                out.append(self.vocab[i])
            i += 1
        return out

    @staticmethod
    def query_terms(query: str) -> dict[str, float]:
        """'sync sync phone' -> {'sync': 2.0, 'phone': 1.0}"""
        return {t: float(c) for t, c in Counter(tokenize(query)).items()}

    def score(self, query: str | dict[str, float]) -> dict[str, float]:
        """Return {note_id: score} for every note matching at least one term.

        `query` is either text or weighted terms {term: weight}; weighted terms
        are what query expansion (feedback.py) produces. A term's contribution
        is multiplied by its weight.
        """
        terms = self.query_terms(query) if isinstance(query, str) else query
        prefixes = {t: self.prefix_matches(t) for t in terms}
        scores: dict[str, float] = {}
        for i, counts in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)

            def term_score(t: str) -> float:
                f = counts.get(t, 0)
                return self.idf[t] * f * (self.k1 + 1) / (f + norm) if f else 0.0

            for t, w in terms.items():
                best = term_score(t)
                for v in prefixes[t]:
                    best = max(best, self.prefix_weight * term_score(v))
                s += w * best
            if s > 0:
                scores[self.ids[i]] = s
        return scores

    def search(self, query: str | dict[str, float], k: int = 10) -> list[tuple[str, float]]:
        ranked = sorted(self.score(query).items(), key=lambda x: -x[1])
        return ranked[:k]
