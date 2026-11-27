"""Read the query file (queries.tsv).

Format: one query per line, TAB-separated, lines starting with # ignored.
    id <TAB> type <TAB> query text <TAB> intended target (known-item only)
"""


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Query:
    id: str
    type: str  # "known" or "topic"
    text: str
    target: str = ""  # note you had in mind (known-item queries)


def load_queries(path: str | Path) -> list[Query]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    queries, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 3:
            raise ValueError(
                f"{path.name} line {lineno}: expected TAB-separated columns "
                f"(id, type, query[, target]). Did your editor turn tabs into spaces?\n  {line!r}")
        qid, qtype, text = parts[:3]
        target = parts[3] if len(parts) > 3 else ""
        if qtype not in ("known", "topic"):
            raise ValueError(f"{path.name} line {lineno}: type must be 'known' or 'topic', got {qtype!r}")
        if qid in seen:
            raise ValueError(f"{path.name} line {lineno}: duplicate id {qid}")
        seen.add(qid)
        queries.append(Query(qid, qtype, text, target))
    return queries
