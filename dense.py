"""Dense (embedding) retrieval with a small local model.

Optional: needs `pip install fastembed` (Python 3.10+). Everything else in the
project runs without it.

Model: BAAI/bge-small-en-v1.5 (33M parameters, 384-dim vectors), run by
fastembed on ONNX Runtime: CPU only, no PyTorch, nothing leaves the computer.
The model files are downloaded once into .cache/models/.

How notes are embedded:
    - each note is split into chunks at its #/##/### headings, and long
      sections into windows of `window` words (with `overlap` words shared),
      because the model reads at most 512 tokens at a time
    - each chunk is embedded as "<note title> > <heading>: <section text>" so a
      chunk keeps the context of where it came from
    - a note's dense score for a query = cosine similarity of its best chunk
Queries get bge's retrieval instruction prefix (from the model card).
Chunk vectors are cached in .cache/dense/ so a vault is only embedded once.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Callable

try:
    import numpy as np  # comes with fastembed
except ImportError:      # dense retrieval is optional; the rest runs without numpy
    np = None

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE = Path(__file__).resolve().parent / ".cache"
SECTION = re.compile(r"^#{1,3}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)

Embedder = Callable[[list], "np.ndarray"]


def available() -> bool:
    try:
        import fastembed  # noqa: F401
        return np is not None
    except ImportError:
        return False


def fastembed_embedder(model: str = MODEL) -> Embedder:
    try:
        from fastembed import TextEmbedding
    except ImportError as e:
        raise ImportError("Dense retrieval needs fastembed (Python 3.10+): pip install fastembed") from e
    m = TextEmbedding(model_name=model, cache_dir=str(CACHE / "models"))
    return lambda texts: np.array(list(m.embed(texts, batch_size=32)), dtype=np.float32)


def chunk_note(note, window: int = 200, overlap: int = 40) -> list[str]:
    """Split a note into heading sections, then into word windows."""
    text = note.text
    starts = [(m.start(), m.group(1)) for m in SECTION.finditer(text)]
    sections = []
    if not starts or starts[0][0] > 0:
        sections.append(("", text[: starts[0][0]] if starts else text))
    for i, (pos, heading) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = text[pos:end].split("\n", 1)[1] if "\n" in text[pos:end] else ""
        sections.append((heading, body))

    chunks = []
    step = max(window - overlap, 1)
    for heading, body in sections:
        words = re.sub(r"[#>*_|`]+", " ", body).split()
        if not words and not heading:
            continue
        prefix = note.title + (f" > {heading}" if heading else "") + ": "
        for i in range(0, max(len(words) - overlap, 1), step):
            chunks.append(prefix + " ".join(words[i: i + window]))
    return chunks or [note.title]


def normalize_rows(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(self, notes: dict, model: str = MODEL, embedder: Embedder | None = None,
                 use_cache: bool = True):
        self.model = model
        self.chunk_note: list[str] = []
        texts: list[str] = []
        for nid in sorted(notes):
            for c in chunk_note(notes[nid]):
                self.chunk_note.append(nid)
                texts.append(c)
        self.note_ids = sorted(notes)

        key = hashlib.sha1((model + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
        cache_file = CACHE / "dense" / f"{model.replace('/', '_')}-{key}.npy"
        self._embed = embedder
        if use_cache and embedder is None and cache_file.exists():
            self.vecs = np.load(cache_file)
        else:
            if embedder is None:
                import sys
                print(f"Embedding {len(texts)} chunks with {model} (first run only; "
                      "the model downloads once, ~70 MB)...", file=sys.stderr)
            self.vecs = normalize_rows(self.embedder(texts))
            if use_cache and embedder is None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, self.vecs)

    @property
    def embedder(self) -> Embedder:
        if self._embed is None:
            self._embed = fastembed_embedder(self.model)
        return self._embed

    def scores(self, query: str) -> dict[str, float]:
        """Cosine similarity of each note's best-matching chunk, for every note."""
        q = normalize_rows(self.embedder([QUERY_PREFIX + query]))[0]
        sims = self.vecs @ q
        best: dict[str, float] = {}
        for nid, s in zip(self.chunk_note, sims.tolist()):
            if s > best.get(nid, -2.0):
                best[nid] = s
        return best


if __name__ == "__main__":
    import argparse

    from vault_parser import load_vault

    ap = argparse.ArgumentParser(description="Embed a vault (downloads the model the first time).")
    ap.add_argument("--vault", default="data/obsidian-help")
    ap.add_argument("query", nargs="?", help="optional: show the top notes for a query")
    args = ap.parse_args()

    notes = load_vault(args.vault).notes
    idx = DenseIndex(notes)
    print(f"{len(notes)} notes -> {len(idx.chunk_note)} chunks embedded with {idx.model}")
    if args.query:
        for nid, s in sorted(idx.scores(args.query).items(), key=lambda x: -x[1])[:10]:
            print(f"  {s:.3f}  {nid}")
