"""Parse an Obsidian vault into notes + a wikilink graph.

Each note becomes a Note with:
    id      relative path without ".md"   e.g. "Plugins/Templates"
    title   file name without ".md"       e.g. "Templates"
    aliases from frontmatter `aliases:`
    text    searchable body text (frontmatter, code and link syntax removed)
    headings  text of the note's level 1-3 headings (#, ##, ###)
    links   ids of OTHER notes this note links to (resolved, deduplicated)

Link resolution follows Obsidian's rules as closely as practical:
    [[Note]], [[Note|shown text]], [[Note#Heading]], ![[Note]] (embeds),
    [[Folder/Note]], and relative markdown links [text](Note%20name.md).
    When a name is ambiguous (two notes called "Templates"), prefer the one in
    the linking note's own folder, then the one with the shortest path.
"""


from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote


@dataclass
class Note:
    id: str
    title: str
    aliases: list[str] = field(default_factory=list)
    text: str = ""
    links: set[str] = field(default_factory=set)
    headings: list[str] = field(default_factory=list)


@dataclass
class Vault:
    notes: dict[str, Note]
    unresolved_links: int = 0  # links pointing at notes that don't exist


# --- regexes -----------------------------------------------------------------
FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
CODE_BLOCK = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]*`")
HTML_COMMENT = re.compile(r"<!--.*?-->|%%.*?%%", re.DOTALL)
# HTML tags (keep the text between them). Only real HTML element names, so
# placeholders such as <name> or <path> in the docs are left alone.
HTML_TAG = re.compile(
    r"</?(?:a|b|i|u|s|em|strong|span|div|p|br|hr|img|iframe|video|audio|source|sup|sub|"
    r"small|mark|kbd|details|summary|ul|ol|li|table|thead|tbody|tr|td|th|"
    r"h[1-6]|center|font|blockquote|del|ins|code|pre|svg|path)\b[^<>]*/?>",
    re.IGNORECASE)
WIKILINK = re.compile(r"!?\[\[([^\]]+?)\]\]")
HEADING = re.compile(r"^#{1,3}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
MD_LINK = re.compile(r"!?\[([^\]]*)\]\(([^)\s]+?\.md)(#[^)]*)?\)")


def _parse_frontmatter(raw: str) -> tuple[dict[str, list[str]], str]:
    """Very small YAML reader: enough for `aliases` and `description`."""
    m = FRONTMATTER.match(raw)
    if not m:
        return {}, raw
    meta: dict[str, list[str]] = {}
    key = None
    for line in m.group(1).splitlines():
        if re.match(r"^[A-Za-z_][\w-]*:", line):
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            meta[key] = []
            if value.startswith("[") and value.endswith("]"):
                meta[key] = [v.strip(" '\"") for v in value[1:-1].split(",") if v.strip()]
            elif value:
                meta[key] = [value.strip("'\"")]
        elif key and line.strip().startswith("- "):
            meta[key].append(line.strip()[2:].strip("'\""))
    return meta, raw[m.end():]


def _split_link(inner: str) -> tuple[str, str]:
    """'Folder/Note#Heading|shown' -> ('Folder/Note', 'shown' or 'Note')."""
    inner = inner.replace("\\|", "|")  # escaped pipes inside tables
    target, _, shown = inner.partition("|")
    heading = target.partition("#")[2].lstrip("#^").strip()
    target = target.split("#")[0].split("^")[0].strip()
    if target.lower().endswith(".md"):
        target = target[:-3]
    if not shown:
        # [[#Heading]] shows the heading; [[Folder/Note]] shows "Note"
        shown = heading if not target else target.split("/")[-1]
    return target, shown


class _Resolver:
    """Maps a link target string to a note id, Obsidian-style."""

    def __init__(self, ids: list[str]):
        self.by_name: dict[str, list[str]] = {}
        self.ids_lower = {i.lower(): i for i in ids}
        for i in ids:
            self.by_name.setdefault(i.split("/")[-1].lower(), []).append(i)

    def resolve(self, target: str, source_id: str) -> str | None:
        t = target.strip().strip("/").lower()
        if not t:
            return None  # [[#Heading]] = link to own heading
        if t in self.ids_lower:  # full path given
            return self.ids_lower[t]
        candidates = [i for i in self.by_name.get(t.split("/")[-1], [])
                      if i.lower().endswith(t)]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        source_folder = source_id.rsplit("/", 1)[0] if "/" in source_id else ""
        same_folder = [c for c in candidates
                       if (c.rsplit("/", 1)[0] if "/" in c else "") == source_folder]
        if same_folder:
            return same_folder[0]
        return min(candidates, key=lambda c: (c.count("/"), c))


def load_vault(path: str | Path) -> Vault:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"Vault folder not found: {root}")

    # Pass 1: read every note (skip hidden folders such as .obsidian)
    raw_notes: dict[str, str] = {}
    for md in sorted(root.rglob("*.md")):
        rel = md.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        raw_notes[rel.with_suffix("").as_posix()] = md.read_text(encoding="utf-8", errors="ignore")

    resolver = _Resolver(list(raw_notes))
    notes: dict[str, Note] = {}
    unresolved = 0

    # Pass 2: clean text and resolve links
    for note_id, raw in raw_notes.items():
        meta, body = _parse_frontmatter(raw)
        body = CODE_BLOCK.sub(" ", body)
        body = INLINE_CODE.sub(" ", body)
        body = HTML_COMMENT.sub(" ", body)
        body = HTML_TAG.sub(" ", body)

        links: set[str] = set()

        def wiki(m: re.Match) -> str:
            nonlocal unresolved
            target, shown = _split_link(m.group(1))
            if Path(target).suffix:  # embedded image/pdf/etc: drop file name
                return " "
            if target:
                dest = resolver.resolve(target, note_id)
                if dest and dest != note_id:
                    links.add(dest)
                elif dest is None:
                    unresolved += 1  # link to a note that doesn't exist
            return shown  # keep the visible text searchable

        def mdlink(m: re.Match) -> str:
            nonlocal unresolved
            target = unquote(m.group(2))
            dest = resolver.resolve(target[:-3], note_id)
            if dest and dest != note_id:
                links.add(dest)
            elif dest is None:
                unresolved += 1
            return m.group(1)

        body = WIKILINK.sub(wiki, body)
        body = MD_LINK.sub(mdlink, body)

        # Frontmatter `description:` is not indexed: in these docs it is a
        # near-copy of the first paragraph, so it would double-count those words.
        aliases = [a for a in meta.get("aliases", []) if a]
        notes[note_id] = Note(
            id=note_id,
            title=note_id.split("/")[-1],
            aliases=aliases,
            text=body.strip(),
            links=links,
            headings=HEADING.findall(body),
        )

    return Vault(notes=notes, unresolved_links=unresolved)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Parse a vault and print a summary.")
    ap.add_argument("--vault", default="data/obsidian-help")
    args = ap.parse_args()

    v = load_vault(args.vault)
    n_links = sum(len(n.links) for n in v.notes.values())
    print(f"notes: {len(v.notes)}")
    print(f"links: {n_links} resolved, {v.unresolved_links} unresolved")
    print(f"avg outgoing links per note: {n_links / len(v.notes):.2f}")
