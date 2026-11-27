"""Download the evaluation vault: the English Obsidian Help docs.

Source: https://github.com/obsidianmd/obsidian-help (pinned commit, so results
are reproducible). The notes are not redistributed in this repo; run this
script to fetch them.

The full repo is ~1 GB (images, videos, 20+ languages), so this fetches only
the English markdown files with a sparse, blob-filtered git checkout (~few MB).

Requires: git
Usage:
    python download_data.py
Creates:
    data/obsidian-help/   (markdown notes only, original folder structure)
"""


from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_URL = "https://github.com/obsidianmd/obsidian-help.git"
COMMIT = "ced32050c0d9d1e1f8d3faa19a8ba8474d75a32d"  # 2026-11-19
SUBDIR = "en"  # English docs only
OUT = Path(__file__).parent / "data" / "obsidian-help"


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main() -> None:
    if OUT.exists():
        print(f"{OUT} already exists. Delete it to re-download.")
        return
    if shutil.which("git") is None:
        sys.exit("git is required. Install it and re-run.")

    print(f"Fetching English notes from obsidian-help @ {COMMIT[:7]} ...")
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        git("init", "-q", cwd=repo)
        git("remote", "add", "origin", REPO_URL, cwd=repo)
        # Only markdown files under en/ are downloaded.
        git("sparse-checkout", "set", "--no-cone", f"/{SUBDIR}/**/*.md", cwd=repo)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none",
            "origin", COMMIT, cwd=repo)
        git("checkout", "-q", "FETCH_HEAD", cwd=repo)

        src = repo / SUBDIR
        count = 0
        for md in src.rglob("*.md"):
            dest = OUT / md.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, dest)
            count += 1

    if count == 0:
        shutil.rmtree(OUT, ignore_errors=True)
        sys.exit("No notes found. The repo layout may have changed.")
    print(f"Saved {count} notes to {OUT}")


if __name__ == "__main__":
    main()
