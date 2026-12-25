"""Package only the FAISS index files for private upload to Render."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

INDEX_FILES = ("index.faiss", "docstore.json", "manifest.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    missing = [name for name in INDEX_FILES if not (args.index_dir / name).is_file()]
    if missing:
        parser.error(f"index directory is missing required files: {', '.join(missing)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in INDEX_FILES:
            archive.write(args.index_dir / name, arcname=name)
    print(f"Packaged the three index files into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
