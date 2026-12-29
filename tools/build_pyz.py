#!/usr/bin/env python3
"""Build ``dist/arxiv-trends.pyz``: the whole package in one file, runnable as

    python arxiv-trends.pyz [run] [options]

Uses only the standard library (zipapp). Dependencies such as numpy and
pandas are not bundled; the program names any that are missing.
"""

import shutil
import sys
import tempfile
import zipapp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ("import sys\n"
        "from arxiv_trends.cli import main\n"
        "sys.exit(main())\n")


def build(target: Path | None = None) -> Path:
    target = target or ROOT / "dist" / "arxiv-trends.pyz"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ROOT / "src" / "arxiv_trends", Path(tmp) / "arxiv_trends",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (Path(tmp) / "__main__.py").write_text(MAIN, encoding="utf-8")
        zipapp.create_archive(tmp, target=target, interpreter="/usr/bin/env python3", compressed=True)
    return target


if __name__ == "__main__":
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(f"Built {out} ({out.stat().st_size / 1024:.0f} KB)")
