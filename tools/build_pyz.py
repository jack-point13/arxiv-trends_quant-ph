#!/usr/bin/env python3
"""Build ``dist/arxiv-trends.pyz``: the whole package in one file, runnable as

    python arxiv-trends.pyz [run] [options]

The folder ``private`` (see ``arxiv_trends/addon.py``) is left out, unless
``--private`` asks for it: that file is ``dist/arxiv-trends-private.pyz``.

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


def build(target: Path | None = None, private: bool = False) -> Path:
    target = target or ROOT / "dist" / ("arxiv-trends-private.pyz" if private else "arxiv-trends.pyz")
    skip = ["__pycache__", "*.pyc"] + (["tests"] if private else ["private"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ROOT / "src" / "arxiv_trends", Path(tmp) / "arxiv_trends",
                        ignore=shutil.ignore_patterns(*skip))
        (Path(tmp) / "__main__.py").write_text(MAIN, encoding="utf-8")
        zipapp.create_archive(tmp, target=target, interpreter="/usr/bin/env python3", compressed=True)
    return target


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--private"]
    out = build(Path(names[0]) if names else None, "--private" in sys.argv)
    print(f"Built {out} ({out.stat().st_size / 1024:.0f} KB)")
