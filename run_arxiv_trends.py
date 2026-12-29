#!/usr/bin/env python3
"""Run arxiv-trends without installing it and without touching PATH.

    python run_arxiv_trends.py --start 2020-01-01          # 'run' is the default command
    python /full/path/to/run_arxiv_trends.py run --offline
    python run_arxiv_trends.py cache-info

This file only puts the bundled ``src`` folder on Python's import path and
hands over to the package. (It is deliberately not called ``arxiv_trends.py``:
a script with the package's own name would hide the package.)
"""

import sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit(f"arxiv-trends needs Python 3.10 or newer; this is {sys.version.split()[0]}.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from arxiv_trends.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
