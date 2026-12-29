"""``python -m arxiv_trends`` and the entry point of ``arxiv-trends.pyz``."""

import sys

from arxiv_trends.cli import main

if __name__ == "__main__":
    sys.exit(main())
