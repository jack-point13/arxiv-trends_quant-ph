"""Access to files shipped inside the package (fonts, default tables).

Always go through this module, never through ``__file__``: the package may
run from a zip file (``arxiv-trends.pyz``), where package files have no
ordinary path on disk. ``as_path`` extracts a file to a temporary location
when a real path is needed (for example to register a font with Matplotlib).
"""

from __future__ import annotations

import contextlib
from importlib import resources
from pathlib import Path
from typing import Iterator

_PKG = "arxiv_trends"


def read_text(*parts: str) -> str:
    return resources.files(_PKG).joinpath(*parts).read_text(encoding="utf-8")


def read_bytes(*parts: str) -> bytes:
    return resources.files(_PKG).joinpath(*parts).read_bytes()


def exists(*parts: str) -> bool:
    return resources.files(_PKG).joinpath(*parts).is_file()


@contextlib.contextmanager
def as_path(*parts: str) -> Iterator[Path]:
    with resources.as_file(resources.files(_PKG).joinpath(*parts)) as p:
        yield Path(p)
