"""arXiv identifier parsing for both numbering schemes.

* new scheme (April 2007 onwards): ``0704.0001``, ``2604.01234v2``
* old scheme: ``quant-ph/9701001v3``, ``math.GT/0309136``
"""

from __future__ import annotations

import re

_NEW = re.compile(r"^(?P<base>\d{4}\.\d{4,5})(?:v(?P<v>\d+))?$")
_OLD = re.compile(r"^(?P<base>[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v(?P<v>\d+))?$")


def parse_arxiv_id(raw: str) -> tuple[str, int]:
    """Return ``(base_id, version)``. Version defaults to 1 when absent."""
    text = raw.strip()
    for pattern in (_NEW, _OLD):
        m = pattern.match(text)
        if m:
            return m.group("base"), int(m.group("v") or 1)
    raise ValueError(f"Unrecognised arXiv identifier: {raw!r}")


def id_from_entry_url(url: str) -> str:
    """Extract the identifier from an Atom ``<id>`` such as
    ``http://arxiv.org/abs/quant-ph/9701001v2``.

    Splitting on the last "/" (as the original script did) breaks old-scheme
    identifiers, which contain a slash themselves.
    """
    marker = "/abs/"
    text = url.strip()
    if marker not in text:
        raise ValueError(f"Not an arXiv abstract URL: {url!r}")
    return text.split(marker, 1)[1]
