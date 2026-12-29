"""arXiv API client: polite requests, Atom parsing and month harvesting.

Rules followed (arXiv API terms of use and user manual):
* at most one request every three seconds, one connection at a time,
  including retries;
* at most 2,000 results per request;
* ``submittedDate`` given as ``YYYYMMDDHHMM`` in GMT.
"""

from __future__ import annotations

import gzip
import logging
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import pandas as pd

from . import __version__
from .config import (ARXIV_API_URL, COLLABORATION_PATTERN, DEFAULT_CONTACT,
                     DEFAULT_MAX_RETRIES, DEFAULT_PAGE_SIZE, DEFAULT_TIMEOUT_S,
                     MAX_PAGE_SIZE, MIN_REQUEST_INTERVAL_S)
from .ids import id_from_entry_url, parse_arxiv_id

log = logging.getLogger(__name__)

NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
    "arxiv": "http://arxiv.org/schemas/atom",
}

PAPER_COLUMNS = [
    "base_id", "version", "published", "updated", "title", "authors",
    "n_authors", "n_person_authors", "is_collaboration", "primary_category",
    "categories", "is_primary", "has_cs_listing",
]

_COLLAB = re.compile(COLLABORATION_PATTERN, re.IGNORECASE)


class FetchError(RuntimeError):
    """Raised when the API cannot be reached after all retries."""


# --------------------------------------------------------------------------- #
# Query construction
# --------------------------------------------------------------------------- #

def _gmt_minute(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def build_query(category: str, start: datetime, end: datetime) -> str:
    """``cat:<category> AND submittedDate:[start TO end]``, minutes in GMT.

    Note: ``cat:`` matches every category a paper is listed in, so results
    include cross-lists; the primary category is filtered afterwards.
    """
    return f"cat:{category} AND submittedDate:[{_gmt_minute(start)} TO {_gmt_minute(end)}]"


def month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    """UTC start of the month and UTC start of the next month.

    The query runs up to and including 00:00 of the next month, so no minute
    is lost at the boundary; records outside the month are dropped after
    parsing, and duplicates are removed by identifier.
    """
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    nxt = datetime(year + (month == 12), 1 if month == 12 else month + 1, 1, tzinfo=timezone.utc)
    return start, nxt


# --------------------------------------------------------------------------- #
# HTTP client
# --------------------------------------------------------------------------- #

@dataclass
class ArxivClient:
    """Rate-limited client. ``min_interval`` is measured between request
    starts and also applies to retries."""

    api_url: str = ARXIV_API_URL
    contact: str = DEFAULT_CONTACT
    min_interval: float = MIN_REQUEST_INTERVAL_S
    timeout: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    allow_fast: bool = False          # tests only: permits min_interval < 3 s
    _last_start: float | None = field(default=None, init=False, repr=False)
    requests_made: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.allow_fast and self.min_interval < MIN_REQUEST_INTERVAL_S:
            raise ValueError(
                f"min_interval must be at least {MIN_REQUEST_INTERVAL_S} s (arXiv API terms)")

    @property
    def user_agent(self) -> str:
        return f"arxiv-trends/{__version__}" + (f" (mailto:{self.contact})" if self.contact else "")

    def _wait_turn(self) -> None:
        if self._last_start is not None:
            remaining = self.min_interval - (self.clock() - self._last_start)
            if remaining > 0:
                self.sleep(remaining)
        self._last_start = self.clock()

    def get(self, params: dict, url: str | None = None) -> bytes:
        """``url``: another arXiv interface (OAI-PMH). The three seconds
        between requests hold across all of them, as arXiv asks."""
        url = f"{url or self.api_url}?{urllib.parse.urlencode(params)}"
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            if attempt > 1:
                # Exponential backoff on top of the 3 s spacing: 3, 6, 12, 24 s.
                self.sleep(self.min_interval * 2 ** (attempt - 2))
            self._wait_turn()
            self.requests_made += 1
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read()
                    return gzip.decompress(body) if resp.headers.get("Content-Encoding") == "gzip" else body
            except (urllib.error.URLError, TimeoutError, socket.timeout,
                    ConnectionResetError) as exc:
                last_exc = exc
                wait = exc.headers.get("Retry-After", "") if isinstance(exc, urllib.error.HTTPError) else ""
                if wait.isdigit():                       # arXiv says how long to wait; it is obeyed
                    self.sleep(min(float(wait), 600.0))
                log.warning("Request failed (attempt %d/%d): %s", attempt, self.max_retries, exc)
        raise FetchError(f"arXiv API unreachable after {self.max_retries} attempts: {last_exc}")


# --------------------------------------------------------------------------- #
# Atom parsing
# --------------------------------------------------------------------------- #

def _record(entry: ET.Element, category: str) -> dict:
    base_id, version = parse_arxiv_id(id_from_entry_url(entry.findtext("atom:id", "", NS)))
    authors = [
        " ".join((a.findtext("atom:name", "", NS) or "").split())
        for a in entry.findall("atom:author", NS)
    ]
    authors = [a for a in authors if a]
    collab = [bool(_COLLAB.search(a)) for a in authors]
    cats = [c.attrib["term"] for c in entry.findall("atom:category", NS) if c.attrib.get("term")]
    prim_el = entry.find("arxiv:primary_category", NS)
    primary = prim_el.attrib.get("term") if prim_el is not None else (cats[0] if cats else None)
    return {
        "base_id": base_id,
        "version": version,
        "published": pd.Timestamp(entry.findtext("atom:published", "", NS)).tz_convert("UTC"),
        "updated": pd.Timestamp(entry.findtext("atom:updated", "", NS)).tz_convert("UTC"),
        "title": " ".join((entry.findtext("atom:title", "", NS) or "").split()),
        "authors": authors,
        "n_authors": len(authors),
        "n_person_authors": len(authors) - sum(collab),
        "is_collaboration": any(collab),
        "primary_category": primary,
        "categories": cats,
        "is_primary": primary == category,
        "has_cs_listing": any(c.startswith("cs.") for c in cats),
    }


def parse_feed(xml_bytes: bytes, category: str) -> tuple[int, list[dict]]:
    """Return ``(totalResults, records)``. Raises ``ValueError`` on bad XML."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed Atom response: {exc}") from exc
    total = int(root.findtext("opensearch:totalResults", "0", NS) or 0)
    records = []
    for entry in root.findall("atom:entry", NS):
        # arXiv returns a lone "Error" entry for malformed queries.
        if entry.findtext("atom:title", "", NS).strip() == "Error":
            raise ValueError(f"arXiv API error: {entry.findtext('atom:summary', '', NS).strip()}")
        records.append(_record(entry, category))
    return total, records


def empty_papers() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in PAPER_COLUMNS})
    for c in ("published", "updated"):
        df[c] = pd.Series(dtype="datetime64[ns, UTC]")
    for c in ("version", "n_authors", "n_person_authors"):
        df[c] = pd.Series(dtype="int64")
    for c in ("is_collaboration", "is_primary", "has_cs_listing"):
        df[c] = pd.Series(dtype="bool")
    return df


def records_to_frame(records: list[dict]) -> pd.DataFrame:
    if not records:
        return empty_papers()
    df = pd.DataFrame.from_records(records, columns=PAPER_COLUMNS)
    df["published"] = pd.to_datetime(df["published"], utc=True)
    df["updated"] = pd.to_datetime(df["updated"], utc=True)
    return (df.sort_values(["published", "base_id"])
              .drop_duplicates("base_id", keep="first")
              .reset_index(drop=True))


# --------------------------------------------------------------------------- #
# Month harvesting
# --------------------------------------------------------------------------- #

@dataclass
class MonthResult:
    papers: pd.DataFrame
    total_results: int
    n_received: int
    complete: bool
    requests: int
    note: str = ""


def _harvest_once(client: ArxivClient, category: str, year: int, month: int,
                  page_size: int, empty_page_retries: int = 2) -> tuple[int, list[dict], int]:
    start, end = month_bounds(year, month)
    query = build_query(category, start, end)
    offset, total, received, requests = 0, None, [], 0
    while True:
        params = {"search_query": query, "start": offset, "max_results": page_size,
                  "sortBy": "submittedDate", "sortOrder": "ascending"}
        batch: list[dict] = []
        for _ in range(empty_page_retries + 1):
            page_total, batch = parse_feed(client.get(params), category)
            requests += 1
            total = page_total if total is None else max(total, page_total)
            # A known API glitch: an empty page although more results exist.
            if batch or offset >= page_total:
                break
            log.warning("Empty page at offset %d of %d for %d-%02d; retrying", offset, page_total, year, month)
        received.extend(batch)
        offset += len(batch)
        if not batch or offset >= (total or 0):
            break
    return int(total or 0), received, requests


def harvest_month(client: ArxivClient, category: str, year: int, month: int,
                  page_size: int = DEFAULT_PAGE_SIZE) -> MonthResult:
    """Fetch every paper listed in ``category`` whose first version was
    submitted in the given UTC month. Checks that the number of distinct
    papers received equals ``totalResults``; on a mismatch the month is
    fetched once more, and if it still disagrees it is marked incomplete."""
    if not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValueError(f"page_size must be between 1 and {MAX_PAGE_SIZE}")
    start, end = month_bounds(year, month)
    requests, note = 0, ""
    for attempt in (1, 2):
        total, received, n_req = _harvest_once(client, category, year, month, page_size)
        requests += n_req
        n_unique = len({r["base_id"] for r in received})
        if n_unique == total:
            complete = True
            break
        complete = False
        note = f"received {n_unique} distinct papers, API reported {total}"
        log.warning("%d-%02d incomplete (%s); attempt %d", year, month, note, attempt)
    papers = records_to_frame(received)
    in_month = (papers["published"] >= pd.Timestamp(start)) & (papers["published"] < pd.Timestamp(end))
    return MonthResult(papers[in_month].reset_index(drop=True), total, len(received),
                       complete, requests, note)


def months_between(start: date, end: date) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_end(year: int, month: int) -> date:
    return (month_bounds(year, month)[1] - timedelta(days=1)).date()
