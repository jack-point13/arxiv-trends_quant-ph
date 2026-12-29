"""The second source: what arXiv's own record of a paper adds.

The query API (``export.arxiv.org/api``) names neither the submitter nor the
licence nor the earlier versions. The bulk interface (OAI-PMH,
``oaipmh.arxiv.org``) does, in its ``arXivRaw`` format, and returns records by
the page, so no abstract page is ever opened.

Records are selected by *datestamp*, the day a record last changed. It is never
earlier than the submission, so the months from the start of the range until
today hold every paper of the range. A record that changes moves to a later
month, never to an earlier one, so finished months need not be asked for again,
and the cache works exactly as the one for papers.

Texts are reduced to small numbers and not stored. Everything describes the
record as it was when fetched: a DOI or a new version may still come.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .config import OAI_URL
from .fetch import MonthResult, month_end
from .store import MonthCache

OAI = "{http://www.openarchives.org/OAI/2.0/}"
RAW = "{http://arxiv.org/OAI/arXivRaw/}"
OAI_START = date(2005, 9, 16)                     # the earliest datestamp; arXiv refuses to be asked for less
# Column added to every paper -> type. Numbers are missing, not zero, where unknown.
FIELDS = {"submitter": "string",                  # name of the submitter's account
          "n_versions": "Int16", "days_to_v2": "float32",
          "withdrawn": "boolean",                 # the authors' comment says so
          "size_kb": "Int32", "source_type": "string",      # of the first version, as arXiv gives them
          "abstract_words": "Int16",
          "n_pages": "Int16", "n_figures": "Int16",         # if the authors' comment states them
          "has_doi": "boolean", "has_journal_ref": "boolean",
          "license": "string"}                    # e.g. "by/4.0", "nonexclusive-distrib/1.0"
COLUMNS = ["base_id", "datestamp", *FIELDS]
_PHYSICS = {"astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th", "math-ph", "nlin",
            "nucl-ex", "nucl-th", "physics", "quant-ph"}
_PAGES = re.compile(r"(\d{1,4})\s*(?:\+\s*\d+\s*)?(?:pages?|pp?\b)", re.I)
_FIGURES = re.compile(r"(\d{1,3})\s*(?:\+\s*\d+\s*)?(?:\w+\s+)?fig(?:ure)?s?\b", re.I)

_WITHDRAWN = re.compile(r"\bwithdraw", re.I)


def set_spec(category: str) -> str:
    """``quant-ph`` -> ``physics:quant-ph``; ``cs.AI`` -> ``cs:cs:AI``."""
    archive, _, sub = category.partition(".")
    return ":".join(x for x in ("physics" if archive in _PHYSICS else archive, archive, sub) if x)


def _first_int(pattern: re.Pattern, text: str) -> int | None:
    m = pattern.search(text)
    return int(m[1]) if m else None


def _record(raw: ET.Element, datestamp: str | None) -> dict:
    get = lambda tag: " ".join((raw.findtext(f"{RAW}{tag}") or "").split())
    versions = raw.findall(f"{RAW}version")
    first = next((v for v in versions if v.get("version") == "v1"), None)
    size = re.match(r"\d+", (first.findtext(f"{RAW}size") or "").strip()) if first is not None else None
    comment = get("comments")
    at = {v.get("version"): pd.to_datetime(v.findtext(f"{RAW}date"), utc=True, errors="coerce") for v in versions[:2]}
    wait = (at["v2"] - at["v1"]).total_seconds() / 86400 if {"v1", "v2"} <= set(at) else None
    return {"base_id": get("id"), "datestamp": datestamp, "submitter": get("submitter"), "n_versions": len(versions) or None,
            "days_to_v2": wait, "withdrawn": bool(_WITHDRAWN.search(comment)),
            "size_kb": int(size[0]) if size else None,
            "source_type": (first.findtext(f"{RAW}source_type") or "").strip() if first is not None else "",
            "abstract_words": len(get("abstract").split()) or None,
            "n_pages": _first_int(_PAGES, comment), "n_figures": _first_int(_FIGURES, comment),
            "has_doi": bool(get("doi")), "has_journal_ref": bool(get("journal-ref")),
            "license": "/".join(get("license").strip("/").split("/")[-2:])}


def parse_page(xml: bytes) -> tuple[list[dict], str | None]:
    """Records of one page and the token of the next (``None`` at the end)."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed OAI-PMH response: {exc}") from exc
    err = root.find(f"{OAI}error")
    if err is not None:
        if err.get("code") == "noRecordsMatch":
            return [], None
        raise ValueError(f"OAI-PMH error {err.get('code')}: {(err.text or '').strip()}")
    out = []
    for rec in root.iter(f"{OAI}record"):
        raw = rec.find(f"{OAI}metadata/{RAW}arXivRaw")
        if raw is not None:                       # a deleted record has a header only
            out.append(_record(raw, rec.findtext(f"{OAI}header/{OAI}datestamp")))
    tok = root.find(f"{OAI}ListRecords/{OAI}resumptionToken")
    return out, ((tok.text or "").strip() or None) if tok is not None else None


def frame(records: list[dict] = ()) -> pd.DataFrame:
    df = pd.DataFrame.from_records(list(records), columns=COLUMNS).astype(FIELDS)
    df["datestamp"] = pd.to_datetime(df["datestamp"], errors="coerce")
    return df.drop_duplicates("base_id", keep="last").reset_index(drop=True)


class RecordCache(MonthCache):
    """Records by month of datestamp."""

    folder = "records"
    schema = 2                                    # months stored with fewer columns are fetched again
    columns = COLUMNS
    empty = staticmethod(frame)
    url = OAI_URL

    def harvest(self, client, year: int, month: int, page_size: int) -> MonthResult:
        params = {"verb": "ListRecords", "metadataPrefix": "arXivRaw", "set": set_spec(self.category),
                  "from": str(max(date(year, month, 1), OAI_START))}
        # arXiv refuses an end in the future, so a month that is not over is left open.
        # The spare day allows for a clock, or a time zone, ahead of arXiv's.
        if month_end(year, month) < datetime.now(timezone.utc).date() - timedelta(days=1):
            params["until"] = str(month_end(year, month))
        recs, pages, token = [], 0, ""
        while token is not None:
            batch, token = parse_page(client.get(params, url=self.url))
            recs += batch
            pages += 1
            params = {"verb": "ListRecords", "resumptionToken": token}
        df = frame(recs)
        return MonthResult(df, len(df), len(recs), True, pages)

    def table(self) -> pd.DataFrame:
        """One row per paper, as last seen."""
        # Months stored by an earlier version, with fewer columns, still give what they have.
        parts = [p.reindex(columns=COLUMNS).astype(FIELDS) for p in map(pd.read_parquet, sorted(self.dir.glob("*.parquet"))) if len(p)]
        if not parts:
            return frame()
        return (pd.concat(parts, ignore_index=True).sort_values("datestamp", kind="stable")
                  .drop_duplicates("base_id", keep="last").reset_index(drop=True))


def attach(papers: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the columns of ``FIELDS`` to the papers."""
    extra = table.set_index("base_id")[list(FIELDS)].reindex(papers["base_id"]).set_index(papers.index)
    out = pd.concat([papers, extra], axis=1)
    return out.assign(submitter=out["submitter"].fillna(""))


def yearly(papers: pd.DataFrame) -> pd.DataFrame:
    """What a typical paper looks like, by year of submission."""
    g = papers.groupby(papers["day"].dt.year.rename("year"))
    num = g[["abstract_words", "n_pages", "n_figures", "size_kb", "n_versions"]].median()
    share = lambda x: 100 * x.groupby(papers["day"].dt.year).mean()
    return num.assign(papers=g.size(), pages_stated_pct=share(papers["n_pages"].notna()),
                      revised_pct=share((papers["n_versions"] > 1).astype("Float64")),
                      doi_pct=share(papers["has_doi"].astype("Float64")),
                      withdrawn_pct=share(papers["withdrawn"].astype("Float64")),
                      cc_by_pct=share(papers["license"].str.startswith("by/").astype("Float64")))
