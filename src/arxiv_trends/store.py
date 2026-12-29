"""Per-month cache with a once-a-day refresh policy.

Layout::

    <cache_root>/<category>/months/YYYY-MM.parquet   papers first submitted that month (UTC)
    <cache_root>/<category>/months/YYYY-MM.json      metadata: fetch time, totals, completeness

A month is *final* once it was fetched at least ``FINAL_GRACE_DAYS`` after it
ended and the fetch was complete. Other months are re-fetched only if their
last fetch is more than ``REFRESH_MIN_AGE_HOURS`` old.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .config import FINAL_GRACE_DAYS, REFRESH_MIN_AGE_HOURS
from .fetch import (ArxivClient, PAPER_COLUMNS, empty_papers, harvest_month,
                    month_end, months_between)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1


@dataclass
class MonthStatus:
    month: str
    action: str            # "cached", "fetched", "refreshed", "missing-offline", "failed"
    rows: int
    complete: bool | None
    fetched_at: str | None
    note: str = ""


class MonthCache:
    """Papers by month of submission. :class:`~arxiv_trends.records.RecordCache`
    is the same cache for the other source; they differ in these five things."""

    folder = "months"
    schema = SCHEMA_VERSION
    columns = PAPER_COLUMNS
    empty = staticmethod(empty_papers)

    def harvest(self, client: ArxivClient, year: int, month: int, page_size: int):
        return harvest_month(client, self.category, year, month, page_size=page_size)

    def __init__(self, root: str | Path, category: str):
        self.category = category
        self.dir = Path(root) / category.replace("/", "_") / self.folder
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- paths and metadata ------------------------------------------------ #
    def _stem(self, year: int, month: int) -> Path:
        return self.dir / f"{year:04d}-{month:02d}"

    def meta(self, year: int, month: int) -> dict | None:
        p = self._stem(year, month).with_suffix(".json")
        if not p.exists():
            return None
        meta = json.loads(p.read_text(encoding="utf-8"))
        return meta if meta.get("schema_version") == self.schema else None

    def is_final(self, year: int, month: int, meta: dict | None = None) -> bool:
        meta = meta if meta is not None else self.meta(year, month)
        if not meta or not meta.get("complete"):
            return False
        fetched = datetime.fromisoformat(meta["fetched_at"]).date()
        return fetched >= month_end(year, month) + timedelta(days=FINAL_GRACE_DAYS)

    def needs_fetch(self, year: int, month: int, now: datetime) -> bool:
        meta = self.meta(year, month)
        if meta is None:
            return True
        if self.is_final(year, month, meta):
            return False
        age = now - datetime.fromisoformat(meta["fetched_at"])
        return age >= timedelta(hours=REFRESH_MIN_AGE_HOURS)

    # -- read / write ------------------------------------------------------ #
    def save(self, year: int, month: int, papers: pd.DataFrame, meta: dict) -> None:
        stem = self._stem(year, month)
        papers = papers if len(papers) else self.empty()
        papers[self.columns].to_parquet(stem.with_suffix(".parquet"), index=False)
        meta = {**meta, "schema_version": self.schema, "category": self.category,
                "month": f"{year:04d}-{month:02d}", "rows": int(len(papers))}
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self, year: int, month: int) -> pd.DataFrame:
        p = self._stem(year, month).with_suffix(".parquet")
        if not p.exists():
            return empty_papers()
        df = pd.read_parquet(p)
        for c in ("authors", "categories"):
            df[c] = df[c].map(lambda v: list(v) if v is not None else [])
        return df

    def cached_months(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.json"))

    # -- orchestration ----------------------------------------------------- #
    def ensure(self, start: date, end: date, client: ArxivClient | None,
               offline: bool = False, now: datetime | None = None,
               page_size: int = 2000) -> list[MonthStatus]:
        """Make sure every month overlapping [start, end] is cached and fresh."""
        now = now or datetime.now(timezone.utc)
        statuses = []
        months = months_between(start, end)
        to_fetch = [(y, m) for y, m in months if self.needs_fetch(y, m, now)]
        if to_fetch and not offline:
            log.info("%d of %d months need fetching for %s (%s)", len(to_fetch), len(months), self.category, self.folder)
        for i, (y, m) in enumerate(months, 1):
            meta = self.meta(y, m)
            label = f"{y:04d}-{m:02d}"
            if (y, m) not in to_fetch:
                statuses.append(MonthStatus(label, "cached", meta["rows"], meta["complete"], meta["fetched_at"]))
                continue
            if offline or client is None:
                action = "missing-offline" if meta is None else "stale-offline"
                statuses.append(MonthStatus(label, action, meta["rows"] if meta else 0,
                                            meta["complete"] if meta else None,
                                            meta["fetched_at"] if meta else None))
                continue
            try:
                res = self.harvest(client, y, m, page_size)
            except Exception as exc:  # keep the run going; report the gap
                log.error("Fetching %s failed: %s", label, exc)
                statuses.append(MonthStatus(label, "failed", meta["rows"] if meta else 0,
                                            False, meta["fetched_at"] if meta else None, str(exc)))
                continue
            fetched_at = datetime.now(timezone.utc).isoformat()
            self.save(y, m, res.papers, {
                "fetched_at": fetched_at, "total_results": res.total_results,
                "n_received": res.n_received, "complete": res.complete,
                "requests": res.requests, "note": res.note,
            })
            action = "refreshed" if meta else "fetched"
            log.info("[%d/%d] %s %s: %d records%s", i, len(months), action, label,
                     len(res.papers), "" if res.complete else f" (INCOMPLETE: {res.note})")
            statuses.append(MonthStatus(label, action, len(res.papers), res.complete, fetched_at, res.note))
        return statuses

    def load_range(self, start: date, end: date, margin_days: int = 1) -> pd.DataFrame:
        """Papers whose UTC submission time falls within [start - margin, end + margin].
        The margin lets any day definition be applied afterwards."""
        lo = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=margin_days)
        hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1 + margin_days)
        frames = [self.load(y, m) for y, m in months_between(lo.date(), (hi - pd.Timedelta(seconds=1)).date())]
        frames = [f for f in frames if len(f)]
        if not frames:
            return empty_papers()
        df = pd.concat(frames, ignore_index=True)
        df = df[(df["published"] >= lo) & (df["published"] < hi)]
        return (df.sort_values(["published", "base_id"])
                  .drop_duplicates("base_id", keep="first")
                  .reset_index(drop=True))


def latest_fetch(cache: "MonthCache", start: date, end: date) -> str | None:
    """Most recent fetch time among cached months of the range (ISO date)."""
    stamps = [m["fetched_at"] for y, mo in months_between(start, end) if (m := cache.meta(y, mo))]
    return max(stamps)[:10] if stamps else None


def statuses_frame(statuses: list[MonthStatus]) -> pd.DataFrame:
    return pd.DataFrame([asdict(s) for s in statuses])
