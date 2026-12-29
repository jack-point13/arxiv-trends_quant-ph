"""Automatic data checks. Problems become rows in flags.csv; nothing here
stops a run."""

from __future__ import annotations

import pandas as pd

from .config import REFERENCE_TOTALS
from .series import monthly_counts


def flag(kind: str, where: str, detail: str, severity: str = "warning") -> dict:
    return {"kind": kind, "where": where, "detail": detail, "severity": severity}


def check_months(status: pd.DataFrame) -> list[dict]:
    flags = []
    for _, r in status.iterrows():
        if r["action"] in ("failed", "missing-offline"):
            flags.append(flag("month-missing", r["month"], f"{r['action']}: {r['note'] or 'no cached data'}", "error"))
        elif r["action"] == "stale-offline":
            flags.append(flag("month-stale", r["month"], "cached copy may be out of date (offline run)", "info"))
        elif r["complete"] is False:
            flags.append(flag("month-incomplete", r["month"], r["note"] or "count mismatch"))
    return flags


def check_papers(papers: pd.DataFrame, top_n_authors: int = 10) -> list[dict]:
    flags = []
    dup = papers["base_id"].duplicated()
    if dup.any():
        flags.append(flag("duplicate-id", ", ".join(papers.loc[dup, "base_id"].head(5)),
                          f"{int(dup.sum())} duplicated identifiers", "error"))
    bad_time = papers["updated"] < papers["published"]
    if bad_time.any():
        flags.append(flag("timestamp-order", ", ".join(papers.loc[bad_time, "base_id"].head(5)),
                          f"{int(bad_time.sum())} papers updated before first submission"))
    no_auth = papers["n_authors"] == 0
    if no_auth.any():
        flags.append(flag("no-authors", ", ".join(papers.loc[no_auth, "base_id"].head(5)),
                          f"{int(no_auth.sum())} papers without authors"))
    for _, r in papers.nlargest(top_n_authors, "n_authors").iterrows():
        if r["n_authors"] >= 50:
            flags.append(flag("long-author-list", r["base_id"],
                              f"{r['n_authors']} authors; confirm the API list is not truncated", "info"))
    collab = papers[papers["is_collaboration"]]
    for _, r in collab.head(20).iterrows():
        flags.append(flag("collaboration-name", r["base_id"],
                          "; ".join(a for a in r["authors"] if any(w in a.lower() for w in
                                    ("collab", "consort", "team", "group", "project", "experiment", "initiative", "partner")))[:200],
                          "info"))
    return flags


def reference_comparison(papers: pd.DataFrame, category: str) -> pd.DataFrame:
    """Compare monthly totals with built-in reference numbers, for every
    listing definition, so the report can say which one arXiv's figure uses."""
    monthly = monthly_counts(papers) if len(papers) else pd.DataFrame()
    rows = []
    for (cat, month), expected in REFERENCE_TOTALS.items():
        if cat != category or month not in monthly.index:
            continue
        for listing in ("primary", "all", "crosslist"):
            got = int(monthly.loc[month, listing])
            rows.append({"month": month, "listing": listing, "expected": expected,
                         "observed": got, "difference_pct": round(100 * (got - expected) / expected, 2)})
    return pd.DataFrame(rows)
