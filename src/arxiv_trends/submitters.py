"""Who submits, among those who sign, and what the cap means for them."""

from __future__ import annotations

import pandas as pd

from .authors import _fold, name_key


def account(name: str) -> str:
    """One key per account: the full name as registered, without case and accents."""
    return " ".join(_fold(name).split())


def position(submitter: str, authors: list[str]) -> int:
    """Place of the submitter among the authors, -1 if not one of them. The
    full name is tried first, then surname and initial if that is unambiguous."""
    me = account(submitter)
    full = [account(a) for a in authors]
    if me in full:
        return full.index(me)
    k = name_key(submitter)
    hit = [i for i, a in enumerate(authors) if k and name_key(a) == k]
    return hit[0] if len(hit) == 1 else -1


def sent(papers: pd.DataFrame) -> pd.Series:
    """Time of submission in UTC, the clock by which arXiv counts the months of its cap."""
    return pd.to_datetime(papers["published"], utc=True).dt.tz_localize(None)


def lead_keys(papers: pd.DataFrame, keys: list[list]) -> list[list]:
    """The author keys of every paper with the submitter's put first, so that
    the ``first_author`` reading of :mod:`projections` becomes the real rule.
    ``keys`` must have been built with strict names. Papers whose submitter is
    unknown or not an author keep their order."""
    out = []
    for ks, s, a in zip(keys, papers["submitter"], papers["authors"]):
        i = position(s, list(a)) if s else -1
        k = name_key(list(a)[i], strict=True) if i >= 0 else None
        out.append([k] + [q for q in ks if q != k] if k in ks else ks)
    return out
