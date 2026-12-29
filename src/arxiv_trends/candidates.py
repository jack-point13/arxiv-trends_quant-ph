"""Packaged reference lists: candidate influence dates and title topics.

Both ship inside the package (``data/candidates.toml``, ``data/topics.toml``)
so a run never needs the network or an AI service to know them. Users can
add their own lists or replace the packaged ones.

The files are read with :mod:`tomllib` where available (Python 3.11+); on
Python 3.10 a small reader handles the subset these files use (arrays of
tables with string, string-list and number values).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import resources

KINDS = ("ai_model", "ai_tool", "ai_policy", "field", "policy", "global")


def _parse_toml_subset(text: str) -> dict:
    out: dict = {}
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"\[\[(\w+)\]\]", line)
        if m:
            cur = {}
            out.setdefault(m.group(1), []).append(cur)
            continue
        key, _, val = line.partition("=")
        if cur is None or not _:
            raise ValueError(f"unsupported line: {raw!r}")
        val = val.strip()
        if val.startswith("["):
            cur[key.strip()] = json.loads(val)
        elif val.startswith('"'):
            cur[key.strip()] = json.loads(val)
        else:
            cur[key.strip()] = float(val) if "." in val else int(val)
    return out


def _load(text: str) -> dict:
    try:
        import tomllib
        return tomllib.loads(text)
    except ModuleNotFoundError:
        return _parse_toml_subset(text)


def _read(path: str | Path | None, packaged: str) -> dict:
    if path is None:
        return _load(resources.read_text("data", packaged))
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return json.loads(text) if p.suffix.lower() == ".json" else _load(text)


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #

@dataclass
class Candidate:
    date: pd.Timestamp
    name: str
    kind: str
    scope: str = "all"
    end: pd.Timestamp | None = None
    source: str = ""
    check: str = ""
    note: str = ""

    def applies_to(self, category: str, topic: str | None = None) -> bool:
        if self.scope == "all":
            return topic is None
        if self.scope.startswith("topic:"):
            return topic is not None and self.scope[6:].strip().lower() == topic.lower()
        if topic is not None:
            return False
        return category == self.scope or category.split(".")[0] == self.scope


def load_candidates(path: str | Path | None = None, mode: str = "add") -> list[Candidate]:
    rows = []
    if path is None or mode == "add":
        rows += _read(None, "candidates.toml").get("candidate", [])
    if path is not None:
        rows += _read(path, "").get("candidate", [])
    out = []
    for r in rows:
        missing = {"date", "name", "kind"} - set(r)
        if missing:
            raise ValueError(f"candidate {r.get('name', '?')!r}: missing {sorted(missing)}")
        if r["kind"] not in KINDS:
            raise ValueError(f"candidate {r['name']!r}: kind must be one of {KINDS}")
        out.append(Candidate(date=pd.Timestamp(r["date"]), name=r["name"], kind=r["kind"],
                             scope=r.get("scope", "all"), end=pd.Timestamp(r["end"]) if r.get("end") else None,
                             source=r.get("source", ""), check=r.get("check", ""), note=r.get("note", "")))
    return sorted(out, key=lambda c: c.date)


def candidates_table(cands: list[Candidate]) -> pd.DataFrame:
    return pd.DataFrame([{"date": c.date.date(), "end": c.end.date() if c.end is not None else None, "name": c.name,
                          "kind": c.kind, "scope": c.scope, "check": c.check, "source": c.source, "note": c.note}
                         for c in cands])


def inside(cands: list[Candidate], lo: pd.Timestamp, hi: pd.Timestamp, category: str,
           topic: str | None = None, kinds: tuple[str, ...] | None = None) -> list[Candidate]:
    """Candidates that apply to the series and overlap [lo, hi]."""
    sel = []
    for c in cands:
        if not c.applies_to(category, topic) or (kinds and c.kind not in kinds):
            continue
        end = c.end if c.end is not None else c.date
        if c.date <= hi and end >= lo:
            sel.append(c)
    return sel


# --------------------------------------------------------------------------- #
# Topics
# --------------------------------------------------------------------------- #

@dataclass
class Topic:
    name: str
    patterns: list[str] = field(default_factory=list)

    def regex(self) -> re.Pattern:
        return re.compile("|".join(f"(?:{p})" for p in self.patterns), re.IGNORECASE)


def load_topics(path: str | Path | None = None) -> list[Topic]:
    rows = _read(path, "topics.toml").get("topic", [])
    out = []
    for r in rows:
        if not r.get("name") or not r.get("patterns"):
            raise ValueError(f"topic {r!r}: needs a name and a list of patterns")
        t = Topic(r["name"], list(r["patterns"]))
        t.regex()                                  # fails early on a bad pattern
        out.append(t)
    return out


def topic_flags(titles: pd.Series, topics: list[Topic]) -> pd.DataFrame:
    t = titles.fillna("").astype(str)
    return pd.DataFrame({tp.name: t.str.contains(tp.regex(), regex=True) for tp in topics}, index=titles.index)
