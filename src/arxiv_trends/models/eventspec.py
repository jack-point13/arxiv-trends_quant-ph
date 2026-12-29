"""Event specifications: what happened, when, and what its signature is
expected to look like.

Shapes (all multiplicative on expected submissions, i.e. additive on the log
scale; ``t`` = years since the event):

* ``step``  - lasting level shift from the event on:          1[t >= 0]
* ``slope`` - change in the growth rate from the event on:     max(t, 0)
* ``ramp``  - level shift phased in over ``width`` months:     smoothstep(t / width)
* ``pulse`` - temporary bump decaying with a half-life:        1[t >= 0] * 2^(-t / half_life)
* ``break`` - step and slope together (two coefficients)
* ``acceleration`` - growth rate rising steadily from the event: max(t, 0)^2
* ``adoption`` - growth rate rising over ``width`` months to a new rate, then
  constant (``adoption_months`` grid)
* ``rush_step`` - a rush in the days before the date (``rush_days`` grid)
  and a level change from it on, for policies with an announced start

``ramp`` widths and ``pulse`` half-lives are estimated by profile likelihood
over the given grids. An event either has a fixed ``date`` or a ``search``
window, in which case its date is estimated from the data.

Custom events come from a TOML (Python 3.11+) or JSON file::

    [[event]]
    name = "QIP 2027 deadline rush"
    date = "2026-10-05"
    shape = "pulse"
    half_life_months = [0.25, 0.5, 1]
    pre_years = 3
    post_months = 3

or in JSON: ``{"event": [{"name": ..., "date": ..., "shape": ...}]}``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import pandas as pd

SHAPES = ("step", "slope", "ramp", "pulse", "break", "acceleration", "adoption", "rush_step")
GROWTH_SHAPES = ("slope", "acceleration", "adoption")
OUTCOMES = ("papers", "weekend_share", "solo_share", "cs_share", "crosslist_share", "team_size")


@dataclass
class EventSpec:
    name: str
    date: str | None = None                     # ISO date, or None with ``search``
    search: tuple[str, str] | None = None       # [start, end] window for an estimated date
    shape: str = "step"
    alternatives: list[str] = field(default_factory=list)
    ramp_months: list[float] = field(default_factory=lambda: [1, 3, 6, 12, 18])
    half_life_months: list[float] = field(default_factory=lambda: [1, 3, 6, 12, 24])
    adoption_months: list[float] = field(default_factory=lambda: [6, 12, 24, 36])
    rush_days: list[float] = field(default_factory=lambda: [3, 7, 14])
    pre_years: float = 5.0
    post_months: float = 24.0
    fit_extra_months: float = 12.0              # fit window extends this far past the excess window
    min_post_days: int = 60
    sensitivity_dates: list[str] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=lambda: list(OUTCOMES))
    label: str | None = None                    # short name for figures
    note: str = ""

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"event {self.name!r}: shape must be one of {SHAPES}, got {self.shape!r}")
        bad = [a for a in self.alternatives if a not in SHAPES]
        if bad:
            raise ValueError(f"event {self.name!r}: unknown alternative shapes {bad}")
        if (self.date is None) == (self.search is None):
            raise ValueError(f"event {self.name!r}: give exactly one of 'date' or 'search'")
        if self.search is not None:
            self.search = (str(self.search[0]), str(self.search[1]))
            if pd.Timestamp(self.search[1]) <= pd.Timestamp(self.search[0]):
                raise ValueError(f"event {self.name!r}: search window end must follow its start")
        bad_out = [o for o in self.outcomes if o not in OUTCOMES]
        if bad_out:
            raise ValueError(f"event {self.name!r}: unknown outcomes {bad_out}; choose from {OUTCOMES}")
        if self.pre_years < 1 or self.post_months <= 0:
            raise ValueError(f"event {self.name!r}: pre_years must be >= 1 and post_months > 0")

    @property
    def short(self) -> str:
        return self.label or self.name

    def shapes(self) -> list[str]:
        return list(dict.fromkeys([self.shape, *self.alternatives]))

    def anchor(self) -> pd.Timestamp:
        """A representative date (search events: middle of the window)."""
        if self.date:
            return pd.Timestamp(self.date)
        a, b = (pd.Timestamp(x) for x in self.search)
        return a + (b - a) / 2


DEFAULT_EVENTS = (
    EventSpec("COVID-19 pandemic declared", date="2020-03-11", shape="pulse", alternatives=["break"],
              label="COVID-19", note="Temporary bump with an estimated decay; the end of the WHO emergency "
                                     "(2023-05-05) is context only."),
    EventSpec("ChatGPT released", date="2022-11-30", shape="ramp", alternatives=["slope", "acceleration"],
              sensitivity_dates=["2023-03-14"], label="ChatGPT",
              note="Tested as a dated event; the growth-regime analysis estimates when growth changed "
                   "without assuming this date. GPT-4 (2023-03-14) as a sensitivity date."),
    EventSpec("arXiv per-submitter cap", date="2026-10-01", shape="step", alternatives=["rush_step"],
              label="arXiv cap", post_months=12,
              note="Two submissions per submitter per month from 2026-10-01, announced that day at 15:00 US "
                   "Eastern, so a rush beforehand is not expected; the spike of 28 Sep - 5 Oct 2026 in quant-ph "
                   "follows the QIP 2027 arXiv deadlines. Few months of data after it; the smallest detectable "
                   "effect is reported."),
)


def _from_mapping(m: dict) -> EventSpec:
    known = {f.name for f in fields(EventSpec)}
    unknown = set(m) - known
    if unknown:
        raise ValueError(f"event {m.get('name', '?')!r}: unknown keys {sorted(unknown)}")
    if "search" in m and m["search"] is not None:
        m = {**m, "search": tuple(m["search"])}
    return EventSpec(**m)


def load_events(path: str | Path) -> list[EventSpec]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError as exc:      # Python 3.10
            raise ValueError("TOML event files need Python 3.11+; use a .json file instead") from exc
        data = tomllib.loads(text)
    elif path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        raise ValueError("event file must be .toml or .json")
    items = data.get("event", data.get("events"))
    if not isinstance(items, list) or not items:
        raise ValueError("event file must contain a list under 'event' (TOML [[event]] tables)")
    return [_from_mapping(dict(x)) for x in items]


def resolve_events(path: str | Path | None, mode: str = "add") -> list[EventSpec]:
    """Built-in events, plus (``add``) or replaced by (``replace``) a file's."""
    if mode not in ("add", "replace"):
        raise ValueError("events mode must be 'add' or 'replace'")
    custom = load_events(path) if path else []
    events = custom if (mode == "replace" and path) else [*DEFAULT_EVENTS, *custom]
    names = [e.name for e in events]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"duplicate event names: {sorted(dup)}")
    return events


def to_dict(e: EventSpec) -> dict:
    return asdict(e)
