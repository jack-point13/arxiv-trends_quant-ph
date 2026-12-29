"""Built-in defaults. Everything here can be overridden from the command line."""

from __future__ import annotations

import os
from datetime import date

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OAI_URL = "https://oaipmh.arxiv.org/oai"          # bulk interface: the only one that names the submitter

# arXiv itself started in August 1991. "--start archive" begins here; months
# before a category's first paper cost one request each, once, and are cached.
ARXIV_START = date(1991, 8, 1)

DEFAULT_CATEGORY = "quant-ph"
DEFAULT_CONTACT = os.environ.get("ARXIV_TRENDS_CONTACT", "")      # set by whoever runs the program

# arXiv API terms: at most one request every three seconds, one connection.
MIN_REQUEST_INTERVAL_S = 3.0
MAX_PAGE_SIZE = 2000            # documented maximum per request
DEFAULT_PAGE_SIZE = 2000
DEFAULT_TIMEOUT_S = 120
DEFAULT_MAX_RETRIES = 5

# Cache refresh policy.
REFRESH_MIN_AGE_HOURS = 24      # a month is re-fetched at most once a day
FINAL_GRACE_DAYS = 7            # a month fetched this long after it ended is final
PROVISIONAL_DAYS = 7            # days this close to the end date are provisional

DAY_DEFINITIONS = ("et", "utc", "arxiv-cycle")
LISTINGS = ("primary", "crosslist", "all")
ARXIV_TZ = "America/New_York"
ARXIV_CUTOFF_HOUR_ET = 14       # submission cutoff, 14:00 US Eastern

# Monthly reference totals for validation: (category, "YYYY-MM") -> count.
# The listing definition they correspond to is reported, not assumed.
REFERENCE_TOTALS: dict[tuple[str, str], int] = {
    ("quant-ph", "2026-04"): 1696,
}

# Author-list entries that name a group rather than a person.
COLLABORATION_PATTERN = (
    r"\b(collaboration|consortium|collaborators|team|group|project|"
    r"partnership|experiment|initiative)\b"
)

PIPELINE_STAGES = ("fetch", "series", "describe", "seasonal", "authors", "regimes", "events", "report")
IMPLEMENTED_STAGES = ("fetch", "series", "describe", "seasonal", "authors", "regimes", "events", "report")

# Dated events marked on figures (and screened in stage 4).
EVENTS = (
    ("COVID-19 pandemic declared", "2020-03-11"),
    ("ChatGPT released", "2022-11-30"),
    ("arXiv per-submitter cap", "2026-10-01"),
)
