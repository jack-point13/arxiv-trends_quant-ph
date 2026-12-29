"""Friendly dependency checks, so a run without pip gives a clear message
instead of a traceback. Imports nothing heavy itself."""

from __future__ import annotations

import importlib.util
import sys

MIN_PYTHON = (3, 10)

# Needed by every run.
CORE = ("numpy", "pandas", "pyarrow")

# Needed only by particular stages.
STAGE_DEPS = {
    "describe": ("matplotlib", "scipy"),
    "seasonal": ("matplotlib", "scipy", "statsmodels"),
    "authors": ("matplotlib", "scipy"),
    "events": ("matplotlib", "scipy", "statsmodels"),
    "report": ("matplotlib",),
}


def missing(names) -> list[str]:
    return [n for n in dict.fromkeys(names) if importlib.util.find_spec(n) is None]


def require(names, purpose: str) -> None:
    """Exit with an install hint if any package is missing."""
    gone = missing(names)
    if gone:
        sys.stderr.write(
            f"arxiv-trends: {purpose} needs these Python packages, which are not installed: "
            f"{', '.join(gone)}\n"
            f"Install them with:\n    {sys.executable} -m pip install {' '.join(gone)}\n")
        raise SystemExit(2)


def check_python() -> None:
    if sys.version_info < MIN_PYTHON:
        sys.stderr.write(f"arxiv-trends needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; "
                         f"this is {sys.version.split()[0]}.\n")
        raise SystemExit(2)
