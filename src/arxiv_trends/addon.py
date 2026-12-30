"""Optional outputs of one's own.

A folder ``private`` inside the package may add options and outputs to a run. It
is ignored by git, and nothing here needs it. Its ``__init__`` offers

* ``add_arguments(parser)``: switches for the ``run`` command,
* ``OUTPUTS``: for each switch a function ``(out, run)`` that returns the files it wrote,
* ``report(made, link)``: lines for ``report.md``."""

from __future__ import annotations

import importlib.util


def load():
    """The private folder as a module, or None where there is none."""
    if importlib.util.find_spec("arxiv_trends.private") is None:
        return None
    from . import private
    return private if hasattr(private, "OUTPUTS") else None


def chosen(args) -> tuple[str, ...]:
    mod = load()
    return tuple(name for name in mod.OUTPUTS if getattr(args, name, False)) if mod else ()
