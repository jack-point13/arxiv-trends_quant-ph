"""Run manifest: everything needed to reproduce an output folder."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from . import __version__

_PACKAGES = ("numpy", "pandas", "pyarrow", "matplotlib", "scipy", "statsmodels", "patsy")


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "arxiv-trends": __version__}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def data_hash(papers: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for bid, ver, pub in zip(papers["base_id"], papers["version"], papers["published"].astype(str)):
        h.update(f"{bid}|{ver}|{pub}\n".encode())
    return h.hexdigest()


def write_manifest(path: Path, args: dict, papers: pd.DataFrame, stages_run: list[str],
                   stages_skipped: dict[str, str], extra: dict | None = None) -> dict:
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": args,
        "versions": package_versions(),
        "data": {"papers": int(len(papers)), "sha256": data_hash(papers)},
        "stages_run": stages_run,
        "stages_skipped": stages_skipped,
        **(extra or {}),
    }
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
