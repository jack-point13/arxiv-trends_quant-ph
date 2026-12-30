"""The package must run without pip and without PATH changes, in three ways:
launcher script, single-file .pyz, and ``python -m`` from ``src``. Each is
started as a fresh process, from an unrelated folder, with no PYTHONPATH."""

import os
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from arxiv_trends._deps import require
from arxiv_trends.cli import with_default_command
from arxiv_trends.pipeline import RunConfig, run
from fakearxiv import FakeArxiv, FakeServer, synthetic_corpus

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.fixture(scope="module")
def filled_cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cache")
    fake = FakeArxiv(synthetic_corpus(datetime(2025, 10, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)))
    with FakeServer(fake) as srv:
        run(RunConfig(start=date(2025, 10, 1), end=date(2026, 1, 31), cache_dir=tmp / "cache",
                      out_dir=tmp / "seed_out", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                      stages=("fetch", "series")))
    return tmp / "cache"


@pytest.fixture(scope="module")
def pyz(tmp_path_factory):
    target = tmp_path_factory.mktemp("dist") / "arxiv-trends.pyz"
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_pyz.py"), str(target)],
                   check=True, env=clean_env(), cwd=tmp_path_factory.getbasetemp())
    return target


def launchers(pyz):
    return {
        "script": ([sys.executable, str(ROOT / "run_arxiv_trends.py")], None),
        "pyz": ([sys.executable, str(pyz)], None),
        "module": ([sys.executable, "-m", "arxiv_trends"], ROOT / "src"),
    }


@pytest.mark.parametrize("kind", ["script", "pyz", "module"])
def test_version_without_install(kind, pyz, tmp_path):
    cmd, cwd = launchers(pyz)[kind]
    out = subprocess.run(cmd + ["--version"], capture_output=True, text=True, env=clean_env(),
                         cwd=cwd or tmp_path)
    assert out.returncode == 0 and "arxiv-trends" in out.stdout


@pytest.mark.parametrize("kind", ["script", "pyz", "module"])
def test_offline_run_without_install(kind, pyz, filled_cache, tmp_path):
    cmd, cwd = launchers(pyz)[kind]
    out_dir = tmp_path / "out"
    # No explicit 'run': it is the default command.
    args = ["--offline", "--start", "2025-12-01", "--end", "2026-01-31", "--stages", "fetch,series",
            "--cache-dir", str(filled_cache), "--out-dir", str(out_dir), "--log-level", "warning"]
    res = subprocess.run(cmd + args, capture_output=True, text=True, env=clean_env(), cwd=cwd or tmp_path)
    assert res.returncode == 0, res.stderr
    daily = pd.read_csv(out_dir / "data" / "daily.csv", index_col=0)
    assert len(daily) == 62 and daily["papers"].sum() > 0


def test_resources_readable_from_pyz(pyz, tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from arxiv_trends import resources; print(resources.read_text('config.py')[:20])")
    res = subprocess.run([sys.executable, "-c", code, str(pyz)], capture_output=True, text=True,
                         env=clean_env(), cwd=tmp_path)
    assert res.returncode == 0 and "Built-in defaults" in res.stdout


def test_default_command():
    assert with_default_command([]) == ["run"]
    assert with_default_command(["--start", "2020-01-01"]) == ["run", "--start", "2020-01-01"]
    assert with_default_command(["cache-info"]) == ["cache-info"]
    assert with_default_command(["--version"]) == ["--version"]


def test_missing_dependency_message(capsys):
    with pytest.raises(SystemExit) as e:
        require(["numpy", "surely_not_a_real_package_xyz"], "this run")
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "surely_not_a_real_package_xyz" in err and "pip install" in err and "numpy" not in err.split("installed:")[1]


def test_pyz_runs_model_and_figures_with_bundled_font(pyz, filled_cache, tmp_path):
    out_dir = tmp_path / "out"
    args = ["--offline", "--start", "2025-10-01", "--end", "2026-01-31", "--bootstrap-n", "0",
            "--stages", "fetch,series,describe,seasonal", "--cache-dir", str(filled_cache),
            "--out-dir", str(out_dir), "--log-level", "warning"]
    res = subprocess.run([sys.executable, str(pyz)] + args, capture_output=True, text=True,
                         env=clean_env(), cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert (out_dir / "figures" / "01_headline.png").exists()
    assert (out_dir / "figures" / "06_diagnostics_square.pdf").exists()
    assert (out_dir / "tables" / "seasonal_components.csv").exists()
    assert "findfont" not in res.stderr


def test_private_folder_is_optional(tmp_path):
    """A folder ``private`` adds its own switches; the public file never carries it."""
    import shutil
    import zipfile
    pkg = tmp_path / "src" / "arxiv_trends"
    shutil.copytree(ROOT / "src" / "arxiv_trends", pkg, ignore=shutil.ignore_patterns("private", "__pycache__"))
    shutil.copytree(ROOT / "tools", tmp_path / "tools")

    def helptext():
        return subprocess.run([sys.executable, "-m", "arxiv_trends", "run", "--help"], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(tmp_path / "src")}).stdout
    assert "--mine" not in helptext() and "--category" in helptext()
    (pkg / "private").mkdir()
    (pkg / "private" / "__init__.py").write_text(
        "OUTPUTS = {'mine': None}\n\ndef add_arguments(p):\n    p.add_argument('--mine', action='store_true')\n")
    assert "--mine" in helptext()
    for flags, there in ([], False), (["--private"], True):
        target = tmp_path / "out.pyz"
        subprocess.run([sys.executable, str(tmp_path / "tools" / "build_pyz.py"), *flags, str(target)], check=True)
        assert any("private/" in n for n in zipfile.ZipFile(target).namelist()) == there
