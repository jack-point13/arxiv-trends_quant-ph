"""Stage 5: paper mode and the report."""

from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arxiv_trends.authors import run_authorship
from arxiv_trends.figures import style as st
from arxiv_trends.figures.descriptive import Context
from arxiv_trends.models.seasonal import fit_seasonal
from arxiv_trends.pipeline import RunConfig, run
from fakearxiv import FakeArxiv, FakeServer, synthetic_corpus
from synth import make_daily
from synth_authors import make_papers

UTC = timezone.utc
SIM = "SIMULATED DATA - test fixture"


@pytest.fixture(scope="module")
def world():
    daily, _ = make_daily(start="2019-01-01", end="2023-12-31", level0=20, growth=0.08, seed=11)
    seas = fit_seasonal(daily, n_boot=0, seed=1, max_harmonics=2)
    papers, _ = make_papers(start="2019-01-01", end="2023-12-31", papers_per_day=2.0, seed=2)
    auth = run_authorship(papers, n_draws=20)
    ctx = Context("SIM", "primary", "et", "2019-01-01", "2023-12-31", "n/a", SIM)
    return dict(daily=daily, seasonal=seas, papers=papers, authorship=auth, ctx=ctx)


def test_paper_mode_writes_captions(world, tmp_path):
    from arxiv_trends.figures.descriptive import make_all
    st.set_mode("paper")
    try:
        files = make_all(tmp_path, world["ctx"], world["daily"], {"seasonal": world["seasonal"]})
    finally:
        st.set_mode("report")
    names = {p.name for p in files}
    assert "01_headline.png" in names and "01_headline.caption.txt" in names
    assert not any("_square" in n for n in names)
    cap = (tmp_path / "figures" / "01_headline.caption.txt").read_text()
    assert "Papers per day" in cap and cap.strip().endswith(".")
    assert st.MODE == "report"


def test_cohort_stream_counts_people(world):
    cs = world["authorship"].cohort_stream
    assert cs is not None and list(cs.index) == sorted(cs.index)
    # Nobody is active before their own generation.
    for coh in cs.columns:
        assert (cs.loc[cs.index < coh, coh] == 0).all()
    assert cs.to_numpy().sum() > 0


def test_pipeline_report_and_flags(tmp_path):
    corpus = synthetic_corpus(datetime(2022, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC), per_day=5)
    with FakeServer(FakeArxiv(corpus)) as srv:
        res = run(RunConfig(start=date(2022, 1, 1), end=date(2024, 12, 31), cache_dir=tmp_path / "cache",
                            out_dir=tmp_path / "out", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                            bootstrap_n=0, placebo_n=10, event_sims=0, event_robustness=False))
    assert "report" in res.stages_run
    text = (tmp_path / "out" / "report.md").read_text()
    assert "## Key numbers" in text and "## Figures" in text and "figures/01_headline.png" in text
    assert not (res.flags["severity"] == "error").any()


def test_cli_accepts_stage5_flags():
    from arxiv_trends.cli import build_parser
    a = build_parser().parse_args(["run", "--figure-style", "paper"])
    assert a.figure_style == "paper"


def _lightness(h: str) -> float:
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = float(c @ [0.2126, 0.7152, 0.0722])
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


def test_colour_roles_survive_greyscale():
    """Roles drawn side by side must differ in lightness, not only in hue.
    Orange (forecast) sits near grey in lightness by design: it is always
    told apart by form as well (hollow markers, a filled band)."""
    from arxiv_trends.figures.authorship import COARSE_COLORS
    L = _lightness
    assert L(st.OBSERVED) - L(st.ACCENT) >= 10          # estimate vs observed data
    assert L(st.CONTEXT) - L(st.ACCENT) >= 15
    assert L(st.ACCENT) - L(st.INK) >= 30               # estimate vs counterfactual
    ramp = [L(c) for c in COARSE_COLORS]                # ordered team sizes: light to dark
    assert all(a - b >= 12 for a, b in zip(ramp, ramp[1:]))
    ordinal = [L(c) for c in st.ordinal(6)]
    assert all(a > b for a, b in zip(ordinal, ordinal[1:]))


