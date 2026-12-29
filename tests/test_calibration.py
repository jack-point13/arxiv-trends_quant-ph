"""The invented archives are what their description says."""

from dataclasses import fields

import numpy as np
import pandas as pd

from arxiv_trends import calibration as C
from arxiv_trends import experiments as X


def test_worlds_are_reproducible_and_keep_the_cap():
    w = {k: C.world(k, 1) for k in ("calm", "cap")}
    pd.testing.assert_frame_equal(w["cap"], C.world("cap", 1))
    assert w["cap"].iloc[0]["submitter"] != w["calm"].iloc[0]["submitter"] or len(w["cap"]) != len(w["calm"])
    for p in w.values():
        assert p["published"].is_monotonic_increasing and p["day"].between(C.START, C.END).all()
        assert all(s in a for s, a in zip(p["submitter"], p["authors"]))
        assert (p["authors"].str.len() == p["n_person_authors"]).all()
    a = C.Assumptions()
    c = w["calm"]
    per_day = c[c["day"].dt.year == 2015].shape[0] / 365
    assert abs(per_day / a.per_day[10] - 1) < 0.05
    late = lambda p: p[p["day"] >= "2026-10-01"].groupby(["submitter", p["day"].dt.month]).size()
    before = w["cap"][w["cap"]["day"].between("2026-07-01", "2026-09-22")]
    n = before.groupby(["submitter", before["day"].dt.month]).size()
    assert (late(w["cap"]) > 2).sum() < 0.6 * (n > 2).sum()
    solo = w["cap"].groupby(w["cap"]["day"].dt.year)["n_person_authors"].apply(lambda x: (x == 1).mean())
    assert solo[2026] > solo[2024] + 0.03


def test_the_report_explains_every_assumption(tmp_path):
    rows = [{"quantity": q, "reading": "no clear change", "p": 0.5, "value": 0.0, "usual": 0.0, "world": k, "seed": s}
            for q in X.EXPECTED for k in C.KINDS for s in (1, 2)]
    path = C.report(tmp_path, pd.DataFrame(rows), pd.DataFrame([C._one_case((6, 3))]))
    text = path.read_text(encoding="utf-8")
    for c in (C.Assumptions, C.Planted, C.OnsetSetting):
        for f in fields(c):
            assert f"`{f.name}`" in text and f.metadata["text"] in text
    assert "0 of 2" in text


def test_a_known_date_is_found():
    r = C._one_case((6, 4))                                   # a strong bend in mid-2025
    assert r["found_pct"] == 100 and r["in_95_range_pct"] >= 75 and abs(r["median_error_months"]) < 5


def test_corrected_p_values():
    res = {k: {"value": 1.0, "usual": 0.0, "lo": 0, "hi": 0, "p": p} for k, p in zip(X.EXPECTED, [.001, .012, .014, .02, .3, .4, .5, .6, .7])}
    t = X.verdicts(res)
    assert np.allclose(t["p_corrected"].iloc[:4], [.009, .042, .042, .045]) and np.isnan(t["p_corrected"].iloc[9])
