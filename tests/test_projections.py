import numpy as np
import pandas as pd

from arxiv_trends import projections as pj


def test_rules_on_small_cases():
    a = lambda *x: np.array(x)
    solo = [a(0)] * 5
    assert [f(solo, 1) for f in pj.RULES.values()] == [3, 3, 3]
    # Four papers by the same pair: enough places if they take turns.
    pair = [a(0, 1)] * 4
    assert (pj.coordinated(pair, 2), pj.first_author(pair, 2), pj.per_author(pair, 2)) == (0, 2, 2)
    # The matching has to move papers around: author 0 is needed for the solo ones.
    mixed = [a(0, 1), a(0, 1), a(0), a(0)]
    assert pj.coordinated(mixed, 2) == 0
    assert pj.coordinated([], 0) == 0


def test_over_cap_counts_calendar_months():
    et = pd.to_datetime(["2026-09-30 10:00", "2026-09-30 11:00", "2026-09-30 12:00", "2026-10-01 09:00"])
    p = pd.DataFrame({"sent": et, "n_person_authors": 1})
    t = pj.over_cap(p, [["a x"]] * 4)
    assert t.loc["2026-09", "solo_three_plus"] == 1 and t.loc["2026-09", "coordinated"] == 1
    assert t.loc["2026-10", "coordinated"] == 0


def test_larger_flood_bites_only_when_few_hands_carry_it():
    rng = np.random.default_rng(1)
    n = 3000
    keys = [[f"p{i}" for i in rng.choice(2500, k, replace=False)] for k in rng.integers(1, 6, n)]
    et = pd.Timestamp("2025-10-01") + pd.to_timedelta(rng.uniform(0, 364, n), unit="D")
    p = pd.DataFrame({"sent": et, "n_person_authors": [len(k) for k in keys]})
    g = pj.cap_under_growth(p, keys, {"people": .4, "output": .3, "team": .3}, sizes=(1, 6), reps=3)
    big = g.loc[6].set_index("route")
    assert big.loc["as_now", "first_author_pct"] < big.loc["same_people", "first_author_pct"] \
        < big.loc["solo_only", "first_author_pct"]
    assert (g["coordinated_pct"] <= g["first_author_pct"] + 1e-9).all()


def test_mornings_start_together_and_keep_todays_growth():
    m = pj.mornings(90, pd.Timestamp("2026-12-23"), before=.09, now=.40, excess=1.6, ceiling=1.9)
    assert np.allclose(m.iloc[0], 90)
    d = np.log(m.iloc[1] / m.iloc[0])
    assert abs(d["fills_up"] / d["wrong"] - 1) < .05            # continuous growth
    assert m["right"].iloc[-1] < m["fills_up"].iloc[-1] < m["wrong"].iloc[-1]
    assert abs(m["fills_up"].iloc[-1] / m["right"].iloc[-1] - 1.9 / 1.6) < .01


def test_hindcast_is_exact_for_steady_growth():
    h = pj.hindcast(pd.Series(100 * 1.1 ** np.arange(30.), index=range(1990, 2020)))
    assert np.allclose(h[["last", "long"]], 1)


def test_tides_are_the_data_and_the_two_paces():
    import numpy as np
    import pandas as pd
    from arxiv_trends.projections import tides
    days = pd.date_range("2010-01-01", "2026-12-23")
    s = pd.Series(10 * 1.1 ** ((days - days[0]).days / 365.25), index=days)
    d = tides(s, 0.10, 0.40)
    # The past is the count itself, and nothing is drawn after the last day.
    assert abs(d["past"][2020][183] / s["2020-07-02"] - 1) < 0.01
    assert np.isnan(d["past"][2026][-1]) and np.isfinite(d["past"][2026][340])
    # Each story grows by its own pace from year to year.
    for k, g in (("right", 1.10), ("wrong", 1.40)):
        assert sorted(d[k]) == [2027, 2028, 2029, 2030, 2031]
        assert abs(d[k][2029].mean() / d[k][2028].mean() - g) < 1e-9
