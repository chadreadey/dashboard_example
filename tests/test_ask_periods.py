import pandas as pd
import pytest

from ask import periods as P
from ask.spec import QuerySpec

AS_OF = pd.Timestamp("2026-10-11")  # a Sunday


@pytest.mark.parametrize(
    "fn, args, start, end",
    [
        (P.ytd, (), "2026-01-01", "2026-10-11"),
        (P.last_days, (7,), "2026-10-05", "2026-10-11"),
        (P.last_days, (30,), "2026-09-12", "2026-10-11"),
        (P.this_month, (), "2026-10-01", "2026-10-11"),
        (P.last_month, (), "2026-09-01", "2026-09-30"),
        (P.this_quarter, (), "2026-10-01", "2026-10-11"),
        (P.last_quarter, (), "2026-07-01", "2026-09-30"),
        (P.quarter, (2,), "2026-04-01", "2026-06-30"),
        (P.quarter, (4,), "2026-10-01", "2026-10-11"),
        (P.quarter, (3, 2025), "2025-07-01", "2025-09-30"),
        (P.month, (9,), "2026-09-01", "2026-09-30"),
        (P.month, (11,), "2025-11-01", "2025-11-30"),  # Nov 2026 hasn't started
        (P.year, (2025,), "2025-01-01", "2025-12-31"),
        (P.rest_of_year, (), "2026-10-12", "2026-12-31"),
        (P.next_days, (90,), "2026-10-12", "2027-01-09"),
        (P.all_time, (), "2024-01-01", "2026-10-11"),
    ],
)
def test_period(fn, args, start, end):
    p = fn(AS_OF, *args)
    assert p.start == pd.Timestamp(start)
    assert p.end == pd.Timestamp(end)


def test_same_window_last_year():
    p = P.same_window_last_year(P.ytd(AS_OF))
    assert p.start == pd.Timestamp("2025-01-01")
    assert p.end == pd.Timestamp("2025-10-11")


def test_ytd_label():
    assert P.ytd(AS_OF).label == "this year (Jan 1 – Oct 11, 2026)"


def test_last_quarter_label():
    assert P.last_quarter(AS_OF).label == "last quarter (Jul 1 – Sep 30, 2026)"


@pytest.mark.parametrize(
    "metric", ["premium", "revenue", "policies_bound", "list_policies", "bind_rate", "plan_vs_actual"]
)
def test_default_for_ytd_metrics(metric):
    assert P.default_for(metric, AS_OF) == P.ytd(AS_OF)


def test_default_for_pipeline_and_renewals():
    assert P.default_for("pipeline", AS_OF) is None
    assert P.default_for("renewals_due", AS_OF) == P.next_days(AS_OF, 90)


def test_spec_rejects_unknown_metric_filter_and_group():
    with pytest.raises(ValueError):
        QuerySpec("loss_ratio")
    with pytest.raises(ValueError):
        QuerySpec("premium", filters={"colour": "x"})
    with pytest.raises(ValueError):
        QuerySpec("premium", group_by="colour")


def test_spec_accepts_valid():
    s = QuerySpec("premium", filters={"region": "EMEA"}, group_by="month", top_n=5)
    assert s.period is None and s.compare_last_year is False


@pytest.mark.parametrize(
    "fn, args, name",
    [(P.quarter, (1, 2027), "Q1 2027"), (P.month, (12, 2026), "December 2026"), (P.year, (2027,), "2027")],
)
def test_future_period_raises(fn, args, name):
    with pytest.raises(ValueError, match=f"{name} hasn't started yet"):
        fn(AS_OF, *args)


def test_cross_year_label_shows_both_years():
    assert P.next_days(AS_OF, 90).label == "next 90 days (Oct 12, 2026 – Jan 9, 2027)"


def test_rest_of_month_and_quarter():
    m_ = P.rest_of_month(AS_OF)
    assert (m_.start, m_.end) == (pd.Timestamp("2026-10-12"), pd.Timestamp("2026-10-31"))
    assert m_.label == "rest of this month (Oct 12 – Oct 31, 2026)"
    q = P.rest_of_quarter(AS_OF)
    assert (q.start, q.end) == (pd.Timestamp("2026-10-12"), pd.Timestamp("2026-12-31"))
    assert q.label == "rest of this quarter (Oct 12 – Dec 31, 2026)"
