import pandas as pd
import pytest

import metrics as m
from ask import periods
from ask.fmt import usd
from ask.queries import Answer, Unanswerable, check_plan_filters, run
from ask.spec import QuerySpec

AS_OF = m.as_of_date()
df = m.clean()


def ask(metric, **kw) -> Answer:
    return run(QuerySpec(metric, **kw), df, AS_OF)


def test_as_of_is_pinned():
    assert AS_OF == pd.Timestamp("2026-10-11")


def test_usd_matches_dashboard():
    assert usd(48_507_792) == "$48.5M"
    assert usd(950_000) == "$950K"


def test_premium_ytd_matches_dashboard():
    a = ask("premium")
    assert a.value == pytest.approx(m.gwp(df, "2026-01-01", AS_OF))
    assert a.value == pytest.approx(48_507_792, abs=1)
    assert a.headline == "GWP, this year (Jan 1 – Oct 11, 2026), is $48.5M."
    assert a.policy_count == len(a.rows)


def test_premium_vs_last_year():
    a = ask("premium", compare_last_year=True)
    assert "$48.5M" in a.headline and "$37.6M" in a.headline and "+29%" in a.headline


def test_revenue_ytd():
    assert ask("revenue").value == pytest.approx(4_170_674, abs=1)


def test_policies_bound_ytd():
    assert ask("policies_bound").value == 402


def test_list_last_week_total():
    a = ask("list_policies", period=periods.last_days(AS_OF, 7))
    assert a.value == pytest.approx(5_195_847, abs=1)
    assert a.rows["premium_usd"].is_monotonic_decreasing
    assert a.policy_count == len(a.rows)
    assert a.value == pytest.approx(a.rows["premium_usd"].sum())


def test_biggest_deal_last_quarter():
    p = periods.last_quarter(AS_OF)
    a = ask("list_policies", period=p, top_n=1)
    b = m.bound(df)
    b = b[(b["bound_date"] >= "2026-07-01") & (b["bound_date"] <= "2026-09-30")]
    assert len(a.rows) == 1
    assert a.value == pytest.approx(b["premium_usd"].max())


def test_bind_rate_ytd():
    assert ask("bind_rate").value == pytest.approx(0.4547, abs=5e-5)


def test_bind_rate_by_quarter():
    a = ask("bind_rate", group_by="quarter")
    assert "2026Q3" in a.table.index
    assert {"bind_rate", "decided", "still_open"} <= set(a.table.columns)


def test_bind_rate_other_group_unanswerable():
    with pytest.raises(Unanswerable):
        ask("bind_rate", group_by="region")


def test_pipeline_total():
    assert ask("pipeline").value == pytest.approx(10_580_421, abs=1)


def test_region_filters():
    assert ask("premium", filters={"region": "LATAM"}).value == pytest.approx(13_780_925, abs=1)
    a = ask("premium", filters={"region": "APAC"})
    assert a.value == pytest.approx(9_391_641, abs=1)
    assert "APAC" in a.headline and "region" in a.filters_text


def test_plan_vs_actual_ytd():
    a = ask("plan_vs_actual")
    assert a.table.loc["Total", "plan_usd"] == pytest.approx(54_926_161, abs=1)
    assert a.value == pytest.approx(48_507_792, abs=1)
    assert "88% of plan" in a.headline


def test_plan_single_line():
    a = ask("plan_vs_actual", filters={"line_of_business": "Energy"})
    assert list(a.table.index) == ["Energy"]


def test_plan_with_region_raises_unanswerable():
    with pytest.raises(Unanswerable, match="can't compare region to plan"):
        ask("plan_vs_actual", filters={"region": "LATAM"})


def test_plan_outside_2026_raises():
    with pytest.raises(Unanswerable, match="only covers 2026"):
        ask("plan_vs_actual", period=periods.year(AS_OF, 2025))


def test_check_plan_filters_message():
    check_plan_filters({"line_of_business": "Energy"})
    with pytest.raises(Unanswerable) as e:
        check_plan_filters({"line_of_business": "Energy", "business_type": "new"})
    assert (
        str(e.value)
        == "The plan is only broken down by line of business and month, so I can't compare new/renewal business to plan."
    )


def test_renewals_before_year_end():
    p = periods.rest_of_year(AS_OF)
    a = ask("renewals_due", period=p)
    assert len(a.rows) > 0
    assert a.rows["expiry_date"].between("2026-10-12", "2026-12-31").all()
    assert (a.rows["status"] == "bound").all()


def test_renewals_default_window_unchanged_for_existing_callers():
    assert len(m.renewals_due(df, AS_OF)) == len(m.renewals_due(df, AS_OF, days=90))


def test_group_by_broker_includes_direct():
    a = ask("premium", group_by="broker")
    assert "Direct" in a.table.index
    assert a.table["value"].is_monotonic_decreasing


def test_top_clients():
    a = ask("premium", group_by="client_name", top_n=10)
    assert len(a.table) == 10
    assert a.headline.startswith("Top 10 clients by GWP, this year (Jan 1 – Oct 11, 2026): ")
    assert a.table.index[0] in a.headline


def test_group_by_month():
    a = ask("premium", group_by="month")
    assert a.table["value"].sum() == pytest.approx(48_507_792, abs=1)
    assert all(len(i) == 7 for i in a.table.index)


def test_unknown_client_is_zero_not_error():
    a = ask("premium", filters={"client_name": "No Such Client"})
    assert a.value == 0.0 and a.policy_count == 0


def test_future_period_is_unanswerable_for_backward_metrics():
    with pytest.raises(Unanswerable, match="hasn't happened yet .* Oct 11, 2026"):
        ask("premium", period=periods.rest_of_year(AS_OF))
    with pytest.raises(Unanswerable, match="hasn't happened yet"):
        ask("plan_vs_actual", period=periods.rest_of_year(AS_OF))


def test_period_before_data_is_unanswerable():
    p = periods.Period(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), "2023")
    with pytest.raises(Unanswerable, match="data starts in January 2024"):
        ask("premium", period=p)


def test_renewals_in_the_past_are_unanswerable():
    with pytest.raises(Unanswerable, match="Renewals look forward from Oct 11, 2026"):
        ask("renewals_due", period=periods.this_month(AS_OF))
    a = ask("renewals_due", period=periods.rest_of_quarter(AS_OF))
    assert a.policy_count > 0


def test_bind_rate_rows_are_metrics_decided_quotes():
    a = ask("bind_rate")
    d = m.decided_quotes(df, "2026-01-01", AS_OF)
    assert set(a.rows["policy_id"]) == set(d["policy_id"])


# --- final review: labels and the NaN bind rate ----------------------------------------


def test_no_decided_quotes_this_period_never_renders_nan(monkeypatch):
    real = m.bind_rate

    def bind_rate(data, start, end):
        return float("nan") if pd.Timestamp(start).year == AS_OF.year else real(data, start, end)

    monkeypatch.setattr(m, "bind_rate", bind_rate)
    a = ask("bind_rate", compare_last_year=True)
    assert "nan" not in a.headline.lower()
    assert "n/a (no decided quotes)" in a.headline


def test_top_one_is_singular():
    a = ask("premium", group_by="broker", top_n=1)
    assert a.headline.startswith("Top broker by GWP, this year")
    a = ask("list_policies", top_n=1)
    assert a.headline.startswith("Top bound policy, this year")


def test_no_filters_means_no_for_all_policies():
    for metric in ("premium", "revenue", "policies_bound", "pipeline", "renewals_due", "list_policies"):
        assert "for all policies" not in ask(metric).headline, metric


def test_business_type_reads_as_business():
    a = ask("revenue", filters={"business_type": "renewal"})
    assert a.headline.startswith("Arbol revenue from renewal business, this year")
    a = ask("premium", filters={"line_of_business": "Energy", "business_type": "new"})
    assert a.headline.startswith("GWP for Energy from new business, this year")


def test_pipeline_with_a_period_has_no_nested_brackets():
    a = ask("pipeline", period=periods.ytd(AS_OF))
    assert "((" not in a.headline and "))" not in a.headline
    assert "(this year (" not in a.headline
    assert a.headline.startswith("Open pipeline, quoted this year (Jan 1 – Oct 11, 2026): ")
