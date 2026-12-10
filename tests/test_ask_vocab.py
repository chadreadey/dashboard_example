import pandas as pd
import pytest

import metrics as m
from ask import periods
from ask.vocab import Vocab, extract

AS_OF = m.as_of_date()
VOCAB = Vocab.from_df(m.clean())


def ex(q):
    return extract(q, VOCAB, AS_OF)


# --- the brief's tests ---------------------------------------------------------


def test_lowercase_us_is_not_a_region():
    assert ex("who's sending us the most business").filters == {}


def test_uppercase_us_is_region():
    assert ex("how much US premium").filters == {"region": "US"}


def test_every_client_name_reads_as_client_only():
    for client in VOCAB.clients:
        e = ex(f"how much have we done with {client}")
        assert e.filters == {"client_name": client}, client
        assert e.client_candidates == []


def test_partial_client_is_candidates_not_filter():
    e = ex("how much with Gulf Coast")
    assert e.filters == {}
    assert len(e.client_candidates) == 2
    e = ex("how much with energy trading")
    assert "client_name" not in e.filters
    assert len(e.client_candidates) == 4


def test_misspelled_client_is_candidates():
    e = ex("how much have we done with Gulf Coast Energy Tradng")
    assert "Gulf Coast Energy Trading" in e.client_candidates
    assert "client_name" not in e.filters


@pytest.mark.parametrize("q", ["Latin America", "LatAm", "latam", "LATAM"])
def test_region_variants_latam(q):
    assert ex(f"how much {q} have we done").filters == {"region": "LATAM"}


def test_region_variant_asia_pacific():
    assert ex("premium in asia pacific").filters == {"region": "APAC"}


def test_cat_is_catastrophe_only_as_whole_word():
    assert ex("cat premium").filters == {"line_of_business": "Catastrophe"}
    assert ex("communication costs").filters == {}


def test_vs_last_year_is_comparison_not_period():
    e = ex("where are we for the year? and vs last year?")
    assert e.compare_last_year is True
    assert e.period == periods.ytd(AS_OF)
    assert "last year" not in e.text


def test_next_month_is_forecast():
    assert ex("what will we bind next month").forecast is True


def test_trend_sets_quarter_grouping():
    e = ex("is the bind rate getting better or worse")
    assert e.group_by == "quarter"
    assert e.period.start == pd.Timestamp("2025-01-01")
    assert e.period.end == AS_OF
    assert e.period.label == "since Jan 1, 2025 (Jan 1, 2025 – Oct 11, 2026)"
    assert e.period_key == "trend"


def test_renewal_business_is_filter():
    e = ex("renewal business this year")
    assert e.filters == {"business_type": "renewal"}
    assert "renewal business" not in e.text


# --- controller rulings R6/R8/R10 ----------------------------------------------


@pytest.mark.parametrize("q", ["premium in 2023", "premium in Q1 2023", "premium in March 2023"])
def test_before_data_start_is_out_of_range(q):
    e = ex(q)
    assert e.out_of_range == "The data starts in January 2024."
    assert e.period is None


@pytest.mark.parametrize("q", ["premium in Q1 2027", "premium in 2027", "premium in December 2026"])
def test_period_not_started_is_forecast(q):
    e = ex(q)
    assert e.forecast is True
    assert e.period is None
    assert e.out_of_range is None


def test_next_90_days_is_next_days_not_forecast():
    e = ex("what renewals are due in the next 90 days")
    assert e.forecast is False
    assert e.period == periods.next_days(AS_OF, 90)
    assert e.period_key == "next_days"


@pytest.mark.parametrize(
    "q, key, expected",
    [
        ("premium this quarter", "this_quarter", periods.this_quarter(AS_OF)),
        ("premium this month", "this_month", periods.this_month(AS_OF)),
        ("what's GWP YTD", "ytd", periods.ytd(AS_OF)),
        ("what closed last week", "last_days", periods.last_days(AS_OF, 7)),
        ("what closed this week", "last_days", periods.last_days(AS_OF, 7)),
        ("bound in the last 30 days", "last_days", periods.last_days(AS_OF, 30)),
        ("premium last month", "last_month", periods.last_month(AS_OF)),
        ("biggest deal last quarter", "last_quarter", periods.last_quarter(AS_OF)),
        ("largest policy in Q2", "quarter", periods.quarter(AS_OF, 2)),
        ("Direct business in Q3 2025", "quarter", periods.quarter(AS_OF, 3, 2025)),
        ("how much did we write in September", "month", periods.month(AS_OF, 9)),
        ("premium in Sep 2025", "month", periods.month(AS_OF, 9, 2025)),
        ("policies bound in 2025", "year", periods.year(AS_OF, 2025)),
        ("premium last year", "year", periods.year(AS_OF, 2025)),
        ("what's up for renewal before year end", "rest_of_year", periods.rest_of_year(AS_OF)),
        ("renewals for the rest of this quarter", "rest_of_quarter", periods.rest_of_quarter(AS_OF)),
        ("renewals for the rest of this month", "rest_of_month", periods.rest_of_month(AS_OF)),
        ("premium all time", "all_time", periods.all_time(AS_OF)),
    ],
)
def test_period_phrases(q, key, expected):
    e = ex(q)
    assert e.period == expected
    assert e.period_key == key
    assert e.forecast is False and e.out_of_range is None


def test_no_period_named_leaves_period_empty():
    e = ex("what renewals are coming up")
    assert e.period is None and e.period_key is None


# --- filters, groups, top N ----------------------------------------------------


def test_broker_full_name_is_filter_and_removed_from_text():
    e = ex("how much has Meridian Re Brokers sent us")
    assert e.filters == {"broker": "Meridian Re Brokers"}
    assert "meridian" not in e.text


def test_direct_is_broker():
    assert ex("show me Direct business in Q3 2025").filters == {"broker": "Direct"}


def test_underwriter_by_surname():
    assert ex("how much has Gupta bound this year").filters == {"underwriter": "A. Gupta"}


def test_country():
    assert ex("premium in Brazil").filters == {"country": "Brazil"}


def test_united_states_is_region_not_also_country():
    assert ex("premium in the united states").filters == {"region": "US"}


def test_two_values_for_one_field_sets_neither():
    e = ex("premium in LATAM and APAC")
    assert "region" not in e.filters
    assert sorted(e.conflicts["region"]) == ["APAC", "LATAM"]


def test_client_name_beats_line_of_business_words():
    assert ex("premium for Northern Energy").filters == {"client_name": "Northern Energy"}


def test_comparison_phrases_removed():
    e = ex("premium yoy")
    assert e.compare_last_year is True
    assert "yoy" not in e.text


@pytest.mark.parametrize(
    "q, group_by, top_n",
    [
        ("biggest clients this year?", "client_name", 10),
        ("top brokers this year", "broker", 10),
        ("who's sending us the most business", "broker", None),
        ("top 5 clients", "client_name", 5),
        ("premium by region this year", "region", None),
        ("premium per line of business", "line_of_business", None),
        ("biggest deal last quarter", None, 1),
        ("largest policy in Q2", None, 1),
    ],
)
def test_groups_and_top_n(q, group_by, top_n):
    e = ex(q)
    assert e.group_by == group_by
    assert e.top_n == top_n


def test_text_is_lowercased_question():
    assert ex("What's GWP YTD").text == "what's gwp ytd"


def test_may_is_only_a_month_with_context():
    assert ex("may I see premium").period is None
    assert ex("premium in May").period == periods.month(AS_OF, 5)


# --- fix round 1: no silent periods or filters from unrecognised wordings --------


@pytest.mark.parametrize(
    "q",
    [
        "how's premium compared with last year",
        "how do we compare to last year",
        "premium vs 2025",
        "premium against last year",
        "premium relative to last year",
        "premium versus LY",
    ],
)
def test_comparison_wordings_compare_not_full_year(q):
    e = ex(q)
    assert e.compare_last_year is True
    assert e.period is None
    assert e.conflicts == {} and e.unparsed_period is None
    assert "last year" not in e.text and "2025" not in e.text


def test_comparison_with_other_year_is_period_conflict():
    e = ex("premium this year vs 2024")
    assert e.compare_last_year is False
    assert e.period is None
    assert "period" in e.conflicts


@pytest.mark.parametrize(
    "q, phrase",
    [
        ("premium in H1 2026", "h1 2026"),
        ("first half premium", "first half"),
        ("how much did we write in the last 6 months", "last 6 months"),
        ("renewals in the next 6 months", "next 6 months"),
        ("premium over the past 2 years", "past 2 years"),
    ],
)
def test_unsupported_period_is_unparsed(q, phrase):
    e = ex(q)
    assert e.period is None
    assert e.unparsed_period == phrase


def test_leftover_time_word_is_unparsed():
    e = ex("premium a year ago")
    assert e.period is None
    assert e.unparsed_period is not None and "year" in e.unparsed_period


@pytest.mark.parametrize(
    "q, expected",
    [
        ("premium past 2 weeks", periods.last_days(AS_OF, 14)),
        ("premium in the last two weeks", periods.last_days(AS_OF, 14)),
        ("bound in the past 10 days", periods.last_days(AS_OF, 10)),
    ],
)
def test_last_n_weeks_is_last_days(q, expected):
    e = ex(q)
    assert e.period == expected and e.period_key == "last_days"
    assert e.unparsed_period is None


@pytest.mark.parametrize(
    "q, expected",
    [
        ("what renews next week", periods.next_days(AS_OF, 7)),
        ("renewals in the next 3 weeks", periods.next_days(AS_OF, 21)),
    ],
)
def test_next_week_is_next_days(q, expected):
    e = ex(q)
    assert e.period == expected and e.period_key == "next_days"
    assert e.forecast is False and e.unparsed_period is None


@pytest.mark.parametrize("q", ["direct written premium this year", "how much direct premium written in Q3"])
def test_direct_written_premium_is_not_broker_direct(q):
    assert "broker" not in ex(q).filters


@pytest.mark.parametrize("word, n", [("Cerrado", 6), ("Valle", 6), ("pioneer", 5), ("Bluebonnet", 3)])
def test_single_word_client_reference_is_candidates(word, n):
    e = ex(f"how much have we done with {word}")
    assert e.filters == {}
    assert len(e.client_candidates) == n


def test_by_month_grouping_is_not_unparsed():
    e = ex("premium by month this year")
    assert e.group_by == "month" and e.unparsed_period is None


@pytest.mark.parametrize("q", ["PREMIUM IN THE US", "WHO'S SENDING US THE MOST BUSINESS"])
def test_all_caps_us_is_region_conflict_not_dropped(q):
    e = ex(q)
    assert "region" not in e.filters
    assert e.conflicts["region"] == ["US"]


def test_mixed_case_us_unchanged():
    e = ex("how much US premium")
    assert e.filters == {"region": "US"} and e.conflicts == {}


def test_eval_cases_extract_cleanly():
    from ask.eval_cases import CASES

    for case in CASES:
        e = ex(case.question)
        if case.expect == "clarify":
            assert e.client_candidates, case.question
        else:
            assert e.client_candidates == [], case.question
            assert e.conflicts == {}, case.question
            assert e.unparsed_period is None, case.question
