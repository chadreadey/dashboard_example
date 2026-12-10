import pandas as pd
import pytest

import metrics as m
from ask import periods
from ask.eval_cases import CASES
from ask.queries import Unanswerable, check_plan_filters
from ask.reader import Clarify, Decline, Read, Unknown, read
from ask.spec import QuerySpec
from ask.vocab import Vocab

AS_OF = m.as_of_date()
VOCAB = Vocab.from_df(m.clean())


def r(question, previous=None):
    return read(question, VOCAB, AS_OF, previous)


# --- the evaluation set ------------------------------------------------------------

_KINDS = {"decline": Decline, "clarify": Clarify, "unknown": Unknown}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.question)
def test_eval_case(case):
    previous = None
    if case.previous is not None:
        prev = r(case.previous)
        assert isinstance(prev, Read), prev
        previous = prev.spec
    result = r(case.question, previous)

    if isinstance(case.expect, str):
        assert isinstance(result, _KINDS[case.expect]), result
        return

    assert isinstance(result, Read), result
    spec, expect = result.spec, case.expect
    assert spec.metric == expect["metric"]
    assert spec.filters == expect.get("filters", {})
    if "start" in expect or "end" in expect:
        effective = spec.period or periods.default_for(spec.metric, AS_OF)
        if expect.get("start") is None:
            assert effective is None
        else:
            assert effective.start == pd.Timestamp(expect["start"])
            assert effective.end == pd.Timestamp(expect["end"])
    for key in ("group_by", "top_n", "compare_last_year"):
        if key in expect:
            assert getattr(spec, key) == expect[key], key
    assert result.followup == (previous is not None)


# --- the brief's tests -------------------------------------------------------------


def test_plan_with_region_declines():
    result = r("are we on plan in LATAM")
    assert isinstance(result, Decline)
    with pytest.raises(Unanswerable) as err:
        check_plan_filters({"region": "LATAM"})
    assert result.message == str(err.value)


def test_why_suggests_facts():
    result = r("why is energy so far behind?")
    assert isinstance(result, Decline)
    assert result.message == "I can show the numbers, not the reasons behind them."
    assert "Energy" in result.suggestions[0]
    assert len(result.suggestions) == 3


def test_why_without_line_has_no_suggestions():
    result = r("why are we behind?")
    assert isinstance(result, Decline)
    assert result.suggestions == []


def test_followup_without_previous_is_unknown():
    assert isinstance(r("ok and just APAC"), Unknown)


def test_followup_replaces_region():
    previous = QuerySpec("premium", filters={"region": "LATAM"})
    result = r("ok and just APAC", previous)
    assert isinstance(result, Read)
    assert result.followup
    assert result.spec.filters == {"region": "APAC"}
    assert previous.filters == {"region": "LATAM"}  # previous is copied, not mutated


# --- decline messages, verbatim ----------------------------------------------------


@pytest.mark.parametrize(
    "question, message",
    [
        ("loss ratio?", "I can't answer that: claims are in a different system, so loss ratio isn't in this data."),
        (
            "what are our losses",
            "I can't answer that: claims are in a different system, so loss ratio isn't in this data.",
        ),
        (
            "what's our margin on energy",
            "I can't answer that: this data has premium and Arbol's fee, not costs or profit.",
        ),
        ("what will we bind next month", "I can't answer that: I only report what has already happened."),
        ("how much premium in 2023", "The data starts in January 2024."),
    ],
)
def test_decline_messages(question, message):
    result = r(question)
    assert isinstance(result, Decline)
    assert result.message == message
    assert result.suggestions == []


def test_intent_words_match_whole_words_only():
    # "net" inside "internet" must not make this a revenue question
    result = r("how much internet premium this year")
    assert not (isinstance(result, Read) and result.spec.metric == "revenue")


# --- controller rulings ------------------------------------------------------------


def test_client_candidates_clarify_with_field():
    result = r("how much have we done with Gulf Coast?")
    assert isinstance(result, Clarify)
    assert result.message == "Which client did you mean?"
    assert result.options == ["Gulf Coast Energy Trading", "Gulf Coast Power"]
    assert result.field == "client_name"


def test_conflict_clarifies_with_field():
    result = r("premium in EMEA and APAC")
    assert isinstance(result, Clarify)
    assert result.message == "Which region did you mean?"
    assert result.options == ["APAC", "EMEA"]
    assert result.field == "region"


def test_period_conflict_clarifies():
    result = r("premium this year vs 2024")
    assert isinstance(result, Clarify)
    assert result.message == "Which time period did you mean?"
    assert result.field == "period"
    assert len(result.options) == 2


def test_unparsed_period_clarifies():
    result = r("premium last 6 months")
    assert isinstance(result, Clarify)
    assert result.message == (
        "I can't read that time period — try 'this year', 'last quarter', 'Q3 2025' or 'last 30 days'."
    )
    assert result.options == []
    assert result.field == "period"


@pytest.mark.parametrize(
    "question, build",
    [
        ("renewals due this quarter", periods.rest_of_quarter),
        ("renewals due this month", periods.rest_of_month),
        ("renewals due this year", periods.rest_of_year),
    ],
)
def test_renewals_look_forward(question, build):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.metric == "renewals_due"
    assert result.spec.period == build(AS_OF)


def test_followup_renewals_period_looks_forward():
    result = r("same thing but just this quarter", QuerySpec("renewals_due"))
    assert isinstance(result, Read)
    assert result.spec.period == periods.rest_of_quarter(AS_OF)


def test_followup_plan_with_region_declines():
    previous = QuerySpec("plan_vs_actual")
    result = r("ok and just APAC", previous)
    assert isinstance(result, Decline)
    with pytest.raises(Unanswerable) as err:
        check_plan_filters({"region": "APAC"})
    assert result.message == str(err.value)


def test_followup_keeps_grouping_and_previous_period():
    previous = QuerySpec("premium", period=periods.last_quarter(AS_OF), group_by="broker", top_n=10)
    result = r("ok and just APAC", previous)
    assert isinstance(result, Read)
    assert result.spec.period == periods.last_quarter(AS_OF)
    assert (result.spec.group_by, result.spec.top_n) == ("broker", 10)


def test_followup_forecast_still_declines():
    result = r("same thing next month", QuerySpec("premium"))
    assert isinstance(result, Decline)


# --- coordinator rulings on the first review ---------------------------------------

NET_PREMIUM = "Net premium isn't in this data. Did you mean written premium or Arbol's revenue?"


@pytest.mark.parametrize("question", ["net premium by broker", "what's our net premium this year"])
def test_net_premium_clarifies(question):
    result = r(question)
    assert isinstance(result, Clarify)
    assert result.message == NET_PREMIUM
    assert result.options == ["premium", "revenue"]
    assert result.field == "metric"


def test_net_revenue_is_revenue():
    result = r("what's our net revenue this year")
    assert isinstance(result, Read)
    assert result.spec.metric == "revenue"


def test_bare_net_is_not_revenue():
    result = r("how much net this year")
    assert not (isinstance(result, Read) and result.spec.metric == "revenue")


def test_continuation_with_plan_intent_keeps_region_and_declines():
    previous = r("how much LATAM have we done").spec
    result = r("and vs plan?", previous)
    assert isinstance(result, Decline)
    with pytest.raises(Unanswerable) as err:
        check_plan_filters({"region": "LATAM"})
    assert result.message == str(err.value)


def test_continuation_with_intent_keeps_filters_and_period():
    previous = QuerySpec("premium", period=periods.last_quarter(AS_OF), filters={"region": "APAC"}, group_by="broker")
    result = r("what about the bind rate", previous)
    assert isinstance(result, Read)
    assert result.followup
    assert result.spec.metric == "bind_rate"
    assert result.spec.filters == {"region": "APAC"}
    assert result.spec.period == periods.last_quarter(AS_OF)
    assert result.spec.group_by is None  # the new intent sets grouping


def test_continuation_with_intent_takes_its_own_period_and_filter():
    previous = QuerySpec("premium", period=periods.last_quarter(AS_OF), filters={"region": "APAC"})
    result = r("and the bind rate in EMEA this year", previous)
    assert isinstance(result, Read)
    assert result.spec.metric == "bind_rate"
    assert result.spec.filters == {"region": "EMEA"}
    assert result.spec.period == periods.ytd(AS_OF)


def test_intent_without_continuation_starts_fresh():
    previous = QuerySpec("premium", filters={"region": "APAC"})
    result = r("what's our bind rate this year", previous)
    assert isinstance(result, Read)
    assert not result.followup
    assert result.spec.filters == {}


@pytest.mark.parametrize("question", ["and why is energy so far behind?", "so why are we behind"])
def test_why_anywhere_declines(question):
    result = r(question)
    assert isinstance(result, Decline)
    assert result.message == "I can show the numbers, not the reasons behind them."
