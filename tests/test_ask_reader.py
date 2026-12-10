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
    result = r("ok and just APAC")
    assert isinstance(result, Unknown)
    assert result.reason == "no_intent"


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


# --- fix round 1: questions that must not become a Read with the wrong metric or filter ---


@pytest.mark.parametrize(
    "question",
    [
        "how many quotes did we send",
        "how many clients do we have",
        "how many brokers sent us business",
        "how many did we do with brokers",
    ],
)
def test_how_many_of_something_else_is_unknown(question):
    result = r(question)
    assert isinstance(result, Unknown)
    # "quotes" is the quote shape (checked first); the rest count things the metrics don't
    assert result.reason == ("quote" if "quotes" in question else "count_other")


@pytest.mark.parametrize(
    "question, metric",
    [
        ("how many policies did we bind this year", "policies_bound"),
        ("how many deals have we bound this year", "policies_bound"),
        ("how many open quotes are there", "pipeline"),
        ("how many renewals are coming up", "renewals_due"),
    ],
)
def test_how_many_of_a_counted_thing_reads(question, metric):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.metric == metric


@pytest.mark.parametrize(
    "question",
    [
        "which policies did we lose",
        "how much premium did we lose to competitors",
        "which brokers have we lost",
        "are we losing business in Energy",
    ],
)
def test_lost_business_is_unknown(question):
    result = r(question)
    assert isinstance(result, Unknown)
    assert result.reason == "lost"


@pytest.mark.parametrize(
    "question",
    [
        "premium per policy",
        "what's our average premium",
        "median deal size this year",
        "what share of premium is Energy",
        "what percentage of GWP is renewal business",
        "revenue to premium ratio",
    ],
)
def test_averages_and_ratios_are_unknown(question):
    result = r(question)
    assert isinstance(result, Unknown)
    assert result.reason == "average"


def test_per_group_is_still_a_breakdown():
    result = r("premium per region this year")
    assert isinstance(result, Read)
    assert result.spec.group_by == "region"


def test_bind_rate_may_be_a_percentage():
    result = r("what percentage is our bind rate this year")
    assert isinstance(result, Read)
    assert result.spec.metric == "bind_rate"


@pytest.mark.parametrize(
    "question, options",
    [
        ("revenue of renewals due this quarter", ["renewals_due", "revenue"]),
        ("revenue in pipeline", ["pipeline", "revenue"]),
        ("premium in pipeline", ["pipeline", "premium"]),
    ],
)
def test_two_metrics_clarify(question, options):
    result = r(question)
    assert isinstance(result, Clarify)
    assert result.message == "Which did you mean?"
    assert result.options == options
    assert result.field == "metric"


@pytest.mark.parametrize(
    "question, metric",
    [
        ("how much revenue this year", "revenue"),  # "how much" is not a second metric
        ("revenue by clients", "revenue"),
        ("what's our actual revenue, not the gross number", "revenue"),  # "gross" belongs to "not the gross"
    ],
)
def test_generic_words_do_not_make_a_second_metric(question, metric):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.metric == metric


NEGATION = "I can't leave a group out yet. Ask about the group you want, or the total."


@pytest.mark.parametrize(
    "question",
    [
        "premium excluding Energy",
        "premium outside LATAM",
        "premium not in Energy",
        "premium other than Direct",
        "revenue without Catastrophe this year",
        "premium for everything except APAC",
    ],
)
def test_negation_declines(question):
    result = r(question)
    assert isinstance(result, Decline)
    assert result.message == NEGATION
    assert result.suggestions == []


@pytest.mark.parametrize(
    "question", ["commission paid to brokers", "what commissions did we pay", "brokerage fee by broker"]
)
def test_commission_declines(question):
    result = r(question)
    assert isinstance(result, Decline)
    assert result.message == "Commission isn't in this data."


@pytest.mark.parametrize(
    "question", ["how much did we quote this year", "what was quoted last quarter", "quotes by broker"]
)
def test_quotes_without_pipeline_wording_are_unknown(question):
    result = r(question)
    assert isinstance(result, Unknown)
    assert result.reason == "quote"


@pytest.mark.parametrize(
    "question, build",
    [
        ("renewals in Q4", periods.rest_of_quarter),
        ("renewals due in October", periods.rest_of_month),
        ("renewals in 2026", periods.rest_of_year),
    ],
)
def test_renewals_in_current_named_period_look_forward(question, build):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.metric == "renewals_due"
    assert result.spec.period == build(AS_OF)


# --- list words defer to renewals and pipeline, like "how many" ---------------------


@pytest.mark.parametrize(
    "question, metric",
    [
        ("which policies are up for renewal", "renewals_due"),
        ("list renewals", "renewals_due"),
        ("list open quotes", "pipeline"),
        ("which policies did we bind last month", "list_policies"),
    ],
)
def test_list_words_defer_to_renewals_and_pipeline(question, metric):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.metric == metric


# --- "which <field> ... most" ranks; never a total --------------------------------


@pytest.mark.parametrize(
    "question, metric, group_by",
    [
        ("which broker has the most business", "premium", "broker"),
        ("which client is the biggest this year", "premium", "client_name"),
        ("which underwriter wrote the most", "premium", "underwriter"),
        ("which region wrote the most premium", "premium", "region"),
        ("which line of business is the biggest", "premium", "line_of_business"),
        ("what country has the highest premium", "premium", "country"),
        ("which broker earns us the most revenue", "revenue", "broker"),
    ],
)
def test_which_field_with_ranking_word_ranks(question, metric, group_by):
    result = r(question)
    assert isinstance(result, Read), result
    assert (result.spec.metric, result.spec.group_by, result.spec.top_n) == (metric, group_by, 1)


def test_which_client_biggest_this_year_keeps_period():
    result = r("which client is the biggest this year")
    assert result.spec.period == periods.ytd(AS_OF)


@pytest.mark.parametrize(
    "question, reason",
    [
        ("which broker handles Tidewater", "lookup"),
        ("which region is Energy in", "lookup"),
        ("which broker sent the most deals", "rank_other"),  # a count, not premium: not guessed
        ("which client had the biggest deal", "rank_other"),  # a policy list, not a ranking of clients
        ("which region has the most open quotes", "rank_other"),  # rankings sort by premium; "most quotes" counts
    ],
)
def test_which_field_without_a_ranking_it_can_answer_is_unknown(question, reason):
    result = r(question)
    assert isinstance(result, Unknown)
    assert result.reason == reason


@pytest.mark.parametrize(
    "question, group_by",
    [("which brokers send us the most", "broker"), ("which clients are the biggest", "client_name")],
)
def test_plural_which_field_still_groups(question, group_by):
    result = r(question)
    assert isinstance(result, Read)
    assert result.spec.group_by == group_by


# --- "renewal(s)" with a revenue or premium intent is a filter, not renewals due -----


@pytest.mark.parametrize(
    "question, metric",
    [
        ("revenue from renewals", "revenue"),
        ("renewal revenue", "revenue"),
        ("premium from renewals this year", "premium"),
        ("how much revenue did renewals bring in this year", "revenue"),
    ],
)
def test_renewal_with_revenue_or_premium_is_a_business_type_filter(question, metric):
    result = r(question)
    assert isinstance(result, Read), result
    assert result.spec.metric == metric
    assert result.spec.filters == {"business_type": "renewal"}


@pytest.mark.parametrize(
    "question",
    ["renewals due this quarter", "what's up for renewal before year end"],
)
def test_forward_renewal_wording_stays_renewals_due(question):
    result = r(question)
    assert isinstance(result, Read), result
    assert result.spec.metric == "renewals_due"
    assert "business_type" not in result.spec.filters


def test_forward_renewal_wording_with_premium_is_never_a_filter():
    # premium + "expiring": the renewals_due reading is still possible, so it asks (as before)
    result = r("premium of renewals expiring this quarter")
    assert isinstance(result, Clarify) and result.field == "metric"
    assert "renewals_due" in result.options


def test_renewal_revenue_is_the_renewal_number():
    from ask.queries import run

    df = m.clean()
    total = run(r("what's Arbol revenue YTD").spec, df, AS_OF)
    renewal = run(r("renewal revenue").spec, df, AS_OF)
    assert renewal.value < total.value
    assert renewal.filters_text == "new/renewal business = renewal"


def test_renewals_period_options_show_the_dates_used():
    result = r("renewals due in Q4 and Q3")
    assert isinstance(result, Clarify) and result.field == "period"
    q4 = next(o for o in result.options if o.startswith("Q4"))
    assert "Oct 12" in q4 and "Dec 31" in q4
    assert "Oct 11" not in q4


# --- new and renewal business named together: both, never one -----------------------


@pytest.mark.parametrize(
    "question, metric",
    [
        ("new and renewal revenue", "revenue"),
        ("renewal and new revenue", "revenue"),
        ("renewal revenue vs new revenue", "revenue"),
        ("premium from new and renewal", "premium"),
        ("revenue from renewals and new business", "revenue"),
        ("new and renewal business this year", "premium"),
    ],
)
def test_new_and_renewal_together_group_by_business_type(question, metric):
    result = r(question)
    assert isinstance(result, Read), result
    assert result.spec.metric == metric
    assert "business_type" not in result.spec.filters
    assert result.spec.group_by == "business_type"


def test_new_and_renewal_with_another_breakdown_asks():
    result = r("new and renewal revenue by region")
    assert isinstance(result, Clarify), result
    assert result.message == "New business, renewal business, or both?"
    assert result.options == ["new", "renewal", "both"]
    assert result.field == "business_type"


@pytest.mark.parametrize("question", ["renewal premium", "how much renewal premium this year"])
def test_renewal_premium_is_premium_for_renewal_business(question):
    result = r(question)
    assert isinstance(result, Read), result
    assert result.spec.metric == "premium"
    assert result.spec.filters == {"business_type": "renewal"}
