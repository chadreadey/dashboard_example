"""The final review's adversarial questions: each was answered with a wrong number before.

A miss must be a decline, a clarifying question, or a model guess the user confirms;
never an answer.
"""

from dataclasses import replace

import pytest

import metrics as m
from ask.engine import Session, respond
from ask.eval_cases import ADVERSARIAL, CASES
from ask.queries import QuerySpec, Unanswerable, check_spec, run
from ask.reader import Clarify, Decline, Read, Unknown, read
from ask.vocab import Vocab, extract

AS_OF = m.as_of_date()
DF = m.clean()
VOCAB = Vocab.from_df(DF)
_BASE = Session.load()

LEAVE_OUT = "I can't leave a group out yet. Ask about the group you want, or the total."
PAST_PIPELINE = "Pipeline is a snapshot of quotes open as of Oct 11, 2026; I can't show past pipeline."
NO_COMPARE = "I can compare a single total with last year, not a breakdown or list."
_KINDS = {"decline": Decline, "clarify": Clarify, "unknown": Unknown}


def ex(q):
    return extract(q, VOCAB, AS_OF)


def r(question, previous=None):
    prev = None
    if previous is not None:
        first = read(previous, VOCAB, AS_OF)
        assert isinstance(first, Read), first
        prev = first.spec
    return read(question, VOCAB, AS_OF, prev)


def ask(question, previous=None):
    """respond() with the model fallback off, after `previous` was answered."""
    s = replace(_BASE, previous=None, classify=lambda q: None)
    if previous is not None:
        assert respond(previous, s).kind == "answer"
    return respond(question, s)


# --- every adversarial question, through the reader and through the engine ----------


@pytest.mark.parametrize("case", ADVERSARIAL, ids=lambda c: f"{c.previous} -> {c.question}")
def test_adversarial_reader(case):
    result = r(case.question, case.previous)
    assert isinstance(result, _KINDS[case.expect]), result


@pytest.mark.parametrize("case", ADVERSARIAL, ids=lambda c: f"{c.previous} -> {c.question}")
def test_adversarial_engine_never_answers(case):
    resp = ask(case.question, case.previous)
    assert resp.kind in ("decline", "clarify"), resp.message
    assert resp.answer is None


# --- 1. negated filters ---------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "non-Energy GWP",
        "GWP everything but Energy",
        "GWP for all lines but Energy",
        "GWP less Energy",
        "GWP minus Energy",
        "GWP ex Energy",
        "GWP excl. Energy",
        "GWP not including Energy",
        "GWP that isn't Energy",
        "how much is not Energy",
        "GWP not from Direct",
        "GWP with no Energy",
    ],
)
def test_negated_filter_declines(question):
    assert ex(question).negated
    resp = ask(question)
    assert resp.kind == "decline" and resp.message == LEAVE_OUT


def test_negated_filter_in_a_followup_declines():
    resp = ask("and not Energy", previous="GWP in LATAM")
    assert resp.kind == "decline" and resp.message == LEAVE_OUT


@pytest.mark.parametrize(
    "question",
    [
        "how much Energy premium is not yet bound",
        "what's not yet bound in Energy",
        "what's our actual revenue, not the gross number, for Energy",
        "Energy GWP this year",
    ],
)
def test_negator_not_before_a_filter_is_not_negation(question):
    assert not ex(question).negated


# --- 2. unknown places and names ---------------------------------------------------------


@pytest.mark.parametrize(
    "question, terms",
    [
        ("premium in New York", ["New York"]),
        ("GWP this year in new york", ["new york"]),
        ("GWP in NYC", ["NYC"]),
        ("premium in Texas", ["Texas"]),
        ("premium in the UK", ["UK"]),
        ("premium in Britain", ["Britain"]),
        ("premium in America", ["America"]),
        ("GWP from Aon", ["Aon"]),
        ("GWP for Lloyds", ["Lloyds"]),
        ("how much did Smith underwrite", ["Smith"]),
        ("GWP for Acme Corp", ["Acme Corp"]),
        ("premium for Marine", ["Marine"]),
        ("GWP in Ohio and Texas", ["Ohio", "Texas"]),
        ("which broker wrote the most in Energy vs Marine", ["Marine"]),
        ("GWP Energy vs Marine", ["Marine"]),
        ("top 5 brokers in Energy and Marine", ["Marine"]),
    ],
)
def test_unknown_terms_are_named_back(question, terms):
    assert ex(question).unknown_terms == terms
    resp = ask(question)
    assert resp.kind == "decline"
    assert resp.message.startswith(f"I can't filter by {' or '.join(terms)}.")


def test_unknown_place_says_what_places_the_data_has():
    msg = ask("premium in New York").message
    assert msg.startswith("I can't filter by New York. The data has region (APAC, EMEA, LATAM, US) and country (")
    assert "United Kingdom" in msg and msg.endswith("but not states or cities.")


def test_unknown_line_or_name_says_what_the_data_has():
    msg = ask("premium for Marine").message
    assert "Agriculture, Catastrophe, Construction, Energy, Hospitality & Events, Renewables" in msg
    assert "broker" in msg and "client" in msg


def test_unknown_underwriter_lists_the_underwriters():
    msg = ask("how much did Smith underwrite").message
    assert "A. Gupta" in msg and "S. Tanaka" in msg


def test_lowercase_us_after_in_the_is_the_us_region():
    e = ex("premium in the us")
    assert e.filters == {"region": "US"} and e.unknown_terms == []
    result = r("premium in the us")
    assert isinstance(result, Read) and result.spec.filters == {"region": "US"}


def test_lowercase_us_elsewhere_is_still_not_a_region():
    e = ex("who's sending us the most business")
    assert e.filters == {} and e.unknown_terms == []


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.question)
def test_eval_cases_have_no_unknown_terms_or_negation(case):
    if case.expect == "decline":
        return
    e = ex(case.question)
    assert e.unknown_terms == [], e.unknown_terms
    assert not e.negated


@pytest.mark.parametrize(
    "question",
    [
        "Show me GWP for Energy this year",
        "What's GWP YTD?",
        "How much LATAM have we done",
        "GWP for all lines this year",
        "premium for each region",
        "Top 5 clients in APAC",
        "GWP in new and renewal business",
        "Bind Rate This Year",
        "Please show the pipeline for Energy",
        "Can I see GWP in total",
        "GWP from Meridian Re Brokers in EMEA",
        "how much did A. Gupta underwrite this year",
        "premium in United Kingdom",
        "premium in the United States",
    ],
)
def test_ordinary_wording_has_no_unknown_terms(question):
    assert ex(question).unknown_terms == []


# --- 3. a message that adds nothing doesn't re-answer -----------------------------------


def test_message_with_nothing_new_is_not_a_followup():
    result = r("what's the weather", previous="bind rate this year")
    assert isinstance(result, Unknown) and result.reason == "no_intent"


@pytest.mark.parametrize("question", ["New York?", "what about Texas", "how are we doing in Marine"])
def test_unknown_place_after_an_answer_declines(question):
    result = r(question, previous="GWP in LATAM")
    assert isinstance(result, Decline) and result.message.startswith("I can't filter by")


def test_followup_that_adds_a_filter_still_follows_up():
    result = r("what about EMEA", previous="GWP in LATAM")
    assert isinstance(result, Read) and result.followup and result.spec.filters == {"region": "EMEA"}


# --- 4. two breakdowns ----------------------------------------------------------------


@pytest.mark.parametrize(
    "question, options",
    [
        ("GWP by region and broker", ["region", "broker"]),
        ("GWP by region, broker", ["region", "broker"]),
        ("premium by month or quarter", ["month", "quarter"]),
        ("GWP by line of business and by country", ["line_of_business", "country"]),
    ],
)
def test_second_breakdown_asks_which(question, options):
    e = ex(question)
    assert e.group_by is None and e.conflicts["group_by"] == options
    result = r(question)
    assert isinstance(result, Clarify) and result.field == "group_by" and result.options == options


# --- 5-7. rules check_spec owns (reader, engine dry run and run all inherit them) ----------


@pytest.mark.parametrize("group_by", ["region", "quarter", "month", "broker"])
def test_plan_only_by_line_of_business(group_by):
    spec = QuerySpec("plan_vs_actual", group_by=group_by)
    with pytest.raises(Unanswerable, match="in total or by line of business"):
        check_spec(spec, AS_OF)
    with pytest.raises(Unanswerable):
        run(spec, DF, AS_OF)


def test_plan_by_line_of_business_still_runs():
    check_spec(QuerySpec("plan_vs_actual", group_by="line_of_business"), AS_OF)
    assert run(QuerySpec("plan_vs_actual", group_by="line_of_business"), DF, AS_OF).value > 0


def test_past_pipeline_declines_with_the_as_of_date():
    resp = ask("pipeline last year")
    assert resp.kind == "decline" and resp.message == PAST_PIPELINE
    resp = ask("and the pipeline", previous="GWP in LATAM last quarter")
    assert resp.kind == "decline" and resp.message == PAST_PIPELINE


def test_pipeline_this_year_still_answers():
    assert ask("pipeline this year").kind == "answer"
    assert ask("pipeline").kind == "answer"


@pytest.mark.parametrize(
    "question, previous",
    [
        ("top 5 clients this year vs last year", None),
        ("GWP by month vs last year", None),
        ("and vs last year", "top clients"),
        ("pipeline vs last year", None),
        ("renewals due vs last year", None),
        ("what closed last week vs last year", None),
    ],
)
def test_last_year_comparison_only_for_single_totals(question, previous):
    resp = ask(question, previous)
    assert resp.kind == "decline" and resp.message == NO_COMPARE


def test_model_guess_with_comparison_on_a_breakdown_is_not_offered():
    s = replace(_BASE, previous=None, classify=lambda q: "premium")
    resp = respond("tell me about LATAM by region vs last year", s)
    assert resp.kind == "decline" and resp.message == NO_COMPARE


def test_single_total_comparison_still_answers():
    resp = ask("GWP this year vs last year")
    assert resp.kind == "answer" and "vs the same period last year" in resp.message
