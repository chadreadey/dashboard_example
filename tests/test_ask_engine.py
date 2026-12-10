from dataclasses import replace

import pytest

from ask import periods
from ask.engine import GENERIC_DECLINE, Session, confirm, respond
from ask.queries import Unanswerable, check_plan_filters
from ask.spec import QuerySpec

_BASE = Session.load()


def session(guess=None):
    """A fresh session whose model fallback returns `guess` instead of calling the server."""
    calls = []

    def classify(question):
        calls.append(question)
        return guess

    s = replace(_BASE, previous=None, classify=classify)
    s.calls = calls
    return s


# --- the brief ----------------------------------------------------------------------


def test_exec_question_answers():
    resp = respond("how much LATAM have we done", session())
    assert resp.kind == "answer"
    assert resp.answer.value == pytest.approx(13_780_925, abs=1)
    assert resp.message == resp.answer.headline


def test_followup_uses_previous():
    s = session()
    first = respond("biggest clients this year?", s)
    assert first.kind == "answer"
    resp = respond("ok and just APAC", s)
    assert resp.kind == "answer"
    assert resp.spec.filters == {"region": "APAC"}
    assert s.previous is resp.spec


def test_unknown_goes_to_model_and_needs_confirmation():
    s = session("premium")
    resp = respond("what's our average premium", s)
    assert s.calls == ["what's our average premium"]
    assert resp.kind == "confirm"
    assert resp.answer is None
    assert resp.spec.metric == "premium"
    assert resp.message.startswith("I read this as: ") and resp.message.endswith(". Is that right?")
    assert s.previous is None


def test_confirm_runs_the_spec():
    s = session("premium")
    resp = respond("what's our average premium", s)
    done = confirm(resp.spec, s)
    assert done.kind == "answer"
    assert done.answer is not None
    assert s.previous is resp.spec


def test_llm_down_unreadable_question_declines():
    resp = respond("what's our average premium", session(None))
    assert resp.kind == "decline"
    assert resp.message == GENERIC_DECLINE
    assert resp.spec is None


def test_model_says_unsupported_declines():
    resp = respond("what's our average premium", session("unsupported"))
    assert resp.kind == "decline"
    assert resp.message == "I can't answer that from this data."


def test_decline_does_not_change_previous():
    s = session()
    first = respond("biggest clients this year?", s)
    resp = respond("loss ratio?", s)
    assert resp.kind == "decline"
    assert s.previous is first.spec


def test_blank_question():
    s = session("premium")
    resp = respond("   ", s)
    assert resp.kind == "decline"
    assert resp.message == "Type a question about premium, revenue, bind rate, pipeline, plan or renewals."
    assert s.calls == []


# --- controller rulings -------------------------------------------------------------


def test_clarify_carries_field_and_options():
    resp = respond("how much in latam and apac", session())
    assert resp.kind == "clarify"
    assert resp.field == "region"
    assert resp.options == ["LATAM", "APAC"]


def test_model_guess_of_renewals_looks_forward():
    s = session("renewals_due")
    resp = respond("how many clients do we have this quarter", s)
    assert resp.kind == "confirm"
    assert resp.spec.period == periods.rest_of_quarter(s.as_of)
    assert resp.spec.period.label in resp.message


def test_model_guess_of_plan_with_region_declines():
    resp = respond("how many clients do we have in LATAM this quarter", session("plan_vs_actual"))
    assert resp.kind == "decline"
    with pytest.raises(Unanswerable) as err:
        check_plan_filters({"region": "LATAM"})
    assert resp.message == str(err.value)


def test_confirm_message_describes_the_whole_spec():
    s = session("premium")
    resp = respond("what's our average premium in LATAM this quarter", s)
    assert resp.kind == "confirm"
    assert resp.spec.filters == {"region": "LATAM"}
    assert resp.spec.period.label in resp.message
    assert "Region: LATAM" in resp.message
    assert "GWP" in resp.message


def test_confirm_message_names_grouping_top_n_and_comparison_in_words():
    resp = respond("what's our average premium by broker top 5 vs last year", session("premium"))
    assert resp.kind == "confirm"
    assert "by broker" in resp.message
    assert "top 5" in resp.message
    assert "vs last year" in resp.message
    # no period named: the metric's default period is spelled out
    assert periods.ytd(_BASE.as_of).label in resp.message


def test_confirm_message_uses_plain_field_names():
    resp = respond("how many clients do we have in LATAM", session("premium"))
    assert resp.kind == "confirm"
    assert "client_name" not in resp.message
    assert "by client" in resp.message


def test_unsafe_extraction_never_offers_a_confirm():
    # "which broker ..." reaches Unknown before the reader asks about the two regions
    s = session("premium")
    resp = respond("which broker handles latam and apac", s)
    assert resp.kind == "decline"
    assert resp.message == GENERIC_DECLINE


def test_confirm_unanswerable_declines_and_keeps_previous():
    s = session()
    first = respond("biggest clients this year?", s)
    spec = QuerySpec("plan_vs_actual", period=periods.year(s.as_of, 2025))
    resp = confirm(spec, s)
    assert resp.kind == "decline"
    assert resp.message == "The plan only covers 2026."
    assert s.previous is first.spec


def test_read_path_unanswerable_declines_and_keeps_previous():
    s = session()
    first = respond("biggest clients this year?", s)
    resp = respond("bind rate by broker", s)
    assert resp.kind == "decline"
    assert resp.message == "Bind rate can only be broken down by quarter."
    assert s.previous is first.spec
