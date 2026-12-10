from dataclasses import replace

import pytest

from ask import periods
import ask.engine
from ask.engine import GENERIC_DECLINE, REASON_DECLINES, Session, confirm, respond
from ask.queries import Unanswerable, check_plan_filters
from ask.reader import Unknown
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
    # no rule matched ("no_intent"): the model may guess, the user confirms
    s = session("premium")
    resp = respond("tell me about LATAM", s)
    assert s.calls == ["tell me about LATAM"]
    assert resp.kind == "confirm"
    assert resp.answer is None
    assert resp.spec.metric == "premium"
    assert resp.message.startswith("I read this as: ") and resp.message.endswith(". Is that right?")
    assert s.previous is None


def test_confirm_runs_the_spec():
    s = session("premium")
    resp = respond("tell me about LATAM", s)
    done = confirm(resp.spec, s)
    assert done.kind == "answer"
    assert done.answer is not None
    assert s.previous is resp.spec


def test_llm_down_unreadable_question_declines():
    resp = respond("tell me about LATAM", session(None))
    assert resp.kind == "decline"
    assert resp.message == GENERIC_DECLINE
    assert resp.spec is None


def test_model_says_unsupported_declines():
    resp = respond("tell me about LATAM", session("unsupported"))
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
    resp = respond("show me Energy this quarter", s)
    assert resp.kind == "confirm"
    assert resp.spec.period == periods.rest_of_quarter(s.as_of)
    assert resp.spec.period.label in resp.message


def test_model_guess_of_plan_with_region_declines():
    resp = respond("LATAM this quarter", session("plan_vs_actual"))
    assert resp.kind == "decline"
    with pytest.raises(Unanswerable) as err:
        check_plan_filters({"region": "LATAM"})
    assert resp.message == str(err.value)


def test_confirm_message_describes_the_whole_spec():
    s = session("premium")
    resp = respond("LATAM this quarter", s)
    assert resp.kind == "confirm"
    assert resp.spec.filters == {"region": "LATAM"}
    assert resp.spec.period.label in resp.message
    assert "Region: LATAM" in resp.message
    assert resp.message.startswith("I read this as: Total GWP, ")


def test_confirm_message_names_grouping_top_n_and_comparison_in_words():
    resp = respond("Energy in LATAM this quarter by broker top 5 vs last year", session("premium"))
    assert resp.kind == "confirm"
    assert "Line of business: Energy" in resp.message
    assert "by broker" in resp.message
    assert "top 5" in resp.message
    assert "vs last year" in resp.message


def test_confirm_message_spells_out_the_default_period_and_aggregate():
    resp = respond("tell me about LATAM", session("policies_bound"))
    assert resp.kind == "confirm"
    assert resp.message.startswith("I read this as: Number of policies bound, ")
    assert periods.ytd(_BASE.as_of).label in resp.message


def test_confirm_message_uses_plain_field_names():
    resp = respond("APAC by client", session("premium"))
    assert resp.kind == "confirm"
    assert "client_name" not in resp.message
    assert "by client" in resp.message


def test_unsafe_extraction_never_offers_a_confirm(monkeypatch):
    # The reader asks about these before "no_intent"; if one slipped through, no guess is offered.
    real_read = ask.engine.read

    def read_with_conflict(question, vocab, as_of, previous=None):
        e = real_read("which broker handles latam and apac", vocab, as_of).extracted
        assert e.conflicts
        return Unknown(e, "no_intent")

    monkeypatch.setattr(ask.engine, "read", read_with_conflict)
    s = session("premium")
    resp = respond("anything", s)
    assert resp.kind == "decline"
    assert resp.message == GENERIC_DECLINE
    assert s.calls == []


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


# --- fix round 1: shapes no metric answers decline with a reason, never a guessed total ----


@pytest.mark.parametrize(
    "question, reason",
    [
        ("what's our average premium in LATAM this quarter", "average"),
        ("how much premium did we lose in APAC last quarter", "lost"),
        ("which broker handles LATAM", "lookup"),
        ("how many clients do we have", "count_other"),
        ("how much did we quote this year", "quote"),
        ("which broker sent the most deals", "rank_other"),
    ],
)
def test_named_reasons_decline_without_asking_the_model(question, reason):
    s = session("premium")
    resp = respond(question, s)
    assert resp.kind == "decline"
    assert resp.message == REASON_DECLINES[reason]
    assert resp.spec is None
    assert s.calls == []


def test_reason_messages_are_the_ruled_wording():
    assert REASON_DECLINES["average"] == (
        "I can give totals, counts and rankings, but not averages, ratios or shares yet."
    )
    assert REASON_DECLINES["lost"] == "Lost business isn't tracked in this data."
    assert REASON_DECLINES["lookup"] == (
        "I can rank brokers, clients or regions, but not look up who handles a particular account. "
        'Try "top brokers in LATAM".'
    )
    assert REASON_DECLINES["count_other"] == (
        'I can count policies bound, not clients or brokers. Try "how many policies did we bind this year" '
        'or "top clients this year".'
    )
    assert REASON_DECLINES["quote"] == (
        'I can show open quotes (pipeline) or the bind rate. Try "what\'s in pipeline" or "bind rate this year".'
    )


def test_guess_that_cannot_be_answered_is_never_offered():
    # renewals look forward; March is past, so the dry run declines before any confirm
    resp = respond("EMEA in March", session("renewals_due"))
    assert resp.kind == "decline"
    assert resp.message.startswith("Renewals look forward from Oct 11, 2026.")
    assert resp.spec is None
