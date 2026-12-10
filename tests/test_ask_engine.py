from dataclasses import replace

import pandas as pd
import pytest

from ask import periods
import ask.engine
from ask.engine import (
    CHOICE_DECLINE,
    GENERIC_DECLINE,
    REASON_DECLINES,
    Session,
    choose,
    confirm,
    option_label,
    respond,
)
from ask.queries import Unanswerable, check_plan_filters
from ask.reader import Unknown
from ask.spec import METRICS, QuerySpec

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


def test_confirm_message_names_grouping_and_top_n_in_words():
    resp = respond("Energy in LATAM this quarter by broker top 5", session("premium"))
    assert resp.kind == "confirm"
    assert "Line of business: Energy" in resp.message
    assert "by broker" in resp.message
    assert "top 5" in resp.message


def test_confirm_never_offers_a_comparison_run_would_ignore():
    # a breakdown isn't compared with last year, so the guess is declined, not confirmed "vs last year"
    resp = respond("Energy in LATAM this quarter by broker top 5 vs last year", session("premium"))
    assert resp.kind == "decline"
    assert resp.message == "I can compare a single total with last year, not a breakdown or list."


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


# --- choose: resolving a clarifying question ---------------------------------------


def _clarified(question, field, s):
    resp = respond(question, s)
    assert resp.kind == "clarify" and resp.field == field, resp
    return resp


def test_choose_client_sets_that_exact_client():
    s = session()
    q = "how much have we done with Gulf Coast?"
    resp = _clarified(q, "client_name", s)
    assert "Gulf Coast Energy Trading" in resp.options
    done = choose(q, "client_name", "Gulf Coast Energy Trading", s)
    assert done.kind == "answer"
    assert done.spec.filters == {"client_name": "Gulf Coast Energy Trading"}
    assert done.spec.metric == "premium"
    assert s.previous is done.spec


def test_choose_region_conflict_sets_the_region():
    s = session()
    q = "premium in LATAM and APAC"
    _clarified(q, "region", s)
    done = choose(q, "region", "LATAM", s)
    assert done.kind == "answer"
    assert done.spec.filters == {"region": "LATAM"}
    assert done.answer.value == pytest.approx(13_780_925, abs=1)


def test_choose_line_of_business_conflict():
    s = session()
    q = "how much in energy and agriculture"
    _clarified(q, "line_of_business", s)
    done = choose(q, "line_of_business", "Energy", s)
    assert done.kind == "answer"
    assert done.spec.filters == {"line_of_business": "Energy"}


def test_choose_all_caps_us():
    s = session()
    q = "HOW MUCH US PREMIUM"
    _clarified(q, "region", s)
    done = choose(q, "region", "US", s)
    assert done.kind == "answer"
    assert done.spec.filters == {"region": "US"}


def test_choose_period_applies_that_period():
    s = session()
    q = "premium in Q2 and Q3"
    resp = _clarified(q, "period", s)
    q3 = next(o for o in resp.options if o.startswith("Q3"))
    done = choose(q, "period", q3, s)
    assert done.kind == "answer"
    assert done.spec.period.start == pd.Timestamp("2026-07-01")
    assert done.spec.period.end == pd.Timestamp("2026-09-30")


def test_choose_period_for_renewals_still_looks_forward():
    s = session()
    q = "renewals due in Q4 and Q3"
    resp = _clarified(q, "period", s)
    q4 = next(o for o in resp.options if o.startswith("Q4"))
    done = choose(q, "period", q4, s)
    assert done.kind == "answer"
    assert done.spec.period.start == pd.Timestamp("2026-10-12")
    assert done.spec.period.end == pd.Timestamp("2026-12-31")


def test_choose_comparison_period_option_declines():
    s = session()
    q = "premium in 2026 vs 2024"
    _clarified(q, "period", s)
    done = choose(q, "period", "vs 2024", s)
    assert done.kind == "decline"
    assert done.message == CHOICE_DECLINE
    assert s.previous is None


def test_choose_metric():
    s = session()
    q = "revenue and premium this year"
    _clarified(q, "metric", s)
    done = choose(q, "metric", "revenue", s)
    assert done.kind == "answer"
    assert done.spec.metric == "revenue"


def test_choose_metric_for_net_premium():
    s = session()
    q = "how much net premium this year"
    _clarified(q, "metric", s)
    done = choose(q, "metric", "revenue", s)
    assert done.kind == "answer"
    assert done.spec.metric == "revenue"


def test_choose_group_by():
    s = session()
    q = "top clients and brokers this year"
    _clarified(q, "group_by", s)
    done = choose(q, "group_by", "broker", s)
    assert done.kind == "answer"
    assert done.spec.group_by == "broker"
    assert done.spec.top_n == 10


def test_choose_rejects_an_option_that_was_not_offered():
    s = session()
    q = "premium in LATAM and APAC"
    _clarified(q, "region", s)
    for field, option in [("region", "EMEA"), ("client_name", "Gulf Coast Power"), ("metric", "premium")]:
        done = choose(q, field, option, s)
        assert done.kind == "decline", (field, option)
        assert done.message == CHOICE_DECLINE
    assert s.previous is None


def test_choose_unanswerable_declines_and_keeps_previous():
    s = session()
    respond("what's GWP YTD", s)
    before = s.previous
    q = "are we on plan in LATAM and APAC"
    resp = respond(q, s)
    assert resp.kind == "clarify" and resp.field == "region"
    done = choose(q, "region", "LATAM", s)
    assert done.kind == "decline"
    assert s.previous is before


def test_choose_without_a_metric_goes_to_the_model_and_needs_confirmation():
    s = session("premium")
    q = "tell me about Gulf Coast"
    _clarified(q, "client_name", s)
    done = choose(q, "client_name", "Gulf Coast Power", s)
    assert done.kind == "confirm"
    assert done.spec.filters == {"client_name": "Gulf Coast Power"}
    assert s.previous is None


def test_choose_chains_a_second_clarification():
    s = session()
    q = "how much have we done with Gulf Coast in LATAM and APAC"
    _clarified(q, "client_name", s)
    second = choose(q, "client_name", "Gulf Coast Power", s)
    assert second.kind == "clarify" and second.field == "region"
    assert second.chosen == {"client_name": "Gulf Coast Power"}
    done = choose(q, "region", "LATAM", s, chosen=second.chosen)
    assert done.kind == "answer"
    assert done.spec.filters == {"client_name": "Gulf Coast Power", "region": "LATAM"}


def test_option_labels_are_readable():
    assert option_label("group_by", "client_name") == "client"
    assert option_label("group_by", "line_of_business") == "line of business"
    assert option_label("metric", "plan_vs_actual") == "plan vs actual"
    assert option_label("region", "LATAM") == "LATAM"
    for metric in METRICS:
        assert "_" not in option_label("metric", metric)


@pytest.mark.parametrize(
    "option, filters", [("new", {"business_type": "new"}), ("renewal", {"business_type": "renewal"}), ("both", {})]
)
def test_choose_business_type(option, filters):
    s = session()
    q = "new and renewal revenue by region"
    _clarified(q, "business_type", s)
    done = choose(q, "business_type", option, s)
    assert done.kind == "answer"
    assert done.spec.metric == "revenue"
    assert done.spec.filters == filters
    assert done.spec.group_by == "region"


def test_renewal_premium_answers_without_the_model():
    s = session("plan_vs_actual")  # what the model guessed before; it must not be asked
    resp = respond("renewal premium", s)
    assert resp.kind == "answer"
    assert s.calls == []
    assert resp.spec.filters == {"business_type": "renewal"}


def test_new_and_renewal_revenue_shows_both_lines():
    resp = respond("new and renewal revenue", session())
    assert resp.kind == "answer"
    assert set(resp.answer.table.index) == {"new", "renewal"}


# --- final review: one source of truth --------------------------------------------------


def test_every_metric_table_covers_exactly_the_metrics():
    import ask.queries as q
    from ask import llm

    system = {line.split(":")[0] for line in llm._SYSTEM.splitlines()[1:]} - {"unsupported"}
    for table in (q.NAMES, q.DEFINITIONS, ask.engine._METRIC_WORDS, ask.engine.METRIC_LABELS):
        assert set(table) == set(METRICS)
    assert system == set(METRICS)


def test_private_helpers_are_public():
    from ask.periods import make
    from ask.reader import forward_period
    from ask.vocab import GROUP_BY, TOP_WORD

    assert callable(make) and callable(forward_period)
    assert GROUP_BY.search("by region") and TOP_WORD.search("top")


def test_answers_match_the_dashboard_tiles():
    import metrics as m

    df, as_of = _BASE.df, _BASE.as_of
    year_start = pd.Timestamp(year=as_of.year, month=1, day=1)
    week_start = as_of - pd.Timedelta(days=6)
    tiles = {
        "GWP this year": m.gwp(df, year_start, as_of),
        "revenue this year": m.arbol_revenue(df, year_start, as_of),
        "how many policies did we bind this year": len(m.policies_bound(df, year_start, as_of)),
        "GWP last 7 days": m.policies_bound(df, week_start, as_of)["premium_usd"].sum(),
        "pipeline": m.open_pipeline(df)["premium_usd"].sum(),
        "bind rate this year": m.bind_rate(df, year_start, as_of),
    }
    for question, tile in tiles.items():
        resp = respond(question, session())
        assert resp.kind == "answer", (question, resp.message)
        assert resp.answer.value == pytest.approx(tile), question
