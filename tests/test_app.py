"""The Ask box on the dashboard, driven through Streamlit's AppTest (no browser, no server)."""

from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ask.engine import Session

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 60
_BASE = Session.load()


def app(guess=None) -> AppTest:
    """The dashboard with an Ask session whose model fallback returns `guess` (no server call)."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["ask"] = replace(_BASE, previous=None, classify=lambda q: guess)
    at.run()
    assert not at.exception, at.exception
    return at


def ask(at: AppTest, question: str) -> AppTest:
    at.text_input(key="ask_question").input(question)
    at.button(key="ask_submit").click().run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.info] + [e.value for e in at.caption]
    return "\n".join(str(p) for p in parts)


def button_labels(at: AppTest) -> list[str]:
    return [b.label for b in at.button]


def test_app_runs():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception


def test_dashboard_tiles_unchanged():
    at = app()
    tiles = {mt.label: mt.value for mt in at.metric}
    assert tiles["GWP YTD"] == "$48.5M"
    assert tiles["Policies bound YTD"] == "402"
    assert tiles["Bound last 7 days"] == "$5.2M"
    assert tiles["Quoted, not yet bound"] == "$10.6M"
    assert tiles["Arbol revenue YTD"] == "$4.2M"
    assert tiles["YTD bind rate"] == "45%"


def test_answer_shows_number_with_period_and_filters():
    at = ask(app(), "how much LATAM have we done")
    body = text(at)
    assert "$13.8M" in body
    assert "region = LATAM" in body
    assert "Jan 1" in body  # the period is visible next to the answer
    assert any(e.label == "Where did this number come from?" for e in at.expander)


def test_decline_loss_ratio():
    at = ask(app(), "loss ratio?")
    assert "claims are in a different system" in text(at)


def test_followup_stacks_filters_visibly():
    at = ask(app(), "what's sitting in pipeline for energy")
    at = ask(at, "what about EMEA")
    body = text(at)
    assert "line of business = Energy, region = EMEA" in body


def test_clarify_buttons_resolve_the_client():
    at = ask(app(), "how much have we done with Gulf Coast?")
    assert "Gulf Coast Energy Trading" in button_labels(at)
    next(b for b in at.button if b.label == "Gulf Coast Energy Trading").click().run()
    assert not at.exception
    assert "client = Gulf Coast Energy Trading" in text(at)


def test_clarify_buttons_use_readable_labels():
    at = ask(app(), "top clients and brokers this year")
    labels = button_labels(at)
    assert "client" in labels and "broker" in labels
    assert not any("_" in label for label in labels)
    next(b for b in at.button if b.label == "broker").click().run()
    assert not at.exception
    assert "Top 10 brokers" in text(at)


def test_confirm_yes_shows_the_answer():
    at = ask(app("premium"), "tell me about LATAM")
    body = text(at)
    assert "I read this as:" in body
    assert "$13.8M" not in body  # no number before the user confirms
    assert not at.expander or all(e.label != "Where did this number come from?" for e in at.expander)
    next(b for b in at.button if b.label == "Yes, show me").click().run()
    assert not at.exception
    assert "$13.8M" in text(at)


def test_confirm_no_asks_to_rephrase():
    at = ask(app("premium"), "tell me about LATAM")
    next(b for b in at.button if b.label == "No").click().run()
    assert not at.exception
    body = text(at)
    assert "try rephrasing" in body
    assert "$13.8M" not in body


def test_decline_suggestion_button_asks_it():
    at = ask(app(), "why is energy so far behind?")
    suggestion = next(b for b in at.button if b.label.startswith("how far behind plan is"))
    suggestion.click().run()
    assert not at.exception
    assert "line of business = Energy" in text(at)


def test_history_keeps_the_last_ten_newest_last():
    at = app()
    for i in range(12):
        at = ask(at, f"what's GWP YTD {i}" if i == 0 else f"loss ratio? {i}")
    asked = [str(e.value) for e in at.markdown if str(e.value).startswith("**Q:**")]
    assert len(asked) == 10
    assert asked[0].endswith("loss ratio? 2")
    assert asked[-1].endswith("loss ratio? 11")


RAW_KEYS = {
    "policy_id",
    "client_name",
    "line_of_business",
    "premium_usd",
    "quote_date",
    "bound_date",
    "expiry_date",
    "value",
    "plan_usd",
    "actual_usd",
    "variance_usd",
    "pct_of_plan",
    "bind_rate",
    "still_open",
}


@pytest.mark.parametrize(
    "question",
    ["top clients this year", "are we on plan", "is the bind rate getting better or worse", "renewal revenue"],
)
def test_source_tables_use_readable_column_names(question):
    at = ask(app(), question)
    ask_frames = [df.value for df in at.dataframe][2:]  # the dashboard itself draws the first two
    assert ask_frames
    for frame in ask_frames:
        names = set(map(str, frame.columns)) | {str(n) for n in frame.index.names if n is not None}
        assert not names & RAW_KEYS, names & RAW_KEYS
        assert not any("_" in n for n in names), names
    if question == "top clients this year":
        assert "written premium (GWP)" in ask_frames[0].columns
        assert ask_frames[0].index.name == "client"


def test_monthly_gwp_chart_runs_jan_to_dec():
    """Months on the Monthly GWP chart are in calendar order, not alphabetical (Apr, Aug, Dec…)."""
    import json

    at = app()
    specs = [json.loads(el.proto.spec) for el in at.get("vega_lite_chart")]
    monthly = [s for s in specs if "Monthly GWP" in json.dumps(s.get("title"))]
    assert len(monthly) == 1
    x = monthly[0]["encoding"]["x"]
    assert x["sort"] == ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
