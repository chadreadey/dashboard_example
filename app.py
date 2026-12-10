import altair as alt
import pandas as pd
import streamlit as st

import metrics as m
from ask.engine import METRIC_LABELS, Session, choose, confirm, option_label, respond
from ask.fmt import usd

st.set_page_config(page_title="Arbol Premium Dashboard", layout="wide")


@st.cache_data
def load():
    raw = m.load_raw()
    return m.clean(raw), m.as_of_date(raw)


df, as_of = load()
year_start = pd.Timestamp(year=as_of.year, month=1, day=1)
ly_start = year_start - pd.DateOffset(years=1)
ly_as_of = as_of - pd.DateOffset(years=1)
week_start = as_of - pd.Timedelta(days=6)


st.title("Arbol Premium Dashboard")
st.caption(f"Data as of {as_of:%a %b %d, %Y} - nightly export from the policy admin system")

gwp_ytd = m.gwp(df, year_start, as_of)
gwp_ly = m.gwp(df, ly_start, ly_as_of)
rev_ytd = m.arbol_revenue(df, year_start, as_of)
rev_ly = m.arbol_revenue(df, ly_start, ly_as_of)
bound_ytd = m.policies_bound(df, year_start, as_of)
bound_wk = m.policies_bound(df, week_start, as_of)

c1, c2, c3, c4 = st.columns(4)
c1.metric("GWP YTD", usd(gwp_ytd), f"{gwp_ytd / gwp_ly - 1:+.0%} vs LY")
c2.metric("Arbol revenue YTD", usd(rev_ytd), f"{rev_ytd / rev_ly - 1:+.0%} vs LY")
c3.metric("Policies bound YTD", f"{len(bound_ytd):,}")
c4.metric("Bound last 7 days", usd(bound_wk["premium_usd"].sum()), f"{len(bound_wk)} policies", delta_color="off")

monthly = m.monthly_gwp(df)
monthly = monthly[[c for c in monthly.columns if c >= as_of.year - 1]]
# Long format with month names in calendar order; st.line_chart would sort text labels alphabetically.
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
long = monthly.reset_index().melt(id_vars="month", var_name="year", value_name="gwp")
long = long[(long["year"] < as_of.year) | (long["month"] <= as_of.month)]  # no fake $0 for months not yet reached
long["month"] = long["month"].map(lambda i: MONTHS[i - 1])
long["year"] = long["year"].astype(str)
st.altair_chart(
    alt.Chart(long, title="Monthly GWP")
    .mark_line(point=True)
    .encode(
        x=alt.X("month:N", sort=MONTHS, title=None),
        y=alt.Y("gwp:Q", title="GWP (USD)", axis=alt.Axis(format="$,.2s")),
        color=alt.Color("year:N", title=None),
        tooltip=["year", "month", alt.Tooltip("gwp:Q", format="$,.0f")],
    ),
    width="stretch",
)

left, right = st.columns(2)
with left:
    st.subheader("GWP YTD by line of business")
    st.bar_chart(m.gwp_by(df, "line_of_business", year_start, as_of))
with right:
    st.subheader("GWP YTD by region")
    st.bar_chart(m.gwp_by(df, "region", year_start, as_of))

left, right = st.columns(2)
with left:
    st.subheader("Top 10 clients YTD")
    top = m.gwp_by(df, "client_name", year_start, as_of).head(10).rename("GWP (USD)")
    st.dataframe(top.map(lambda x: f"${x:,.0f}"), width="stretch")
with right:
    st.subheader("Open pipeline")
    pipe = m.open_pipeline(df)
    st.metric("Quoted, not yet bound", usd(pipe["premium_usd"].sum()), f"{len(pipe)} quotes", delta_color="off")
    st.metric("YTD bind rate", f"{m.bind_rate(df, year_start, as_of):.0%}")

st.subheader("Bound in the last 7 days")
cols = ["policy_id", "client_name", "line_of_business", "region", "broker", "premium_usd", "bound_date"]
st.dataframe(
    bound_wk[cols].sort_values("premium_usd", ascending=False).style.format({"premium_usd": "${:,.0f}", "bound_date": "{:%Y-%m-%d}"}),
    hide_index=True,
    width="stretch",
)

st.divider()

# --- Ask box ------------------------------------------------------------------------
# Every number shown here comes from the engine's run() over metrics.py; a model guess is
# only ever shown as a question for the user to confirm, never as a number.

REPHRASE = 'OK — try rephrasing, e.g. "GWP this year" or "top brokers in LATAM".'
HISTORY = 10
# Source-table columns in words: no raw key ("premium_usd", "client_name") reaches the screen.
COLUMN_LABELS = {
    "policy_id": "policy",
    "status": "status",
    "premium_usd": "premium (USD)",
    "quote_date": "quote date",
    "bound_date": "bound date",
    "expiry_date": "expiry date",
    "plan_usd": "plan (USD)",
    "actual_usd": "actual (USD)",
    "variance_usd": "variance (USD)",
    "pct_of_plan": "% of plan",
    "bind_rate": "bind rate",
    "decided": "decided quotes",
    "still_open": "still open",
}


def md(text: str) -> str:
    """Escape what Streamlit markdown would mangle: "$13.8M ... $5.2M" would render as LaTeX."""
    return text.replace("\\", "\\\\").replace("$", "\\$").replace("*", "\\*").replace("_", "\\_")


def ask_state():
    if "ask" not in st.session_state:
        st.session_state["ask"] = Session.load()
    st.session_state.setdefault("ask_history", [])
    st.session_state.setdefault("ask_next_id", 0)
    return st.session_state["ask"], st.session_state["ask_history"]


def add_exchange(question: str, resp) -> None:
    history = st.session_state["ask_history"]
    history.append({"id": st.session_state["ask_next_id"], "question": question, "resp": resp, "notes": []})
    st.session_state["ask_next_id"] += 1
    del history[:-HISTORY]


def on_ask(question: str) -> None:
    session, _ = ask_state()
    add_exchange(question, respond(question, session))


def readable(frame, metric: str):
    """The frame with column and index names in words; "value" takes the metric's name."""

    def name(key):
        if key is None:
            return None
        if key == "value":
            return METRIC_LABELS[metric]
        return COLUMN_LABELS.get(key) or option_label("group_by", key).replace("_", " ")

    out = frame.rename(columns=name)
    out.index = out.index.rename(name(out.index.name))
    return out


def on_choose(exchange: dict, resp, option: str) -> None:
    if exchange["resp"] is not resp:  # the button was drawn for an earlier response
        return
    session, _ = ask_state()
    exchange["notes"].append(f"You chose: {option_label(resp.field, option)}")
    exchange["resp"] = choose(exchange["question"], resp.field, option, session, chosen=resp.chosen)


def on_confirm(exchange: dict, resp, yes: bool) -> None:
    if exchange["resp"] is not resp:  # the button was drawn for an earlier response
        return
    session, _ = ask_state()
    exchange["notes"].append(resp.message)
    if yes:
        exchange["notes"].append("You confirmed.")
        exchange["resp"] = confirm(resp.spec, session)
    else:
        exchange["resp"] = None  # declined by the user: nothing to show but the rephrase hint


def show_answer(answer, metric: str) -> None:
    st.markdown(f"### {md(answer.headline)}")
    st.caption(md(f"Period: {answer.period_text} · Filters: {answer.filters_text}"))
    with st.expander("Where did this number come from?"):
        st.markdown(md(answer.definition))
        st.markdown(f"**Period:** {md(answer.period_text)}")
        st.markdown(f"**Filters:** {md(answer.filters_text)}")
        st.markdown(f"**Policies counted:** {answer.policy_count:,}")
        if answer.table is not None:
            st.dataframe(readable(answer.table, metric), width="stretch")
        st.dataframe(readable(answer.rows, metric), hide_index=True, width="stretch")


def show_exchange(exchange: dict, latest: bool) -> None:
    key = f"ask-{exchange['id']}"
    st.markdown(f"**Q:** {md(exchange['question'])}")
    for note in exchange["notes"]:
        st.caption(md(note))
    resp = exchange["resp"]
    if resp is None:
        st.info(md(REPHRASE))
    elif resp.kind == "answer":
        show_answer(resp.answer, resp.spec.metric)
    elif resp.kind == "decline":
        st.info(md(resp.message))
        if latest:
            for i, suggestion in enumerate(resp.options):
                st.button(suggestion, key=f"{key}-suggest-{i}", on_click=on_ask, args=(suggestion,))
    elif resp.kind == "clarify":
        st.info(md(resp.message))
        if latest and resp.options:
            slots = st.columns(min(len(resp.options), 4))
            for i, option in enumerate(resp.options):
                slots[i % len(slots)].button(
                    option_label(resp.field, option),
                    key=f"{key}-opt-{i}",
                    on_click=on_choose,
                    args=(exchange, resp, option),
                )
    elif resp.kind == "confirm":
        st.info(md(resp.message))
        if latest:
            yes, no = st.columns(2)
            yes.button("Yes, show me", key=f"{key}-yes", on_click=on_confirm, args=(exchange, resp, True))
            no.button("No", key=f"{key}-no", on_click=on_confirm, args=(exchange, resp, False))


st.subheader("Ask a question")
ask_state()
with st.form("ask_form", clear_on_submit=True):
    question = st.text_input(
        "Ask a question about the data",
        key="ask_question",
        placeholder='e.g. "how much LATAM have we done" or "top brokers this year"',
    )
    submitted = st.form_submit_button("Ask", key="ask_submit")
if submitted and question.strip():
    on_ask(question.strip())
history = st.session_state["ask_history"]
for n, exchange in enumerate(history):
    show_exchange(exchange, latest=n == len(history) - 1)
