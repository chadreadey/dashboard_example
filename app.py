import pandas as pd
import streamlit as st

import metrics as m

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


def usd(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    return f"${x / 1e3:,.0f}K"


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

st.subheader("Monthly GWP")
monthly = m.monthly_gwp(df)
monthly.index = pd.to_datetime(monthly.index, format="%m").strftime("%b")
st.line_chart(monthly[[c for c in monthly.columns if c >= as_of.year - 1]])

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
st.text_input("Ask a question about the data (coming soon)", disabled=True)
