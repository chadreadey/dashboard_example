"""Run a QuerySpec through metrics.py and return the answer with its provenance.

Every number comes from a metrics.py function; this module only filters, groups the
returned rows, and words the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import metrics as m
from ask import periods
from ask.fmt import usd
from ask.spec import Period, QuerySpec

ROW_COLS = [
    "policy_id",
    "client_name",
    "line_of_business",
    "region",
    "broker",
    "status",
    "premium_usd",
    "quote_date",
    "bound_date",
    "expiry_date",
]

FIELD_WORDS = {
    "line_of_business": "line of business",
    "region": "region",
    "country": "country",
    "broker": "broker",
    "client_name": "client",
    "underwriter": "underwriter",
    "business_type": "new/renewal business",
}
GROUP_WORDS = {**FIELD_WORDS, "month": "month", "quarter": "quarter"}
PLURAL = {"client_name": "clients", "country": "countries", "line_of_business": "lines of business"}

NAMES = {
    "premium": "GWP",
    "revenue": "Arbol revenue",
    "policies_bound": "Policies bound",
    "list_policies": "Bound policies",
    "bind_rate": "Bind rate",
    "pipeline": "Open pipeline",
    "renewals_due": "Renewals due",
    "plan_vs_actual": "GWP",
}

DEFINITIONS = {
    "premium": "GWP: premium of bound policies (latest version, test policies excluded, cancelled excluded), "
    "converted to USD at the bound month's rate, counted on bound date.",
    "revenue": "Arbol revenue: premium in USD times each policy's Arbol fee percentage, for bound policies "
    "(latest version, test and cancelled excluded), counted on bound date.",
    "policies_bound": "Policies bound: number of policies with status bound (latest version, test policies "
    "excluded, cancelled excluded), counted on bound date.",
    "list_policies": "Bound policies: the policies counted in GWP (latest version, test and cancelled excluded), "
    "largest premium first; premium in USD at the bound month's rate.",
    "bind_rate": "Bind rate: share of decided quotes (quote date in the period) that are bound; quotes still "
    "open are excluded, cancelled policies count as decided but not bound.",
    "pipeline": "Open pipeline: premium in USD of quotes whose latest status is still quoted (not yet bound or lost).",
    "renewals_due": "Renewals due: bound policies (cancelled excluded) whose expiry date falls in the window, "
    "premium in USD.",
    "plan_vs_actual": "Plan vs actual: GWP against Finance's 2026 monthly targets by line of business, with "
    "each month's target prorated by calendar day up to the period end.",
}

# date column each metric's period and month/quarter grouping refer to
DATE_COL = {
    "premium": "bound_date",
    "revenue": "bound_date",
    "policies_bound": "bound_date",
    "list_policies": "bound_date",
    "plan_vs_actual": "bound_date",
    "pipeline": "quote_date",
    "renewals_due": "expiry_date",
    "bind_rate": "quote_date",
}


class Unanswerable(Exception):
    """The question can't be answered from the data; the message is shown as is."""


@dataclass
class Answer:
    headline: str
    value: float | None
    table: pd.DataFrame | None
    rows: pd.DataFrame
    definition: str
    period_text: str
    filters_text: str
    policy_count: int


def check_plan_filters(filters: dict[str, str]) -> None:
    for key in filters:
        if key != "line_of_business":
            raise Unanswerable(
                f"The plan is only broken down by line of business and month, so I can't compare "
                f"{FIELD_WORDS[key]} to plan."
            )


NO_COMPARE = "I can compare a single total with last year, not a breakdown or list."
# run() compares these metrics' single totals with last year; every other shape declines.
_COMPARED = ("premium", "revenue", "policies_bound", "bind_rate")


def check_spec(spec: QuerySpec, as_of: pd.Timestamp) -> None:
    """Rules about the spec itself, checked by the reader and by run() (so a model guess the
    user confirms goes through them too): raises Unanswerable with the message to show."""
    if spec.metric == "plan_vs_actual":
        check_plan_filters(spec.filters)
        if spec.group_by not in (None, "line_of_business"):
            raise Unanswerable(
                f"I can only compare to plan in total or by line of business, not by {GROUP_WORDS[spec.group_by]}."
            )
    if spec.metric == "pipeline" and spec.period is not None and spec.period.end < as_of:
        raise Unanswerable(
            f"Pipeline is a snapshot of quotes open as of {as_of:%b} {as_of.day}, {as_of.year}; "
            "I can't show past pipeline."
        )
    if spec.compare_last_year and (spec.metric not in _COMPARED or spec.group_by is not None):
        raise Unanswerable(NO_COMPARE)


def _apply_filters(df: pd.DataFrame, filters: dict[str, str]) -> pd.DataFrame:
    for key, val in filters.items():
        df = df[df[key] == val]
    return df


def _group_key(rows: pd.DataFrame, group_by: str, date_col: str) -> pd.Series:
    if group_by == "month":
        return rows[date_col].dt.strftime("%Y-%m")
    if group_by == "quarter":
        return rows[date_col].dt.to_period("Q").astype(str)
    return rows[group_by]


def _filters_text(filters: dict[str, str]) -> str:
    return ", ".join(f"{FIELD_WORDS[k]} = {v}" for k, v in filters.items()) if filters else "none"


def _for_text(filters: dict[str, str]) -> str:
    """The filters as words (' for Energy, LATAM from renewal business'); empty when there are none."""
    named = [v for k, v in filters.items() if k != "business_type"]
    text = " for " + ", ".join(named) if named else ""
    if "business_type" in filters:
        text += f" from {filters['business_type']} business"
    return text


def _fmt_value(metric: str, v: float) -> str:
    if metric == "policies_bound":
        return f"{v:,.0f}"
    if metric == "bind_rate":
        return f"{v:.1%}"
    return usd(v)


def _cols(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[ROW_COLS].sort_values("premium_usd", ascending=False).reset_index(drop=True)


def _check_period(metric: str, explicit: Period | None, period: Period | None, as_of: pd.Timestamp) -> None:
    if period is None:
        return
    if period.end < periods.DATA_START:
        raise Unanswerable("The data starts in January 2024.")
    if metric == "renewals_due":
        if period.end <= as_of:
            raise Unanswerable(
                f"Renewals look forward from {as_of:%b} {as_of.day}, {as_of.year}. "
                "Ask about the rest of this month, quarter or year, or the next 90 days."
            )
    elif period.start > as_of:
        raise Unanswerable(
            f"That period hasn't happened yet \u2014 the data runs to {as_of:%b} {as_of.day}, {as_of.year}."
        )


def run(spec: QuerySpec, df: pd.DataFrame, as_of: pd.Timestamp, plan: pd.DataFrame | None = None) -> Answer:
    metric = spec.metric
    period = spec.period or periods.default_for(metric, as_of)
    _check_period(metric, spec.period, period, as_of)
    check_spec(spec, as_of)
    if metric == "plan_vs_actual":
        if period.start.year != 2026 or period.end.year != 2026:
            raise Unanswerable("The plan only covers 2026.")
    if metric == "bind_rate" and spec.group_by not in (None, "quarter"):
        raise Unanswerable("Bind rate can only be broken down by quarter.")

    data = _apply_filters(df, spec.filters)
    period_text = period.label if period else "all open quotes"
    base = dict(definition=DEFINITIONS[metric], period_text=period_text, filters_text=_filters_text(spec.filters))
    for_text = _for_text(spec.filters)
    name = NAMES[metric]

    # ---- the rows behind the number
    if metric in ("premium", "revenue", "policies_bound", "list_policies", "plan_vs_actual"):
        rows = m.policies_bound(data, period.start, period.end)
    elif metric == "pipeline":
        rows = m.open_pipeline(data)
        if period is not None:
            rows = rows[rows["quote_date"].between(period.start, period.end)]
    elif metric == "renewals_due":
        rows = m.renewals_due(data, as_of, end=period.end)
        rows = rows[rows["expiry_date"] >= period.start]
    else:  # bind_rate: the decided quotes in the period
        rows = m.decided_quotes(data, period.start, period.end)

    # ---- plan vs actual
    if metric == "plan_vs_actual":
        table = m.plan_vs_actual(data, period.start, period.end, plan)
        lob = spec.filters.get("line_of_business")
        if lob is not None:
            if lob not in table.index:
                raise Unanswerable(f"The plan has no line of business called {lob}.")
            table = table.loc[[lob]]
            actual, target = table.iloc[0]["actual_usd"], table.iloc[0]["plan_usd"]
        else:
            actual, target = table.loc["Total", "actual_usd"], table.loc["Total", "plan_usd"]
        pct = f"{actual / target:.0%} of plan" if target else "no plan for this period"
        headline = (
            f"GWP{for_text if lob else ''} is {usd(actual)} against a plan of {usd(target)} for {period_text}: {pct}."
        )
        return Answer(headline, float(actual), table, _cols(rows), policy_count=len(rows), **base)

    # ---- grouped
    if spec.group_by is not None:
        gb = spec.group_by
        if metric == "bind_rate":
            table = m.bind_rate_by_quarter(data, period.start, period.end)
            headline = f"Bind rate by quarter{for_text}, {period_text}."
            return Answer(headline, None, table, _cols(rows), policy_count=len(rows), **base)
        key = _group_key(rows, gb, DATE_COL[metric])
        if metric == "premium" and gb not in ("month", "quarter"):
            vals = m.gwp_by(data, gb, period.start, period.end)
        elif metric == "revenue":
            vals = rows.groupby(key)["arbol_revenue_usd"].sum()
        elif metric == "policies_bound":
            vals = rows.groupby(key)["policy_id"].count().astype(float)
        else:
            vals = rows.groupby(key)["premium_usd"].sum()
        vals = vals.sort_values(ascending=False)
        if spec.top_n:
            vals = vals.head(spec.top_n)
        vals.index.name = gb
        table = vals.to_frame("value")
        rows = rows[key.isin(vals.index)]
        what = PLURAL.get(gb, GROUP_WORDS[gb] + "s")
        if spec.top_n == 1:
            lead = f"Top {GROUP_WORDS[gb]}"
        else:
            lead = f"Top {spec.top_n} {what}" if spec.top_n else f"{name} by {GROUP_WORDS[gb]}"
        lead += f" by {name}" if spec.top_n else ""
        if vals.empty:
            headline = f"{lead}{for_text}, {period_text}: nothing to show."
        else:
            headline = (
                f"{lead}{for_text if spec.filters else ''}, {period_text}: "
                f"{vals.index[0]} leads with {_fmt_value(metric, vals.iloc[0])}."
            )
        return Answer(headline, None, table, _cols(rows), policy_count=len(rows), **base)

    # ---- single numbers
    table = None
    if metric == "premium":
        value = m.gwp(data, period.start, period.end)
    elif metric == "revenue":
        value = m.arbol_revenue(data, period.start, period.end)
    elif metric == "policies_bound":
        value = float(len(rows))
    elif metric == "bind_rate":
        value = m.bind_rate(data, period.start, period.end)
    elif metric == "list_policies":
        rows = rows.sort_values("premium_usd", ascending=False)
        if spec.top_n:
            rows = rows.head(spec.top_n)
        value = float(rows["premium_usd"].sum())
    else:  # pipeline, renewals_due
        value = float(rows["premium_usd"].sum())

    rows = _cols(rows)
    if metric == "list_policies":
        shown = {None: "Bound policies", 1: "Top bound policy"}.get(spec.top_n, f"Top {spec.top_n} bound policies")
        headline = f"{shown}{for_text}, {period_text}: {len(rows)} totalling {usd(value)}."
    elif metric == "pipeline":
        if period is None:
            headline = f"Open pipeline{for_text} (all open quotes) is {usd(value)} across {len(rows)} quotes."
        else:
            headline = f"Open pipeline{for_text}, quoted {period_text}: {usd(value)} across {len(rows)} quotes."
    elif metric == "renewals_due":
        headline = f"Renewals due{for_text}, {period_text}: {usd(value)} of premium across {len(rows)} policies."
    else:
        v = "n/a (no decided quotes)" if pd.isna(value) else _fmt_value(metric, value)
        headline = f"{name}{for_text}, {period_text}, is {v}."

    if spec.compare_last_year and metric in ("premium", "revenue", "policies_bound", "bind_rate"):
        prior = periods.same_window_last_year(period)
        if metric == "premium":
            prev = m.gwp(data, prior.start, prior.end)
        elif metric == "revenue":
            prev = m.arbol_revenue(data, prior.start, prior.end)
        elif metric == "policies_bound":
            prev = float(len(m.policies_bound(data, prior.start, prior.end)))
        else:
            prev = m.bind_rate(data, prior.start, prior.end)
        base["period_text"] += f"; compared with {prior.label} ({prior.start:%b %-d, %Y} – {prior.end:%b %-d, %Y})"
        if pd.isna(value):  # no decided quotes this period: no "+nan points"
            headline += " With nothing this period, there's nothing to compare with last year."
        elif pd.isna(prev) or prev == 0:
            headline += " There was nothing to compare against in the same period last year."
        elif metric == "bind_rate":
            headline += f" That's {(value - prev) * 100:+.1f} points vs the same period last year ({prev:.1%})."
        else:
            headline += f" That's {(value / prev - 1):+.0%} vs the same period last year ({_fmt_value(metric, prev)})."

    return Answer(headline, value, table, rows, policy_count=len(rows), **base)
