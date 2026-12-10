"""Turn a question into a query, a refusal, a clarifying question, or Unknown.

Rules, not a model. A wrong number is worse than no answer, so the reader only
returns a `Read` when a rule matched; anything it can't place is `Unknown` (for the
model fallback, whose guess the user confirms), and anything ambiguous is a `Clarify`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import pandas as pd

from ask import periods
from ask.queries import FIELD_WORDS, Unanswerable, check_plan_filters
from ask.spec import QuerySpec
from ask.vocab import Extracted, Vocab, extract


@dataclass
class Read:
    spec: QuerySpec
    followup: bool


@dataclass
class Decline:
    message: str
    suggestions: list[str]


@dataclass
class Clarify:
    message: str
    options: list[str]
    field: str | None = None  # "client_name", "region", "period", "group_by", ...


@dataclass
class Unknown:
    extracted: Extracted


Result = Read | Decline | Clarify | Unknown


def _words(pattern: str) -> re.Pattern:
    return re.compile(rf"\b(?:{pattern})\b")


_DECLINES = [
    (
        _words(r"loss ratio|claims|losses|loss"),
        "I can't answer that: claims are in a different system, so loss ratio isn't in this data.",
    ),
    (_words(r"profit|margin"), "I can't answer that: this data has premium and Arbol's fee, not costs or profit."),
]
FORECAST = "I can't answer that: I only report what has already happened."
WHY = "I can show the numbers, not the reasons behind them."
WHY_SUGGESTIONS = [
    "how far behind plan is {line}",
    "what's sitting in pipeline for {line}",
    "{line} bind rate this year vs last year",
]
UNPARSED_PERIOD = "I can't read that time period — try 'this year', 'last quarter', 'Q3 2025' or 'last 30 days'."

# First match wins. list_policies' first alternative only counts for a single top item.
_INTENTS = [
    (_words(r"plan|target|budget"), "plan_vs_actual"),
    (_words(r"bind rate|hit rate|conversion"), "bind_rate"),
    (_words(r"pipeline|open quotes?|quoted|not yet bound|sitting"), "pipeline"),
    (_words(r"up for renewal|renewals|expir\w*|coming up for renewal"), "renewals_due"),
    (_words(r"revenue|not the gross|what we keep|our cut"), "revenue"),
    (_words(r"what closed|what did we bind|which policies|list"), "list_policies"),
    (_words(r"how many"), "policies_bound"),
    (
        _words(
            r"premium|gwp|gross|written|write|how much|where are we|done|business|sent us|clients|brokers|who's sending"
        ),
        "premium",
    ),
]
_TOP_ONE_ITEM = _words(r"deal|policy|policies")

# "Net premium" (after reinsurance/commission) isn't in the data; never read it as revenue.
_NET_PREMIUM = _words(r"net\s+premiums?")
NET_PREMIUM = "Net premium isn't in this data. Did you mean written premium or Arbol's revenue?"

# A message starting with one of these continues the previous question even when it has its own intent.
_CONTINUATION = re.compile(r"(?:and|what about|how about|vs|versus|compared to|same for|what if)\b")

# Renewals look forward: "renewals due this quarter" means the rest of it, not the part already past.
_FORWARD = {
    "this_month": periods.rest_of_month,
    "this_quarter": periods.rest_of_quarter,
    "ytd": periods.rest_of_year,
}


def _decline(e: Extracted, question: str) -> Decline | None:
    for pattern, message in _DECLINES:
        if pattern.search(e.text):
            return Decline(message, [])
    if e.forecast:
        return Decline(FORECAST, [])
    if re.search(r"\bwhy\b", question.lower()):
        line = e.filters.get("line_of_business")
        return Decline(WHY, [s.format(line=line) for s in WHY_SUGGESTIONS] if line else [])
    if e.out_of_range:
        return Decline(e.out_of_range, [])
    return None


def _clarify(e: Extracted) -> Clarify | None:
    if e.client_candidates:
        return Clarify("Which client did you mean?", list(e.client_candidates), "client_name")
    for fld, values in e.conflicts.items():  # one field at a time
        if fld == "period":
            name = "time period"
        elif fld == "group_by":
            name = "breakdown"
        else:
            name = FIELD_WORDS[fld]
        return Clarify(f"Which {name} did you mean?", list(values), fld)
    if e.unparsed_period:
        return Clarify(UNPARSED_PERIOD, [], "period")
    return None


def _intent(e: Extracted) -> str | None:
    for pattern, metric in _INTENTS:
        if metric == "list_policies" and e.top_n == 1 and _TOP_ONE_ITEM.search(e.text):
            return metric
        if pattern.search(e.text):
            return metric
    return None


def _period(metric: str, e: Extracted, as_of: pd.Timestamp):
    if metric == "renewals_due" and e.period_key in _FORWARD:
        return _FORWARD[e.period_key](as_of)
    return e.period


def _followup(previous: QuerySpec, e: Extracted, as_of: pd.Timestamp) -> QuerySpec:
    return replace(
        previous,
        period=_period(previous.metric, e, as_of) if e.period is not None else previous.period,
        filters={**previous.filters, **e.filters},
        group_by=e.group_by if e.group_by is not None else previous.group_by,
        top_n=e.top_n if e.top_n is not None else previous.top_n,
        compare_last_year=e.compare_last_year or previous.compare_last_year,
    )


def read(question: str, vocab: Vocab, as_of: pd.Timestamp, previous: QuerySpec | None = None) -> Result:
    e = extract(question, vocab, as_of)
    if declined := _decline(e, question):
        return declined
    if clarify := _clarify(e):
        return clarify

    if _NET_PREMIUM.search(e.text):
        return Clarify(NET_PREMIUM, ["premium", "revenue"], "metric")

    metric = _intent(e)
    if metric is not None:
        spec = QuerySpec(
            metric,
            period=_period(metric, e, as_of),
            filters=dict(e.filters),
            group_by=e.group_by,
            top_n=e.top_n,
            compare_last_year=e.compare_last_year,
        )
        followup = previous is not None and bool(_CONTINUATION.match(question.strip().lower()))
        if followup:  # keep the previous filters and period unless this message names its own
            spec.filters = {**previous.filters, **e.filters}
            if e.period is None:
                spec.period = previous.period
    elif previous is not None:
        spec, followup = _followup(previous, e, as_of), True
    else:
        return Unknown(e)

    if spec.metric == "plan_vs_actual":
        try:
            check_plan_filters(spec.filters)
        except Unanswerable as err:
            return Decline(str(err), [])
    return Read(spec, followup)
