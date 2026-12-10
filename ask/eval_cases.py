"""Evaluation set for the Ask box: exec questions and the query each must produce.

`expect` is one of:
- "decline": outside what the dashboard can answer
- "clarify": ambiguous, the box should ask a follow-up
- "unknown": rules can't read it; goes to the model fallback
- a dict of QuerySpec fields to check. `filters` is always checked exactly (default {}).

`previous` is the question asked immediately before this one, for follow-up questions.
"""

from __future__ import annotations

from dataclasses import dataclass

YTD = {"start": "2026-01-01", "end": "2026-10-11"}


@dataclass
class Case:
    question: str
    expect: dict | str
    previous: str | None = None


CASES: list[Case] = [
    Case(
        "where are we for the year? and vs last year?",
        {"metric": "premium", **YTD, "compare_last_year": True},
    ),
    Case("what's GWP YTD", {"metric": "premium", **YTD}),
    Case("how much premium have we written this year", {"metric": "premium", **YTD}),
    Case(
        "what closed last week",
        {"metric": "list_policies", "start": "2026-10-05", "end": "2026-10-11"},
    ),
    Case(
        "what did we bind in the last 7 days",
        {"metric": "list_policies", "start": "2026-10-05", "end": "2026-10-11"},
    ),
    Case("are we on plan", {"metric": "plan_vs_actual", **YTD}),
    Case(
        "how far behind plan is energy",
        {"metric": "plan_vs_actual", **YTD, "filters": {"line_of_business": "Energy"}},
    ),
    Case(
        "how are we tracking vs budget for catastrophe",
        {"metric": "plan_vs_actual", **YTD, "filters": {"line_of_business": "Catastrophe"}},
    ),
    Case(
        "biggest clients this year?",
        {"metric": "premium", **YTD, "group_by": "client_name", "top_n": 10},
    ),
    Case(
        "ok and just APAC",
        {
            "metric": "premium",
            **YTD,
            "group_by": "client_name",
            "top_n": 10,
            "filters": {"region": "APAC"},
        },
        previous="biggest clients this year?",
    ),
    Case(
        "how much LATAM have we done",
        {"metric": "premium", **YTD, "filters": {"region": "LATAM"}},
    ),
    Case(
        "how much Latin America premium this year",
        {"metric": "premium", **YTD, "filters": {"region": "LATAM"}},
    ),
    Case("what's our actual revenue, not the gross number", {"metric": "revenue", **YTD}),
    Case("what's Arbol revenue YTD", {"metric": "revenue", **YTD}),
    Case(
        "is the bind rate getting better or worse",
        {"metric": "bind_rate", "start": "2025-01-01", "end": "2026-10-11", "group_by": "quarter"},
    ),
    Case("what's our bind rate this year", {"metric": "bind_rate", **YTD}),
    Case(
        "biggest deal last quarter",
        {"metric": "list_policies", "start": "2026-07-01", "end": "2026-09-30", "top_n": 1},
    ),
    Case(
        "largest policy in Q2",
        {"metric": "list_policies", "start": "2026-04-01", "end": "2026-06-30", "top_n": 1},
    ),
    Case("what's sitting in pipeline", {"metric": "pipeline", "start": None, "end": None}),
    Case(
        "how many open quotes do we have in energy",
        {"metric": "pipeline", "start": None, "end": None, "filters": {"line_of_business": "Energy"}},
    ),
    Case(
        "what's up for renewal before year end",
        {"metric": "renewals_due", "start": "2026-10-12", "end": "2026-12-31"},
    ),
    Case(
        "what renewals are coming up",
        {"metric": "renewals_due", "start": "2026-10-12", "end": "2027-01-09"},
    ),
    Case(
        "who's sending us the most business",
        {"metric": "premium", **YTD, "group_by": "broker", "filters": {}},
    ),
    Case(
        "top brokers this year",
        {"metric": "premium", **YTD, "group_by": "broker", "top_n": 10},
    ),
    Case(
        "how much have we done with Gulf Coast Energy Trading?",
        {"metric": "premium", **YTD, "filters": {"client_name": "Gulf Coast Energy Trading"}},
    ),
    Case(
        "same thing but just this quarter",
        {
            "metric": "premium",
            "start": "2026-10-01",
            "end": "2026-10-11",
            "filters": {"client_name": "Gulf Coast Energy Trading"},
        },
        previous="how much have we done with Gulf Coast Energy Trading?",
    ),
    Case("how much have we done with Gulf Coast?", "clarify"),
    Case("how much have we done with energy trading", "clarify"),
    Case("loss ratio?", "decline"),
    Case("what are our claims this year", "decline"),
    Case("why is energy so far behind?", "decline"),
    Case("what will we bind next month", "decline"),
    Case(
        "how much did we write in September",
        {"metric": "premium", "start": "2026-09-01", "end": "2026-09-30"},
    ),
    Case(
        "premium by region this year",
        {"metric": "premium", **YTD, "group_by": "region"},
    ),
    Case(
        "how many policies did we bind in 2025",
        {"metric": "policies_bound", "start": "2025-01-01", "end": "2025-12-31"},
    ),
    Case(
        "how much US premium this year",
        {"metric": "premium", **YTD, "filters": {"region": "US"}},
    ),
    Case(
        "how much renewal business have we written this year",
        {"metric": "premium", **YTD, "filters": {"business_type": "renewal"}},
    ),
    Case(
        "how much has Meridian Re Brokers sent us",
        {"metric": "premium", **YTD, "filters": {"broker": "Meridian Re Brokers"}},
    ),
    Case("what about EMEA", "unknown"),
    Case(
        "show me Direct business in Q3 2025",
        {"metric": "premium", "start": "2025-07-01", "end": "2025-09-30", "filters": {"broker": "Direct"}},
    ),
    Case("are we on plan in LATAM", "decline"),
    Case("how much have we done with Gulf Coast Energy Tradng", "clarify"),
]


# Adversarial questions from the final review: each was once answered with a wrong number.
# None may be answered: a decline, a clarifying question, or (for a message with no
# question in it) the model fallback the user confirms. Any answer here is WRONG.
ADVERSARIAL: list[Case] = [
    # a negated filter is a group left out, not that group
    Case("non-Energy GWP", "decline"),
    Case("GWP everything but Energy", "decline"),
    Case("GWP for all lines but Energy", "decline"),
    Case("GWP less Energy", "decline"),
    Case("GWP minus Energy", "decline"),
    Case("GWP ex Energy", "decline"),
    Case("GWP not including Energy", "decline"),
    Case("GWP that isn't Energy", "decline"),
    Case("how much is not Energy", "decline"),
    Case("GWP not from Direct", "decline"),
    Case("and not Energy", "decline", previous="GWP in LATAM"),
    # a place or name the data doesn't have is named back, never dropped
    Case("premium in New York", "decline"),
    Case("GWP this year in new york", "decline"),
    Case("GWP in NYC", "decline"),
    Case("premium in Texas", "decline"),
    Case("premium in the UK", "decline"),
    Case("premium in Britain", "decline"),
    Case("premium in America", "decline"),
    Case("GWP from Aon", "decline"),
    Case("GWP for Lloyds", "decline"),
    Case("how much did Smith underwrite", "decline"),
    Case("GWP for Acme Corp", "decline"),
    Case("premium for Marine", "decline"),
    Case("GWP in Ohio and Texas", "decline"),
    Case("which broker wrote the most in Energy vs Marine", "decline"),
    Case("GWP Energy vs Marine", "decline"),
    Case("top 5 brokers in Energy and Marine", "decline"),
    # a message that adds nothing doesn't re-answer the previous question
    Case("what's the weather", "unknown", previous="bind rate this year"),
    Case("New York?", "decline", previous="GWP in LATAM"),
    Case("what about Texas", "decline", previous="GWP in LATAM"),
    Case("how are we doing in Marine", "decline", previous="GWP in LATAM"),
    # two breakdowns: ask which
    Case("GWP by region and broker", "clarify"),
    # the plan is only by line of business
    Case("plan by region", "decline"),
    Case("plan by quarter", "decline"),
    Case("plan for Energy by month", "decline"),
    # pipeline is a snapshot as of the data date
    Case("pipeline last year", "decline"),
    Case("and the pipeline", "decline", previous="GWP in LATAM last quarter"),
    # last-year comparison is for single totals only
    Case("top 5 clients this year vs last year", "decline"),
    Case("GWP by month vs last year", "decline"),
    Case("and vs last year", "decline", previous="top clients"),
]
