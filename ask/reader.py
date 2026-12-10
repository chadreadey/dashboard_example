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
from ask.queries import FIELD_WORDS, Unanswerable, check_spec
from ask.spec import FILTER_FIELDS, QuerySpec
from ask.vocab import GROUP_BY, TOP_WORD, Extracted, Vocab, extract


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
    # "no_intent": no rule matched, so the model may guess (the user confirms). Any other
    # reason names a shape no metric answers ("average", "lost", "lookup", "count_other",
    # "quote", "rank_other"): a guess would be a confidently wrong total.
    reason: str


Result = Read | Decline | Clarify | Unknown


def _words(pattern: str) -> re.Pattern:
    return re.compile(rf"\b(?:{pattern})\b")


_DECLINES = [
    (
        _words(r"loss ratio|claims|losses|loss"),
        "I can't answer that: claims are in a different system, so loss ratio isn't in this data.",
    ),
    (_words(r"profit|margin"), "I can't answer that: this data has premium and Arbol's fee, not costs or profit."),
    (_words(r"commissions?|brokerage fee"), "Commission isn't in this data."),
    (
        _words(r"excluding|exclude|except|outside|not in|other than|apart from|besides|without"),
        "I can't leave a group out yet. Ask about the group you want, or the total.",
    ),
]
LEAVE_OUT = _DECLINES[-1][1]
FORECAST = "I can't answer that: I only report what has already happened."
WHY = "I can show the numbers, not the reasons behind them."
WHY_SUGGESTIONS = [
    "how far behind plan is {line}",
    "what's sitting in pipeline for {line}",
    "{line} bind rate this year vs last year",
]
CHOICE_NOT_APPLIED = "I couldn't apply that choice. Try asking again with it spelled out."
UNPARSED_PERIOD = "I can't read that time period — try 'this year', 'last quarter', 'Q3 2025' or 'last 30 days'."

# Each row names a metric. Exactly one metric must match; two or more ask which was meant.
_INTENTS = [
    (_words(r"plan|target|budget"), "plan_vs_actual"),
    (_words(r"bind rate|hit rate|conversion"), "bind_rate"),
    (_words(r"pipeline|open quotes?|quoted|not yet bound|sitting"), "pipeline"),
    (_words(r"up for renewal|renewals|expir\w*|coming up for renewal"), "renewals_due"),
    (_words(r"revenue|not the gross|what we keep|our cut"), "revenue"),
    (_words(r"what closed|what did we bind|which policies|list"), "list_policies"),
    (_words(r"how many"), "policies_bound"),
    (_words(r"premium|gwp|gross|written|write"), "premium"),
]
_INTENT_RENEWALS = next(p for p, metric in _INTENTS if metric == "renewals_due")
# Words that ask "how much" without naming a metric: premium only when no row above matched.
_GENERIC_PREMIUM = _words(r"how much|where are we|done|business|sent us|clients|brokers|who's sending")
_TOP_ONE_ITEM = _words(r"deal|policy|policies")
# "how many" counts; these metrics' answers include a count, so it defers to them.
_COUNTED = ("pipeline", "renewals_due")
# List words ask for the rows, not a metric; pipeline and renewals answers list their rows too.
_LIST_WORDS = re.compile(r"which policies|list")
# "how many" must be followed, within three words, by something these metrics count.
_HOW_MANY = re.compile(r"\bhow many\b((?:\W+\w[\w']*){0,3})")
_COUNT_NOUNS = {"policies", "policy", "deals", "deal", "bound", "business", "open", "quotes", "renewals", "renewal"}

# Questions the metrics would answer with a confidently wrong number: left to the model + the user.
_LOST = _words(r"lose|lost|losing")
_AVERAGE = _words(r"average|avg|mean|median|per|ratio|percentage|share")
_QUOTE = _words(r"quote|quoted|quotes")
_PIPELINE_WORDING = _words(r"open|pipeline|not yet bound|sitting")

# "renewal revenue" / "premium from renewals": renewal business, not renewals coming due. Only
# when a revenue or premium word is there and nothing looks forward ("due", "expiring", ...).
_RENEWAL_WORD = _words(r"renewals?")
_FORWARD_RENEWAL = _words(r"due|up for renewal|expir\w*|coming up|upcoming|next")
# A bare "new" next to "renewal(s)" names both kinds of business: show both, never one.
_NEW = _words(r"new(?!\s+(?:york|zealand|jersey|mexico|south\s+wales|hampshire))")
BOTH_BUSINESS = "New business, renewal business, or both?"
_RENEWAL_METRICS = [(p, metric) for p, metric in _INTENTS if metric in ("revenue", "premium")]

# "Net premium" (after reinsurance/commission) isn't in the data; never read it as revenue.
_NET_PREMIUM = _words(r"net\s+premiums?")
NET_PREMIUM = "Net premium isn't in this data. Did you mean written premium or Arbol's revenue?"

# A message starting with one of these continues the previous question even when it has its own intent.
_CONTINUATION = re.compile(r"(?:and|what about|how about|vs|versus|compared to|same for|what if)\b")

# "which broker ..." asks for one member of a field: with a ranking word it is the top 1 by
# that field; without one it is a lookup the metrics can't answer, never a total.
_WHICH_FIELD = re.compile(
    r"\b(?:which|who|what)(?:\W+\w[\w']*){0,3}?\W+"
    r"(broker|client|customer|region|country|line of business|line|lob|product|underwriter)\b"
)
_WHICH_FIELDS = {
    "broker": "broker",
    "client": "client_name",
    "customer": "client_name",
    "region": "region",
    "country": "country",
    "line of business": "line_of_business",
    "line": "line_of_business",
    "lob": "line_of_business",
    "product": "line_of_business",
    "underwriter": "underwriter",
}
_RANKING = _words(r"most|biggest|largest|top|highest|best")
# Metrics a ranking by field can answer (sums and counts per group).
_RANKABLE = ("premium", "revenue", "policies_bound", "pipeline", "renewals_due")
# Rankings sort by the metric's premium/value, so "most deals/quotes/renewals" (a count) isn't ranked.
# With no metric named, a ranking means premium.
_COUNT_THINGS = _words(r"deals?|polic(?:y|ies)|quotes?|renewals?")

# Renewals look forward: "renewals due this quarter" means the rest of it, not the part already past.
_FORWARD = {
    "this_month": periods.rest_of_month,
    "this_quarter": periods.rest_of_quarter,
    "ytd": periods.rest_of_year,
}
# Named periods ("Q4", "October", "2026") that contain the as-of date look forward the same way.
_FORWARD_NAMED = {
    "month": periods.rest_of_month,
    "quarter": periods.rest_of_quarter,
    "year": periods.rest_of_year,
}


def _unknown_terms_message(e: Extracted, question: str, vocab: Vocab) -> str:
    """Name what the data doesn't have and say what it does have, in one or two sentences."""
    names = " or ".join(e.unknown_terms)
    places = [t for t in e.unknown_terms if re.search(rf"\b(?:in|at)\s+(?:the\s+)?{re.escape(t)}", question)]
    if places:
        return (
            f"I can't filter by {names}. The data has region ({', '.join(vocab.regions)}) and country "
            f"({', '.join(vocab.countries)}), but not states or cities."
        )
    if re.search(r"underwr", question.lower()):
        return f"I can't filter by {names}. The underwriters in the data are {', '.join(vocab.underwriters)}."
    return (
        f"I can't filter by {names}. The data has line of business ({', '.join(vocab.lobs)}), region, country, "
        f"and clients, brokers and underwriters by name (for example {vocab.brokers[0]})."
    )


def _decline(e: Extracted, question: str, vocab: Vocab) -> Decline | None:
    for pattern, message in _DECLINES:
        if pattern.search(e.text):
            return Decline(message, [])
    if e.negated:
        return Decline(LEAVE_OUT, [])
    if e.unknown_terms:
        return Decline(_unknown_terms_message(e, question, vocab), [])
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


def _metrics(e: Extracted) -> list[str]:
    """Every metric the question names, in table order."""
    spans: list[tuple[int, int, str]] = []
    for pattern, metric in _INTENTS:
        spans += [(*mt.span(), metric) for mt in pattern.finditer(e.text)]
    if e.top_n == 1:
        spans += [(*mt.span(), "list_policies") for mt in _TOP_ONE_ITEM.finditer(e.text)]
    # a match inside another row's longer match belongs to it ("gross" in "not the gross")
    spans = [(s, t, m) for s, t, m in spans if not any(m2 != m and s2 <= s and t <= t2 for s2, t2, m2 in spans)]
    found = {m for _, _, m in spans}
    if found & set(_COUNTED):
        found.discard("policies_bound")
        if all(_LIST_WORDS.fullmatch(e.text[s:t]) for s, t, m in spans if m == "list_policies"):
            found.discard("list_policies")
    if not found and _GENERIC_PREMIUM.search(e.text):
        found.add("premium")
    return [m for _, m in _INTENTS if m in found]


def _unanswerable_shape(e: Extracted, metrics: list[str]) -> str | None:
    """The reason for wordings every rule would misread: lost business, averages and ratios,
    quotes outside the pipeline, and "how many" of something the metrics don't count."""
    text = e.text
    if _LOST.search(text):
        return "lost"
    if "bind_rate" not in metrics and _AVERAGE.search(GROUP_BY.sub(" ", text)):
        return "average"
    if _QUOTE.search(text) and not _PIPELINE_WORDING.search(text) and "bind_rate" not in metrics:
        return "quote"
    for mt in _HOW_MANY.finditer(text):
        if not set(re.findall(r"\w[\w']*", mt.group(1))) & _COUNT_NOUNS:
            return "count_other"
    return None


def forward_period(metric: str, e: Extracted, as_of: pd.Timestamp):
    """The period a spec for `metric` uses: renewals look forward from the as-of date."""
    if metric == "renewals_due":
        if e.period_key in _FORWARD:
            return _FORWARD[e.period_key](as_of)
        if e.period_key in _FORWARD_NAMED and e.period.start <= as_of <= e.period.end:
            return _FORWARD_NAMED[e.period_key](as_of)
    return e.period


def _followup(previous: QuerySpec, e: Extracted, as_of: pd.Timestamp) -> QuerySpec:
    return replace(
        previous,
        period=forward_period(previous.metric, e, as_of) if e.period is not None else previous.period,
        filters={**previous.filters, **e.filters},
        group_by=e.group_by if e.group_by is not None else previous.group_by,
        top_n=e.top_n if e.top_n is not None else previous.top_n,
        compare_last_year=e.compare_last_year or previous.compare_last_year,
    )


def _business_types(e: Extracted, choices: dict[str, str]) -> Extracted | Clarify:
    """Read new/renewal business: "renewal revenue" filters to renewals; "new and renewal revenue"
    shows each (grouped by business type), or asks when the question already has another breakdown."""
    bt = e.filters.get("business_type")
    new = bool(_NEW.search(e.text)) or bt == "new"
    renewal = bool(_RENEWAL_WORD.search(e.text)) or bt == "renewal"
    if not (new and renewal) or _FORWARD_RENEWAL.search(e.text):
        return _renewal_business(e)
    text = _NEW.sub(" ", _RENEWAL_WORD.sub(" ", e.text))
    if bt is not None:  # extract() took "new business" / "renewal business": keep "business" for the metric
        text += " business"
    filters = {k: v for k, v in e.filters.items() if k != "business_type"}
    e = replace(e, filters=filters, text=text)
    choice = choices.get("business_type")
    if choice in ("new", "renewal"):
        e.filters["business_type"] = choice
    elif choice is None:
        if e.group_by not in (None, "business_type"):
            return Clarify(BOTH_BUSINESS, ["new", "renewal", "both"], "business_type")
        e.group_by = "business_type"
    return e  # "both" with another breakdown: no filter, that breakdown


def _renewal_business(e: Extracted) -> Extracted:
    """Read "renewal(s)" next to a revenue or premium intent as business_type=renewal."""
    text = e.text
    if not _RENEWAL_WORD.search(text) or _FORWARD_RENEWAL.search(text):
        return e
    if not any(p.search(_RENEWAL_WORD.sub(" ", text)) for p, _ in _RENEWAL_METRICS):
        return e
    if e.filters.get("business_type", "renewal") != "renewal":
        return e  # "new" named too: leave it to the competing-metric question
    return replace(e, filters={**e.filters, "business_type": "renewal"}, text=_RENEWAL_WORD.sub(" ", text))


def _forward_period_labels(e: Extracted, as_of: pd.Timestamp) -> Extracted:
    """For a renewals question, label period options with the forward dates that will be used."""
    if "period" not in e.conflicts or not _INTENT_RENEWALS.search(e.text):
        return e
    relabel = {}
    for label, (key, p) in e.period_options.items():
        used = forward_period("renewals_due", replace(e, period=p, period_key=key), as_of)
        relabel[label] = f"{label.split(' (')[0]} ({used.label.split(' (')[-1]}" if " (" in used.label else used.label
    return replace(
        e,
        conflicts={**e.conflicts, "period": [relabel.get(o, o) for o in e.conflicts["period"]]},
        period_options={relabel[lb]: v for lb, v in e.period_options.items()},
    )


def _apply_choices(e: Extracted, choices: dict[str, str]) -> Extracted | None:
    """Settle the clarifying questions the user answered: each choice must be one of the values
    the extraction itself found ambiguous, else None (the choice can't be applied safely)."""
    e = replace(e, filters=dict(e.filters), conflicts=dict(e.conflicts))
    for fld, option in choices.items():
        if fld in ("metric", "business_type"):
            continue  # applied in read() / _business_types(), where they are matched
        if fld == "client_name" and option in e.client_candidates:
            e.filters["client_name"], e.client_candidates = option, []
        elif fld == "period" and "period" in e.conflicts and option in e.period_options:
            e.period_key, e.period = e.period_options[option]
            del e.conflicts["period"]
        elif fld == "group_by" and option in e.conflicts.get("group_by", []):
            e.group_by = option
            del e.conflicts["group_by"]
            if e.top_n is None and option in ("client_name", "broker") and TOP_WORD.search(e.text):
                e.top_n = 10  # the same rule extract() applies to "top clients" / "biggest brokers"
        elif fld in FILTER_FIELDS and option in e.conflicts.get(fld, []):
            e.filters[fld] = option
            del e.conflicts[fld]
        else:
            return None
    return e


def read(
    question: str,
    vocab: Vocab,
    as_of: pd.Timestamp,
    previous: QuerySpec | None = None,
    choices: dict[str, str] | None = None,
) -> Result:
    """`choices` answers earlier clarifying questions about this question (field -> chosen value)."""
    choices = choices or {}
    e = extract(question, vocab, as_of)
    both_business: Clarify | None = None
    business = _business_types(e, choices)
    if isinstance(business, Clarify):
        both_business = business  # asked after the declines and other clarifying questions
    else:
        e = business
    e = _forward_period_labels(e, as_of)
    if choices:
        chosen = _apply_choices(e, choices)
        if chosen is None:
            return Decline(CHOICE_NOT_APPLIED, [])
        e = chosen
    if declined := _decline(e, question, vocab):
        return declined
    which = _WHICH_FIELD.search(e.text)
    ranking = bool(which and _RANKING.search(e.text))
    if which and not ranking and e.group_by is None:
        return Unknown(e, "lookup")  # "which broker handles X": a lookup, not a number
    if clarify := _clarify(e):
        return clarify
    if both_business is not None:
        return both_business

    net_premium = bool(_NET_PREMIUM.search(e.text))
    if net_premium and "metric" not in choices:
        return Clarify(NET_PREMIUM, ["premium", "revenue"], "metric")
    metrics = _metrics(e)
    if shape := _unanswerable_shape(e, metrics):
        return Unknown(e, shape)
    if "metric" in choices:
        offered = ["premium", "revenue"] if net_premium else metrics
        if len(offered) < 2 or choices["metric"] not in offered:
            return Decline(CHOICE_NOT_APPLIED, [])
        metrics = [choices["metric"]]
    if len(metrics) > 1:
        return Clarify("Which did you mean?", metrics, "metric")

    metric = metrics[0] if metrics else None
    group_by, top_n = e.group_by, e.top_n
    if ranking:
        field = _WHICH_FIELDS[which.group(1)]
        if metric is None:
            metric = "premium"
        if metric not in _RANKABLE or group_by not in (None, field) or _COUNT_THINGS.search(e.text):
            return Unknown(e, "rank_other")
        group_by, top_n = field, top_n or 1
    if metric is not None:
        spec = QuerySpec(
            metric,
            period=forward_period(metric, e, as_of),
            filters=dict(e.filters),
            group_by=group_by,
            top_n=top_n,
            compare_last_year=e.compare_last_year,
        )
        followup = previous is not None and bool(_CONTINUATION.match(question.strip().lower()))
        if followup:  # keep the previous filters and period unless this message names its own
            spec.filters = {**previous.filters, **e.filters}
            if e.period is None:
                spec.period = previous.period
    elif previous is not None and _adds_something(e):
        spec, followup = _followup(previous, e, as_of), True
    else:  # nothing new to apply ("what's the weather"): never re-answer the previous question
        return Unknown(e, "no_intent")

    try:  # the spec rules run() enforces too (plan breakdowns, past pipeline, comparisons)
        check_spec(spec, as_of)
    except Unanswerable as err:
        return Decline(str(err), [])
    return Read(spec, followup)


def _adds_something(e: Extracted) -> bool:
    """Whether a message without a metric changes the previous question at all."""
    return bool(e.filters or e.period is not None or e.group_by or e.top_n or e.compare_last_year)
