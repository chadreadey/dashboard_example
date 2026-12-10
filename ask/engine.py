"""The one call the Ask box makes: question in, answer / decline / clarifying question / confirm out.

A wrong number is worse than no answer. Rule reads run straight away; a model guess is
only ever offered back as a spec for the user to confirm, after the same safety rules a
rule read goes through (renewals look forward, plan only by line of business, nothing
ambiguous). Only `Unanswerable` from the queries and `ValueError` from building a spec
are turned into declines; anything else is a bug and raises.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Literal

import pandas as pd

import metrics as m
from ask import llm, periods
from ask.queries import FIELD_WORDS, GROUP_WORDS, Answer, Unanswerable, run
from ask.reader import CHOICE_NOT_APPLIED, Clarify, Decline, Read, Result, Unknown, forward_period, read
from ask.spec import QuerySpec
from ask.vocab import Extracted, Vocab

BLANK = "Type a question about premium, revenue, bind rate, pipeline, plan or renewals."
UNSUPPORTED = "I can't answer that from this data."
CHOICE_DECLINE = CHOICE_NOT_APPLIED
GENERIC_DECLINE = 'I couldn\'t read that question. Try something like "GWP this year" or "biggest clients in APAC".'

# Shapes the reader names because no metric answers them: declined, never guessed.
REASON_DECLINES = {
    "average": "I can give totals, counts and rankings, but not averages, ratios or shares yet.",
    "lost": "Lost business isn't tracked in this data.",
    "lookup": "I can rank brokers, clients or regions, but not look up who handles a particular account. "
    'Try "top brokers in LATAM".',
    "count_other": 'I can count policies bound, not clients or brokers. Try "how many policies did we bind '
    'this year" or "top clients this year".',
    "quote": 'I can show open quotes (pipeline) or the bind rate. Try "what\'s in pipeline" or "bind rate this year".',
    "rank_other": 'I can rank by premium or revenue, not by number of deals or quotes, or by bind rate. Try "top '
    'brokers this year".',
}

# Say what kind of number it is, so "Total GWP" for an average question is visibly wrong.
_METRIC_WORDS = {
    "premium": "Total GWP",
    "revenue": "Total Arbol revenue",
    "policies_bound": "Number of policies bound",
    "list_policies": "List of bound policies",
    "bind_rate": "Bind rate",
    "pipeline": "Total open pipeline",
    "renewals_due": "Total premium of renewals due",
    "plan_vs_actual": "Total GWP vs plan",
}


# Readable names for clarify options and fields, so no raw key ("plan_vs_actual") reaches the screen.
METRIC_LABELS = {
    "premium": "written premium (GWP)",
    "revenue": "Arbol revenue",
    "policies_bound": "number of policies bound",
    "list_policies": "list of bound policies",
    "bind_rate": "bind rate",
    "pipeline": "open pipeline",
    "renewals_due": "renewals due",
    "plan_vs_actual": "plan vs actual",
}


def option_label(field: str | None, option: str) -> str:
    """How a clarify option is shown: metric and breakdown keys in words, data values as they are."""
    if field == "metric":
        return METRIC_LABELS.get(option, option.replace("_", " "))
    if field == "group_by":
        return GROUP_WORDS.get(option, option.replace("_", " "))
    return option


@dataclass
class Session:
    df: pd.DataFrame
    as_of: pd.Timestamp
    vocab: Vocab
    plan: pd.DataFrame
    previous: QuerySpec | None = None
    classify: Callable[[str], str | None] = llm.classify

    @classmethod
    def load(cls) -> Session:
        raw = m.load_raw()
        df = m.clean(raw)
        return cls(df=df, as_of=m.as_of_date(raw), vocab=Vocab.from_df(df), plan=m.load_plan())


@dataclass
class Response:
    kind: Literal["answer", "decline", "clarify", "confirm"]
    message: str
    spec: QuerySpec | None = None
    answer: Answer | None = None
    options: list[str] = dataclasses.field(default_factory=list)
    field: str | None = None  # for a clarify: what the options are values of ("region", "metric", ...)
    # for a clarify reached through choose(): the choices already made, to pass back with the next one
    chosen: dict[str, str] = dataclasses.field(default_factory=dict)


def _run(spec: QuerySpec, session: Session) -> Response:
    try:
        answer = run(spec, session.df, session.as_of, session.plan)
    except Unanswerable as err:
        return Response("decline", str(err))
    session.previous = spec
    return Response("answer", answer.headline, spec=spec, answer=answer)


def _describe(spec: QuerySpec, as_of: pd.Timestamp) -> str:
    """The whole spec in plain words, so the user sees exactly what they are agreeing to."""
    period = spec.period or periods.default_for(spec.metric, as_of)
    parts = [_METRIC_WORDS[spec.metric], period.label if period else "all open quotes"]
    for key, value in spec.filters.items():
        word = FIELD_WORDS[key]
        parts.append(f"{word[0].upper()}{word[1:]}: {value}")
    if spec.group_by is not None:
        parts.append(f"by {GROUP_WORDS[spec.group_by]}")
    if spec.top_n is not None:
        parts.append(f"top {spec.top_n}")
    if spec.compare_last_year:
        parts.append("vs last year")
    return ", ".join(parts)


def _guess(question: str, e: Extracted, session: Session) -> Response:
    """Ask the model which metric a "no_intent" question is about; offer that spec to confirm."""
    # The reader settles these before Unknown; if one gets here, a guess would hide it.
    if e.client_candidates or e.conflicts or e.unparsed_period or e.out_of_range or e.forecast:
        return Response("decline", GENERIC_DECLINE)
    metric = session.classify(question)
    if metric is None:
        return Response("decline", GENERIC_DECLINE)
    if metric == "unsupported":
        return Response("decline", UNSUPPORTED)
    try:
        spec = QuerySpec(
            metric,
            period=forward_period(metric, e, session.as_of),
            filters=dict(e.filters),
            group_by=e.group_by,
            top_n=e.top_n,
            compare_last_year=e.compare_last_year,
        )
    except ValueError:
        return Response("decline", GENERIC_DECLINE)
    try:  # dry run, result discarded: only offer what can be answered (plan filters, periods)
        run(spec, session.df, session.as_of, session.plan)
    except Unanswerable as err:
        return Response("decline", str(err))
    return Response("confirm", f"I read this as: {_describe(spec, session.as_of)}. Is that right?", spec=spec)


def respond(question: str, session: Session) -> Response:
    if not question.strip():
        return Response("decline", BLANK)
    result = read(question, session.vocab, session.as_of, session.previous)
    return _handle(question, result, session)


def choose(
    question: str, field: str, option: str, session: Session, chosen: dict[str, str] | None = None
) -> Response:
    """Answer a clarifying question: re-read `question` with `field` forced to `option`.

    The option must be one the reader offered for that field (given the earlier `chosen`
    answers); anything else declines. The result goes through the same path as respond():
    answers run, Unanswerable declines, a model guess still needs confirming.
    """
    chosen = dict(chosen or {})
    asked = read(question, session.vocab, session.as_of, session.previous, chosen)
    if not (isinstance(asked, Clarify) and asked.field == field and option in asked.options):
        return Response("decline", CHOICE_DECLINE)
    chosen[field] = option
    result = read(question, session.vocab, session.as_of, session.previous, chosen)
    response = _handle(question, result, session)
    if response.kind == "clarify":
        response.chosen = chosen
    return response


def _handle(question: str, result: Result, session: Session) -> Response:
    if isinstance(result, Read):
        return _run(result.spec, session)
    if isinstance(result, Decline):
        return Response("decline", result.message, options=list(result.suggestions))
    if isinstance(result, Clarify):
        return Response("clarify", result.message, options=list(result.options), field=result.field)
    if isinstance(result, Unknown):
        if result.reason != "no_intent":
            return Response("decline", REASON_DECLINES[result.reason])
        return _guess(question, result.extracted, session)
    raise TypeError(f"unexpected reader result: {result!r}")


def confirm(spec: QuerySpec, session: Session) -> Response:
    """Run a spec the user confirmed."""
    return _run(spec, session)
