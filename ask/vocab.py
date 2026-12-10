"""Pull filters, period, grouping and top N out of a question using closed vocabularies.

Rules, not a model: every filter value comes from a list built from the data, and a
phrase only matches as whole words. When a question names something that could be
several things (a partial client name, two regions), no filter is set; the candidates
or conflicting values are returned so the reader can ask instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from ask import periods
from ask.spec import Period
from metrics import REGION_MAP

OUT_OF_RANGE = "The data starts in January 2024."
TREND_START = pd.Timestamp("2025-01-01")


@dataclass
class Vocab:
    lobs: list[str]
    regions: list[str]
    countries: list[str]
    brokers: list[str]
    clients: list[str]
    underwriters: list[str]

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> Vocab:
        def values(col: str) -> list[str]:
            return sorted(str(v) for v in df[col].dropna().unique())

        return cls(
            lobs=values("line_of_business"),
            regions=values("region"),
            countries=values("country"),
            brokers=values("broker"),
            clients=values("client_name"),
            underwriters=values("underwriter"),
        )


@dataclass
class Extracted:
    filters: dict[str, str]
    period: Period | None
    forecast: bool
    group_by: str | None
    top_n: int | None
    compare_last_year: bool
    client_candidates: list[str]
    text: str
    out_of_range: str | None = None
    period_key: str | None = None
    # field -> distinct values named in one question; that filter is left unset
    conflicts: dict[str, list[str]] = field(default_factory=dict)


def _words(pattern: str, flags: int = 0) -> re.Pattern:
    """Whole-word match: no word character directly before or after."""
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", flags)


def _phrase(name: str) -> str:
    return r"\s+".join(re.escape(w) for w in name.lower().split())


# --- synonyms -------------------------------------------------------------------

_REGION_SYNONYMS = {k.lower(): v for k, v in REGION_MAP.items() if k != "US"} | {
    "usa": "US",
    "united states": "US",
    "latin america": "LATAM",
    "asia pacific": "APAC",
    "asia": "APAC",
    "europe": "EMEA",
}
_US_CASE_SENSITIVE = _words(r"US|U\.S\.")

_LOB_SYNONYMS = {
    "hospitality & events": "Hospitality & Events",
    "hospitality and events": "Hospitality & Events",
    "hospitality": "Hospitality & Events",
    "events": "Hospitality & Events",
    "agriculture": "Agriculture",
    "agri": "Agriculture",
    "ag": "Agriculture",
    "energy": "Energy",
    "renewables": "Renewables",
    "renewable": "Renewables",
    "construction": "Construction",
    "catastrophe": "Catastrophe",
    "cat": "Catastrophe",
}

_BUSINESS_TYPE = [
    (_words(r"new\s+business"), "new"),
    (_words(r"renewal\s+(?:business|premium)"), "renewal"),
]
_COMPARISON = _words(
    r"vs\.?\s+last\s+year|versus\s+last\s+year|compared\s+to\s+last\s+year|vs\.?\s+ly|yoy|year\s+over\s+year"
)

# Words that never make a client-name run on their own.
_STOP = set(
    "a an the of and or with for in on at to from by per about we us our you your i me my it "
    "how much many what what's whats who who's which is are was were be been do did does done "
    "have has had this that these those last next past year month quarter week days ytd "
    "premium business policies policy deals deal clients client brokers broker total".split()
)
_IGNORE = _STOP | {w for k in _REGION_SYNONYMS for w in k.split()} | {w for k in _LOB_SYNONYMS for w in k.split()}
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|&")

# --- periods ----------------------------------------------------------------------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9,
    "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_YEAR = r"(20\d\d)"
_FORECAST = _words(r"next\s+(?:month|quarter|year)|will\s+we|forecast(?:s|ed|ing)?")
_TREND = _words(r"getting\s+(?:better|worse)(?:\s+or\s+(?:better|worse))?|trend(?:s|ing)?|over\s+time")

_NUMBER_WORDS = {
    w: i + 1
    for i, w in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen twenty".split()
    )
}
_GROUP_BY = _words(
    r"(?:by|per)\s+(?:the\s+)?(regions?|countr(?:y|ies)|lines?\s+of\s+business|lobs?|lines?|products?|brokers?"
    r"|clients?|customers?|underwriters?|business\s+type|months?|quarters?)"
)
_GROUP_NOUNS = [
    (_words(r"clients|customers"), "client_name"),
    (_words(r"brokers|who's\s+sending|who\s+is\s+sending|who\s+sends"), "broker"),
]
_TOP_N = _words(rf"(?:top|biggest|largest)\s+(\d+|{'|'.join(_NUMBER_WORDS)})")
_TOP_ONE = _words(r"(?:biggest|largest)\s+(?:deal|policy)")
_TOP_WORD = _words(r"top|biggest|largest")


def _group_field(word: str) -> str:
    word = word.split()[0]
    for prefix, name in [
        ("region", "region"),
        ("countr", "country"),
        ("line", "line_of_business"),
        ("lob", "line_of_business"),
        ("product", "line_of_business"),
        ("broker", "broker"),
        ("client", "client_name"),
        ("customer", "client_name"),
        ("underwriter", "underwriter"),
        ("business", "business_type"),
        ("month", "month"),
        ("quarter", "quarter"),
    ]:
        if word.startswith(prefix):
            return name
    raise AssertionError(word)  # unreachable: _GROUP_BY only captures the words above


class _Question:
    """The question as character arrays, so matched spans can be consumed in place.

    `lower`/`orig` have consumed spans replaced by NUL (a non-word, non-space character,
    so later patterns can neither match inside nor across them). `text` is the output
    text: only spans removed on purpose are blanked there.
    """

    def __init__(self, question: str) -> None:
        q = " ".join(question.replace("’", "'").split())
        self.orig = list(q)
        self.lower = [c.lower() if len(c.lower()) == 1 else c for c in q]
        self.text = list(self.lower)

    def consume(self, start: int, end: int, remove: bool = False) -> None:
        for i in range(start, end):
            self.lower[i] = self.orig[i] = "\x00"
            if remove:
                self.text[i] = " "

    def take(self, pattern: re.Pattern, remove: bool = False, case_sensitive: bool = False) -> list[re.Match]:
        source = "".join(self.orig if case_sensitive else self.lower)
        matches = list(pattern.finditer(source))
        for mt in matches:
            self.consume(*mt.span(), remove=remove)
        return matches

    def output_text(self) -> str:
        return " ".join("".join(self.text).split())


class _Found:
    """Values seen per filter field, in order, without duplicates."""

    def __init__(self) -> None:
        self.values: dict[str, list[str]] = {}

    def add(self, fld: str, value: str) -> None:
        seen = self.values.setdefault(fld, [])
        if value not in seen:
            seen.append(value)

    def resolve(self) -> tuple[dict[str, str], dict[str, list[str]]]:
        filters = {k: v[0] for k, v in self.values.items() if len(v) == 1}
        conflicts = {k: v for k, v in self.values.items() if len(v) > 1}
        return filters, conflicts


def _match_names(q: _Question, found: _Found, fld: str, names: dict[str, str], remove: bool = False) -> None:
    """Match lowercase phrases (longest first) and record their canonical values."""
    for phrase in sorted(names, key=len, reverse=True):
        if q.take(_words(_phrase(phrase)), remove=remove):
            found.add(fld, names[phrase])


def _client_candidates(q: _Question, clients: list[str]) -> list[str]:
    """Clients containing any run of >=2 adjacent question words, except runs of only
    stop / region / line-of-business words. Matched runs are consumed so their words
    don't also become filters (the "energy" in "energy trading" is not a line)."""
    ngrams: dict[tuple[str, ...], set[str]] = {}
    for client in clients:
        toks = _TOKEN.findall(client.lower())
        for i in range(len(toks)):
            for j in range(i + 2, len(toks) + 1):
                ngrams.setdefault(tuple(toks[i:j]), set()).add(client)

    source = "".join(q.lower)
    segments: list[list[re.Match]] = []
    prev_end = None
    for mt in _TOKEN.finditer(source):
        if prev_end is None or source[prev_end : mt.start()].strip(" "):
            segments.append([])
        segments[-1].append(mt)
        prev_end = mt.end()

    found: set[str] = set()
    spans: list[tuple[int, int]] = []
    for seg in segments:
        words = [mt.group() for mt in seg]
        for i in range(len(words)):
            for j in range(i + 2, len(words) + 1):
                run = tuple(words[i:j])
                if all(w in _IGNORE for w in run):
                    continue
                if run in ngrams:
                    found |= ngrams[run]
                    spans.append((seg[i].start(), seg[j - 1].end()))
    for start, end in spans:
        q.consume(start, end)
    return sorted(found)


def _periods(q: _Question, as_of: pd.Timestamp) -> tuple[list[tuple[str, Period]], bool, bool]:
    """Return (named periods, forecast, out_of_range)."""
    found: list[tuple[str, Period]] = []
    state = {"forecast": False, "out_of_range": False}

    def named(key: str, build: Callable[[], Period], year: int | None = None) -> None:
        if year is not None and year < periods.DATA_START.year:
            state["out_of_range"] = True
            return
        try:
            found.append((key, build()))
        except ValueError:  # the period hasn't started as of the data date
            state["forecast"] = True

    if q.take(_FORECAST):
        state["forecast"] = True

    simple: list[tuple[str, str, Callable[[], Period]]] = [
        (
            "rest_of_year",
            r"rest\s+of\s+(?:the|this)\s+year|(?:before|by)\s+(?:the\s+)?(?:year[\s-]end|end\s+of\s+(?:the\s+)?year)",
            lambda: periods.rest_of_year(as_of),
        ),
        ("rest_of_quarter", r"rest\s+of\s+(?:the|this)\s+quarter", lambda: periods.rest_of_quarter(as_of)),
        ("rest_of_month", r"rest\s+of\s+(?:the|this)\s+month", lambda: periods.rest_of_month(as_of)),
        ("last_days", r"(?:last|past|this)\s+week", lambda: periods.last_days(as_of, 7)),
        ("this_month", r"this\s+month", lambda: periods.this_month(as_of)),
        ("last_month", r"last\s+month", lambda: periods.last_month(as_of)),
        ("this_quarter", r"this\s+quarter", lambda: periods.this_quarter(as_of)),
        ("last_quarter", r"last\s+quarter", lambda: periods.last_quarter(as_of)),
        ("year", r"last\s+year", lambda: periods.year(as_of, as_of.year - 1)),
        ("ytd", r"ytd|year\s+to\s+date|for\s+the\s+year|this\s+year", lambda: periods.ytd(as_of)),
        ("all_time", r"all[\s-]time|ever|in\s+total", lambda: periods.all_time(as_of)),
    ]
    for key, pattern, build in simple:
        if q.take(_words(pattern)):
            named(key, build)

    for mt in q.take(_words(r"next\s+(\d+)\s+days")):
        named("next_days", lambda n=int(mt.group(1)): periods.next_days(as_of, n))
    for mt in q.take(_words(r"(?:last|past)\s+(\d+)\s+days")):
        named("last_days", lambda n=int(mt.group(1)): periods.last_days(as_of, n))

    for mt in q.take(_words(rf"q([1-4])(?:\s+{_YEAR})?")):
        qn, y = int(mt.group(1)), int(mt.group(2)) if mt.group(2) else None
        named("quarter", lambda qn=qn, y=y: periods.quarter(as_of, qn, y), y)

    # "may" is a month only with a year or after in/for/during/of/since ("may I see ..." is not).
    may = rf"(?:(?<=in\s)|(?<=for\s)|(?<=during\s)|(?<=of\s)|(?<=since\s))may(?:\s+{_YEAR})?|may\s+{_YEAR}"
    for mt in q.take(_words(rf"({_MONTH_NAMES})(?:\s+{_YEAR})?|{may}")):
        if mt.group(1):
            mn, y = _MONTHS[mt.group(1)], mt.group(2)
        else:
            mn, y = 5, mt.group(3) or mt.group(4)
        y = int(y) if y else None
        named("month", lambda mn=mn, y=y: periods.month(as_of, mn, y), y)

    for mt in q.take(_words(_YEAR)):
        y = int(mt.group(1))
        named("year", lambda y=y: periods.year(as_of, y), y)

    return found, state["forecast"], state["out_of_range"]


def extract(question: str, vocab: Vocab, as_of: pd.Timestamp) -> Extracted:
    q = _Question(question)
    found = _Found()

    # (1) full client names, longest first; (2) broker full names. Both removed from text.
    _match_names(q, found, "client_name", {c.lower(): c for c in vocab.clients}, remove=True)
    _match_names(q, found, "broker", {b.lower(): b for b in vocab.brokers}, remove=True)

    # (3) underwriters by surname (or "A. Gupta").
    for uw in vocab.underwriters:
        *initials, surname = uw.split()
        prefix = rf"(?:{_phrase(' '.join(initials))}\s*)?" if initials else ""
        if q.take(_words(prefix + re.escape(surname.lower()))):
            found.add("underwriter", uw)

    # (4) comparison phrases, removed.
    compare_last_year = bool(q.take(_COMPARISON, remove=True))

    # Partial client names: only when no full name matched.
    candidates = [] if "client_name" in found.values else _client_candidates(q, vocab.clients)

    # (5) regions, countries, lines of business, business type.
    if q.take(_US_CASE_SENSITIVE, case_sensitive=True):
        found.add("region", "US")
    _match_names(q, found, "region", _REGION_SYNONYMS)
    _match_names(q, found, "country", {c.lower(): c for c in vocab.countries})
    lobs = {k: v for k, v in _LOB_SYNONYMS.items() if v in vocab.lobs} | {lob.lower(): lob for lob in vocab.lobs}
    _match_names(q, found, "line_of_business", lobs)
    for pattern, value in _BUSINESS_TYPE:
        if q.take(pattern, remove=True):
            found.add("business_type", value)

    filters, conflicts = found.resolve()

    # (6) periods.
    named, forecast, out_of_range = _periods(q, as_of)
    period: Period | None = None
    period_key: str | None = None
    distinct = {(p.start, p.end): (k, p) for k, p in named}
    if out_of_range or forecast:
        pass
    elif len(distinct) == 1:
        period_key, period = next(iter(distinct.values()))
    elif len(distinct) > 1:
        conflicts["period"] = [p.label for _, p in distinct.values()]

    # (7) grouping and top N.
    source = "".join(q.lower)
    by = list(dict.fromkeys(_group_field(mt.group(1)) for mt in _GROUP_BY.finditer(source)))
    nouns = [fld for pattern, fld in _GROUP_NOUNS if pattern.search(source)]
    group_by: str | None = None
    for options in (by, nouns):
        if len(options) == 1:
            group_by = options[0]
        elif len(options) > 1:
            conflicts["group_by"] = options
        if options:
            break
    if _TREND.search(source):
        if group_by is None and "group_by" not in conflicts:
            group_by = "quarter"
        if period is None and not (forecast or out_of_range or "period" in conflicts):
            period_key = "trend"
            period = periods._make("since Jan 1, 2025", TREND_START, as_of)

    top_n: int | None = None
    if mt := _TOP_N.search(source):
        n = mt.group(1)
        top_n = int(n) if n.isdigit() else _NUMBER_WORDS[n]
    elif _TOP_ONE.search(source):
        top_n = 1
    elif group_by in ("client_name", "broker") and _TOP_WORD.search(source):
        top_n = 10

    return Extracted(
        filters=filters,
        period=period,
        forecast=forecast,
        group_by=group_by,
        top_n=top_n,
        compare_last_year=compare_last_year,
        client_candidates=candidates,
        text=q.output_text(),
        out_of_range=OUT_OF_RANGE if out_of_range else None,
        period_key=period_key,
        conflicts=conflicts,
    )
