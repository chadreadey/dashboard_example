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
    # a time phrase the rules can't turn into a period ("last 6 months", "H1"); period is None
    unparsed_period: str | None = None
    # for a period conflict: each named period's label -> (period key, Period), so a choice can apply it
    period_options: dict[str, tuple[str, Period]] = field(default_factory=dict)
    # a negator ("not", "non-", "but", "ex", ...) just before a filter value: a group left out
    negated: bool = False
    # names and places the data doesn't have ("New York", "Marine"), in question order
    unknown_terms: list[str] = field(default_factory=list)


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
# lowercase "us" is the region only right after "in" / "in the" ("who's sending us" is not)
_IN_THE_US = _words(r"in\s+(?:the\s+)?us")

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
    # "renewal premium": only "renewal" is taken, so "premium" stays to name the metric
    (_words(r"renewal\s+business|renewal(?=\s+premium)"), "renewal"),
]
_YEAR = r"(20\d\d)"
# group 1: a named year ("vs 2025"); comparison is only last year, any other year is a period conflict
_COMPARISON = _words(
    r"(?:vs\.?|versus|compar(?:e|ed|ing)\s+(?:to|with)|against|relative\s+to)\s+(?:the\s+same\s+period\s+)?"
    rf"(?:last\s+year|ly|{_YEAR})|yoy|year\s+over\s+year"
)
# "direct written premium" is the insurance metric, not the Direct broker
_NOT_DIRECT_WRITTEN = r"(?!\s+(?:written|premium\s+written))"

# Words that never make a client-name reference on their own: stop words, and words the
# period, group, comparison and metric rules use.
_STOP = set(
    "a an the of and or with for in on at to from by per about we us our you your i me my it "
    "how much many what what's whats who who's which is are was were be been do did does done "
    "have has had this that these those last next past year years month months quarter quarters "
    "week weeks day days half h1 h2 first second ytd ever time trend better worse getting over rest end "
    "before after since during ago today vs versus compare compared comparing against relative ly yoy "
    "region regions country countries line lines lob product products type underwriter underwriters "
    "premium gwp revenue business policies policy deals deal clients client customers customer brokers "
    "broker plan pipeline renewals renewal renew renews quotes quote rate bind bound written write wrote "
    "closed open budget gross net actual arbol loss ratio claims sitting coming up sending sent sends "
    "tracking behind far ahead most top biggest largest show give tell list total new same thing just ok "
    "so why where when there".split()
)
_STOP |= {m.lower() for m in pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%B")}
_IGNORE = _STOP | {w for k in _REGION_SYNONYMS for w in k.split()} | {w for k in _LOB_SYNONYMS for w in k.split()}
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|&")

# --- periods ----------------------------------------------------------------------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9,
    "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_FORECAST = _words(r"next\s+(?:month|quarter|year)|will\s+we|forecast(?:s|ed|ing)?")
_TREND = _words(r"getting\s+(?:better|worse)(?:\s+or\s+(?:better|worse))?|trend(?:s|ing)?|over\s+time")

_NUMBER_WORDS = {
    w: i + 1
    for i, w in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen twenty".split()
    )
}
_N = rf"(\d+|{'|'.join(_NUMBER_WORDS)})"
# Recognised as time periods, but not ones the queries support: reported, never guessed.
_UNSUPPORTED_PERIOD = _words(
    rf"(?:last|past|next)\s+{_N}\s+(?:months?|quarters?|years?)|h[12](?:\s+{_YEAR})?"
    rf"|(?:first|second|1st|2nd)\s+half(?:\s+of(?:\s+(?:the|this|last)\s+year|\s+{_YEAR})|\s+{_YEAR})?"
)
# Any of these left over after every rule ran means a time phrase nobody read.
_TIME_WORD = _words(r"days?|weeks?|months?|quarters?|years?|half|h1|h2")


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUMBER_WORDS[s]


_GROUP_WORD = (
    r"regions?|countr(?:y|ies)|lines?\s+of\s+business|lobs?|lines?|products?|brokers?"
    r"|clients?|customers?|underwriters?|business\s+type|months?|quarters?"
)
# "by region", and a second breakdown joined to it ("by region and broker"): group 2
GROUP_BY = _words(
    rf"(?:by|per)\s+(?:the\s+)?({_GROUP_WORD})"
    rf"(?:\s*(?:,|and|or|&|vs\.?|versus)\s*(?:(?:by|per)\s+)?(?:the\s+)?({_GROUP_WORD}))?"
)
_GROUP_NOUNS = [
    (_words(r"clients|customers"), "client_name"),
    (_words(r"brokers|who's\s+sending|who\s+is\s+sending|who\s+sends"), "broker"),
]
_TOP_N = _words(rf"(?:top|biggest|largest)\s+(\d+|{'|'.join(_NUMBER_WORDS)})")
_TOP_ONE = _words(r"(?:biggest|largest)\s+(?:deal|policy)")
TOP_WORD = _words(r"top|biggest|largest")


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
    raise AssertionError(word)  # unreachable: GROUP_BY only captures the words above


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
        self.full = "".join(self.lower)  # never consumed; for quoting phrases back

    def phrase_around(self, pos: int) -> str:
        """The word at `pos` with up to two words before and one after."""
        words = list(re.finditer(r"\S+", self.full))
        i = next(k for k, w in enumerate(words) if w.start() <= pos < w.end())
        return " ".join(w.group() for w in words[max(0, i - 2) : i + 2]).strip("?.,!;:")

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
        self.spans: list[tuple[int, int]] = []  # where each value was named, for the negation check

    def add(self, fld: str, value: str, matches: list[re.Match] = ()) -> None:
        self.spans += [mt.span() for mt in matches]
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
        if matches := q.take(_words(_phrase(phrase)), remove=remove):
            found.add(fld, names[phrase], matches)


def _client_candidates(q: _Question, vocab: Vocab) -> tuple[list[str], list[tuple[int, int]]]:
    """Clients containing any run of adjacent question words, except runs made only of
    words other rules own (stop, region, country, line, broker, underwriter, period, group,
    metric words). Single words count only when not part of a matched longer run ("gulf"
    in "Gulf Coast" adds nothing beyond the run). Matched words are consumed so they
    don't also become filters (the "energy" in "energy trading" is not a line). Returns the
    candidates and the spans they were matched at."""
    ignore = set(_IGNORE)
    for name in vocab.countries + vocab.brokers + vocab.underwriters:
        ignore |= set(_TOKEN.findall(name.lower()))
    ngrams: dict[tuple[str, ...], set[str]] = {}
    for client in vocab.clients:
        toks = _TOKEN.findall(client.lower())
        for i in range(len(toks)):
            for j in range(i + 1, len(toks) + 1):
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
        in_run = [False] * len(words)
        for i in range(len(words)):
            for j in range(i + 2, len(words) + 1):
                run = tuple(words[i:j])
                if all(w in ignore for w in run):
                    continue
                if run in ngrams:
                    found |= ngrams[run]
                    spans.append((seg[i].start(), seg[j - 1].end()))
                    in_run[i:j] = [True] * (j - i)
        for i, w in enumerate(words):
            if not in_run[i] and w not in ignore and (w,) in ngrams:
                found |= ngrams[(w,)]
                spans.append(seg[i].span())
    for start, end in spans:
        q.consume(start, end)
    return sorted(found), spans


def _periods(q: _Question, as_of: pd.Timestamp) -> tuple[list[tuple[str, Period]], bool, bool, list[str]]:
    """Return (named periods, forecast, out_of_range, unsupported period phrases)."""
    found: list[tuple[str, Period]] = []
    state = {"forecast": False, "out_of_range": False}
    unsupported = [mt.group() for mt in q.take(_UNSUPPORTED_PERIOD)]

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
        ("next_days", r"next\s+week", lambda: periods.next_days(as_of, 7)),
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

    for direction, key, build in [
        ("next", "next_days", periods.next_days),
        ("(?:last|past)", "last_days", periods.last_days),
    ]:
        for mt in q.take(_words(rf"{direction}\s+{_N}\s+(days?|weeks?)")):
            n = _num(mt.group(1)) * (7 if mt.group(2).startswith("week") else 1)
            named(key, lambda n=n, build=build: build(as_of, n))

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

    return found, state["forecast"], state["out_of_range"], unsupported


# --- negation and unknown terms --------------------------------------------------------

# A negator within three words before a filter value leaves that group out ("not including
# Energy"). "but", "less", "minus", "ex" and "no" negate only directly before it ("all lines
# but Energy"), so "ok but just APAC" still means APAC.
_NEGATOR = re.compile(r"not|non|excl\w*|except(?:ing)?|without|\w+n't|isnt|arent|wasnt|dont|doesnt|didnt")
_NEGATOR_NEXT_TO = re.compile(r"but|less|minus|ex|no")
_NEG_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _negated(q: _Question, spans: list[tuple[int, int]]) -> bool:
    for start, _ in spans:
        before = _NEG_TOKEN.findall(q.full[:start])[-3:]
        if any(_NEGATOR.fullmatch(w) for w in before) or (before and _NEGATOR_NEXT_TO.fullmatch(before[-1])):
            return True
    return False


# Words that are never a name or place on their own, beyond _STOP: the reader's intent and
# decline words, negators, and plain question English. A capitalised word outside these that
# no rule read is something the data doesn't have.
_KNOWN = (
    _STOP
    | set(_NUMBER_WORDS)
    | set(
        "target targets conversion hit hits quoted sitting expiring expire expires expiry expired gross keep "
        "cut closed close list listed loss losses claim profit profits margin margins commission commissions "
        "brokerage fee fees excluding exclude excluded except outside other than apart besides without average "
        "avg mean median ratio percentage percent share lose lost losing due upcoming coming net highest lowest "
        "best worst least more fewer less minus ex excl non not no yes including include includes included "
        "can could would should will shall may might must please hey hi hello okay thanks thank also then now "
        "give show tell get got pull break down compare let let's need want know see look looking much many "
        "all each every any some both either neither only really quick quickly roughly approximately exactly "
        "overall altogether combined general particular whole entire doing going right currently current "
        "latest recent recently today yesterday is isn't are aren't was wasn't were weren't don't doesn't "
        "didn't hasn't haven't i'm i'd we're we've we'd they them their here it's its that's how's where's "
        "whom whose whats hows as like into out off under above below between among across through via "
        "quarterly monthly annual annually yearly weekly daily period periods date dates far usd dollars "
        "amount amounts value values volume size status insurance book portfolio account accounts underwrite "
        "underwrites underwrote underwritten underwriting bind binds binding sold sell sales won win wins "
        "performance performing results result summary overview breakdown split mix rank ranking ranked "
        "group grouped big bigger small smaller large larger high higher low lower good well bad numbers "
        "number figure figures data dashboard moment glance detail full brief terms progress review "
        "agreed agree live".split()
    )
)
# For the word after in/for/from/at: "new" and "us" are places there ("in new york", "in the us").
_KNOWN_AFTER_PREP = _KNOWN - {"new", "us"}
_WORD = re.compile(r"[A-Za-z0-9]+(?:['&-][A-Za-z0-9]+)*")
_PREP_WORD = r"[a-z0-9][a-z0-9'&.-]*"
_AFTER_PREP = re.compile(
    rf"(?<![\w\x00])(?:in|for|from|at)\s+(?:(?:the|a|an)\s+)?({_PREP_WORD})(?:\s+({_PREP_WORD}))?(?![\w\x00])"
)


def _unknown_terms(q: _Question, candidate_spans: list[tuple[int, int]]) -> list[str]:
    """Words no rule read that look like a name or place: (a) capitalised or all-caps words
    outside _KNOWN, joined into runs ("New York", "Acme Corp"); (b) the word after in / for /
    from / at when it isn't known, for lowercase places ("in new york", "in texas")."""
    orig = "".join(q.orig)
    terms: list[tuple[int, int]] = []

    # (a) runs of capitalised words separated only by spaces
    runs: list[list[re.Match]] = []
    for mt in _WORD.finditer(orig):
        if not mt.group()[0].isupper():
            runs.append([])
            continue
        if runs and runs[-1] and orig[runs[-1][-1].end() : mt.start()].strip(" ") == "":
            runs[-1].append(mt)
        else:
            runs.append([mt])
    for run in runs:
        unknown = [i for i, mt in enumerate(run) if mt.group().lower() not in _KNOWN]
        if not unknown:
            continue
        first, last = unknown[0], unknown[-1]
        if first > 0 and run[first - 1].group().lower() == "new":  # "New York", "New Jersey"
            first -= 1
        start, end = run[first].start(), run[last].end()
        # the rest of a partly matched client name ("Gulf Coast Energy Tradng") goes to the clarify
        if any(orig[e:start].strip(" ") == "" and e <= start for _, e in candidate_spans):
            continue
        terms.append((start, end))

    # (b) the word after a preposition, lowercase included
    lower = "".join(q.lower)
    for mt in _AFTER_PREP.finditer(lower):
        w1, w2 = (mt.group(1) or "").rstrip("."), (mt.group(2) or "").rstrip(".")
        if w1 == "new":
            if not w2 or w2 in _KNOWN_AFTER_PREP:
                continue
            span = (mt.start(1), mt.start(2) + len(w2))
        elif w1 in _KNOWN_AFTER_PREP or w1.isdigit():
            continue
        elif w2 and w2 not in _KNOWN_AFTER_PREP and not w2.isdigit():
            span = (mt.start(1), mt.start(2) + len(w2))
        else:
            span = (mt.start(1), mt.start(1) + len(w1))
        if not any(s < span[1] and span[0] < e for s, e in terms):
            terms.append(span)
    return [orig[s:e] for s, e in sorted(terms)]


def extract(question: str, vocab: Vocab, as_of: pd.Timestamp) -> Extracted:
    q = _Question(question)
    found = _Found()

    # (1) full client names, longest first; (2) broker full names. Both removed from text.
    _match_names(q, found, "client_name", {c.lower(): c for c in vocab.clients}, remove=True)
    for broker in sorted(vocab.brokers, key=len, reverse=True):
        suffix = _NOT_DIRECT_WRITTEN if broker == "Direct" else ""
        if matches := q.take(_words(_phrase(broker) + suffix), remove=True):
            found.add("broker", broker, matches)

    # (3) underwriters by surname (or "A. Gupta").
    for uw in vocab.underwriters:
        *initials, surname = uw.split()
        prefix = rf"(?:{_phrase(' '.join(initials))}\s*)?" if initials else ""
        if matches := q.take(_words(prefix + re.escape(surname.lower()))):
            found.add("underwriter", uw, matches)

    # (4) comparison phrases, removed. "vs <year>" compares only against last year.
    compare_last_year = False
    period_conflicts: list[str] = []
    for mt in q.take(_COMPARISON, remove=True):
        if mt.group(1) and int(mt.group(1)) != as_of.year - 1:
            period_conflicts.append(mt.group())
        else:
            compare_last_year = True

    # Partial client names: only when no full name matched.
    candidates, candidate_spans = ([], []) if "client_name" in found.values else _client_candidates(q, vocab)

    # (5) regions, countries, lines of business, business type. An all-caps question
    # can't tell "US" from "us": that "US" is reported as a region conflict, never dropped.
    caps_us = False
    if matches := q.take(_US_CASE_SENSITIVE, case_sensitive=True):
        if question.isupper():
            caps_us = True
        else:
            found.add("region", "US", matches)
    if matches := q.take(_IN_THE_US):
        found.add("region", "US", matches)
    _match_names(q, found, "region", _REGION_SYNONYMS)
    _match_names(q, found, "country", {c.lower(): c for c in vocab.countries})
    lobs = {k: v for k, v in _LOB_SYNONYMS.items() if v in vocab.lobs} | {lob.lower(): lob for lob in vocab.lobs}
    _match_names(q, found, "line_of_business", lobs)
    for pattern, value in _BUSINESS_TYPE:
        if matches := q.take(pattern, remove=True):
            found.add("business_type", value, matches)

    filters, conflicts = found.resolve()
    if caps_us:
        regions = found.values.get("region", [])
        if regions != ["US"]:  # "USA"/"united states" elsewhere already settle it
            filters.pop("region", None)
            conflicts["region"] = list(dict.fromkeys(regions + ["US"]))

    # (6) periods.
    named, forecast, out_of_range, unsupported = _periods(q, as_of)
    period: Period | None = None
    period_key: str | None = None
    period_options: dict[str, tuple[str, Period]] = {}
    distinct = {(p.start, p.end): (k, p) for k, p in named}
    if len(distinct) > 1 or period_conflicts:
        conflicts["period"] = period_conflicts + [p.label for _, p in distinct.values()]
        period_options = {p.label: (k, p) for k, p in distinct.values()}
    elif len(distinct) == 1:
        period_key, period = next(iter(distinct.values()))

    # (7) grouping and top N.
    by = list(dict.fromkeys(_group_field(w) for mt in q.take(GROUP_BY) for w in mt.groups() if w))
    source = "".join(q.lower)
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
        if period is None:
            period_key = "trend"
            period = periods.make("since Jan 1, 2025", TREND_START, as_of)

    # A time word nobody read means the period would be a guess: report it instead.
    if unsupported:
        unparsed_period: str | None = unsupported[0]
    elif mt := _TIME_WORD.search(source):
        unparsed_period = q.phrase_around(mt.start())
    else:
        unparsed_period = None
    if forecast or out_of_range or unparsed_period or "period" in conflicts:
        period, period_key = None, None

    top_n: int | None = None
    if mt := _TOP_N.search(source):
        n = mt.group(1)
        top_n = int(n) if n.isdigit() else _NUMBER_WORDS[n]
    elif _TOP_ONE.search(source):
        top_n = 1
    elif group_by in ("client_name", "broker") and TOP_WORD.search(source):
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
        unparsed_period=unparsed_period,
        period_options=period_options,
        negated=_negated(q, found.spans),
        unknown_terms=_unknown_terms(q, candidate_spans),
    )
