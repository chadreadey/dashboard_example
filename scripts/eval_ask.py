"""Run the rule-based reader over the evaluation cases and the adversarial cases and score it.

    ../.venv/bin/python scripts/eval_ask.py              # rules only
    ../.venv/bin/python scripts/eval_ask.py --with-llm   # also ask the local model about "no_intent" unknowns

One line per case:
  OK     the reader did what the case expects (the expected query, or a decline / clarify / unknown)
  MISS   no answer where an answer was expected (safe, but a gap)
  WRONG  an answer whose query differs from the expected one, or an answer where none was expected

One summary line per list. In the adversarial list (questions once answered with a wrong
number) no case expects an answer, so any answer is WRONG.

Exits 1 if any case in either list is WRONG: a wrong number is worse than no answer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

import metrics as m  # noqa: E402
from ask import llm, periods  # noqa: E402
from ask.eval_cases import ADVERSARIAL, CASES, Case  # noqa: E402
from ask.reader import Clarify, Decline, Read, Unknown, read  # noqa: E402
from ask.spec import QuerySpec  # noqa: E402
from ask.vocab import Vocab  # noqa: E402


def _kind(result) -> str:
    """What the user would see: an answer, a decline/clarify, or a model guess ("unknown")."""
    if isinstance(result, Read):
        return "answer"
    if isinstance(result, (Decline, Clarify)):
        return "declined/clarified"
    if isinstance(result, Unknown):
        # a named reason ("average", "lost", ...) is declined with that reason, never guessed
        return "unknown" if result.reason == "no_intent" else "declined/clarified"
    raise TypeError(result)


def _differences(spec: QuerySpec, expect: dict, as_of: pd.Timestamp) -> list[str]:
    diffs = []
    if spec.metric != expect["metric"]:
        diffs.append(f"metric {spec.metric} != {expect['metric']}")
    if spec.filters != expect.get("filters", {}):
        diffs.append(f"filters {spec.filters} != {expect.get('filters', {})}")
    if "start" in expect or "end" in expect:
        effective = spec.period or periods.default_for(spec.metric, as_of)
        got = (None, None) if effective is None else (effective.start, effective.end)
        want = tuple(None if expect.get(k) is None else pd.Timestamp(expect[k]) for k in ("start", "end"))
        if got != want:
            diffs.append(f"period {got} != {want}")
    for key in ("group_by", "top_n", "compare_last_year"):
        if key in expect and getattr(spec, key) != expect[key]:
            diffs.append(f"{key} {getattr(spec, key)!r} != {expect[key]!r}")
    return diffs


def _describe(result, as_of: pd.Timestamp) -> str:
    if isinstance(result, Read):
        s = result.spec
        effective = s.period or periods.default_for(s.metric, as_of)
        period = effective.label if effective else "all open quotes"
        return f"{s.metric}, {period}, filters={s.filters}, group_by={s.group_by}, top_n={s.top_n}"
    if isinstance(result, Unknown):
        return f"unknown ({result.reason})"
    return f"{type(result).__name__.lower()}: {result.message}"


def evaluate(case: Case, vocab: Vocab, as_of: pd.Timestamp):
    previous = None
    if case.previous is not None:
        prev = read(case.previous, vocab, as_of)
        previous = prev.spec if isinstance(prev, Read) else None
    result = read(case.question, vocab, as_of, previous)
    kind = _kind(result)

    if isinstance(case.expect, dict):
        if kind != "answer":
            return "MISS", result, ""
        diffs = _differences(result.spec, case.expect, as_of)
        return ("WRONG", result, "; ".join(diffs)) if diffs else ("OK", result, "")
    if kind == "answer":
        return "WRONG", result, f"expected {case.expect}, got an answer"
    note = "" if _matches(case.expect, result) else f"expected {case.expect}"
    return "OK", result, note


def _matches(expect: str, result) -> bool:
    return isinstance(result, {"decline": Decline, "clarify": Clarify, "unknown": Unknown}[expect])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-llm", action="store_true", help="send no_intent unknowns to the local model")
    args = parser.parse_args()

    raw = m.load_raw()
    df = m.clean(raw)
    as_of = m.as_of_date(raw)
    vocab = Vocab.from_df(df)

    wrong = 0
    for title, cases in (("eval cases", CASES), ("adversarial cases", ADVERSARIAL)):
        print(f"== {title}")
        wrong += _score(cases, vocab, as_of, args.with_llm, title)
        print()
    return 1 if wrong else 0


def _score(cases: list[Case], vocab: Vocab, as_of: pd.Timestamp, with_llm: bool, title: str) -> int:
    """Print one line per case and a summary line; return the number of WRONG cases."""
    counts = {"answered": 0, "correct": 0, "declined/clarified": 0, "unknown": 0, "WRONG": 0}
    guesses: list[tuple[Case, str | None]] = []
    for i, case in enumerate(cases, 1):
        label, result, note = evaluate(case, vocab, as_of)
        kind = _kind(result)
        if kind == "answer":
            counts["answered"] += 1
        else:
            counts[kind] += 1
        if label == "OK" and kind == "answer":
            counts["correct"] += 1
        if label == "WRONG":
            counts["WRONG"] += 1
        asked = f"{case.previous!r} then {case.question!r}" if case.previous else repr(case.question)
        line = f"{label:<5} {i:>2}. {asked} -> {_describe(result, as_of)}"
        print(line + (f"  [{note}]" if note else ""))
        if with_llm and isinstance(result, Unknown) and result.reason == "no_intent":
            guess = llm.classify(case.question)
            guesses.append((case, guess))
            print(f"      model says: {guess if guess is not None else 'nothing (server down or unreadable answer)'}")

    print(f"{title}: " + " | ".join(f"{k} {v}" for k, v in counts.items()))
    if with_llm:
        judged = [(c, g) for c, g in guesses if isinstance(c.expect, dict)]
        matched = sum(1 for c, g in judged if g == c.expect["metric"])
        unjudged = [g for c, g in guesses if not isinstance(c.expect, dict)]
        line = f"model on no_intent unknowns: {matched}/{len(judged)} matched a plausible metric"
        if unjudged:
            line += f" ({len(unjudged)} with no expected metric; model said: {', '.join(map(str, unjudged))})"
        print(line)
    return counts["WRONG"]


if __name__ == "__main__":
    sys.exit(main())
