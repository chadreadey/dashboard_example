"""Date-range constructors pinned to the data's as-of date (never the wall clock)."""

from __future__ import annotations

import pandas as pd

from ask.spec import Period

DATA_START = pd.Timestamp("2024-01-01")
_DAY = pd.Timedelta(days=1)


def _fmt(d: pd.Timestamp) -> str:
    return f"{d:%b} {d.day}"


def _make(phrase: str, start: pd.Timestamp, end: pd.Timestamp) -> Period:
    if start.year == end.year:
        span = f"{_fmt(start)} – {_fmt(end)}, {end.year}"
    else:
        span = f"{_fmt(start)}, {start.year} – {_fmt(end)}, {end.year}"
    return Period(start, end, f"{phrase} ({span})")


def _require_started(phrase: str, start: pd.Timestamp, as_of: pd.Timestamp) -> None:
    if start > as_of:
        raise ValueError(f"{phrase} hasn't started yet (data as of {_fmt(as_of)}, {as_of.year})")


def _capped(phrase: str, start: pd.Timestamp, natural_end: pd.Timestamp, as_of: pd.Timestamp) -> Period:
    return _make(phrase, start, min(natural_end, as_of))


def _quarter_bounds(year: int, q: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=year, month=3 * q - 2, day=1)
    return start, start + pd.offsets.QuarterEnd(0)


def _quarter_of(d: pd.Timestamp) -> tuple[int, int]:
    return d.year, (d.month - 1) // 3 + 1


def ytd(as_of: pd.Timestamp) -> Period:
    return _make("this year", pd.Timestamp(year=as_of.year, month=1, day=1), as_of)


def last_days(as_of: pd.Timestamp, n: int) -> Period:
    return _make(f"last {n} days", as_of - (n - 1) * _DAY, as_of)


def this_month(as_of: pd.Timestamp) -> Period:
    return _make("this month", as_of.replace(day=1), as_of)


def last_month(as_of: pd.Timestamp) -> Period:
    end = as_of.replace(day=1) - _DAY
    return _make("last month", end.replace(day=1), end)


def this_quarter(as_of: pd.Timestamp) -> Period:
    year, q = _quarter_of(as_of)
    start, end = _quarter_bounds(year, q)
    return _capped("this quarter", start, end, as_of)


def last_quarter(as_of: pd.Timestamp) -> Period:
    year, q = _quarter_of(as_of)
    year, q = (year - 1, 4) if q == 1 else (year, q - 1)
    start, end = _quarter_bounds(year, q)
    return _make("last quarter", start, end)


def quarter(as_of: pd.Timestamp, q: int, year: int | None = None) -> Period:
    if year is None:
        # most recent occurrence of quarter q that has started
        year = as_of.year if _quarter_bounds(as_of.year, q)[0] <= as_of else as_of.year - 1
    start, end = _quarter_bounds(year, q)
    _require_started(f"Q{q} {year}", start, as_of)
    return _capped(f"Q{q} {year}", start, end, as_of)


def month(as_of: pd.Timestamp, m: int, year: int | None = None) -> Period:
    if year is None:
        year = as_of.year if pd.Timestamp(year=as_of.year, month=m, day=1) <= as_of else as_of.year - 1
    start = pd.Timestamp(year=year, month=m, day=1)
    _require_started(f"{start:%B %Y}", start, as_of)
    return _capped(f"{start:%B %Y}", start, start + pd.offsets.MonthEnd(0), as_of)


def year(as_of: pd.Timestamp, y: int) -> Period:
    start = pd.Timestamp(year=y, month=1, day=1)
    _require_started(str(y), start, as_of)
    return _capped(str(y), start, pd.Timestamp(year=y, month=12, day=31), as_of)


def rest_of_year(as_of: pd.Timestamp) -> Period:
    return _make("rest of this year", as_of + _DAY, pd.Timestamp(year=as_of.year, month=12, day=31))


def rest_of_month(as_of: pd.Timestamp) -> Period:
    return _make("rest of this month", as_of + _DAY, as_of + pd.offsets.MonthEnd(0))


def rest_of_quarter(as_of: pd.Timestamp) -> Period:
    return _make("rest of this quarter", as_of + _DAY, _quarter_bounds(*_quarter_of(as_of))[1])


def next_days(as_of: pd.Timestamp, n: int) -> Period:
    return _make(f"next {n} days", as_of + _DAY, as_of + n * _DAY)


def all_time(as_of: pd.Timestamp) -> Period:
    return _make("all time", DATA_START, as_of)


def same_window_last_year(p: Period) -> Period:
    shift = pd.DateOffset(years=1)
    return _make("same period last year", p.start - shift, p.end - shift)


def default_for(metric: str, as_of: pd.Timestamp) -> Period | None:
    if metric == "pipeline":
        return None  # all open quotes
    if metric == "renewals_due":
        return next_days(as_of, 90)
    return ytd(as_of)
