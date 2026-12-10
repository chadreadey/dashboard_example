"""Shared contract for the Ask box: what a question can be translated into."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

METRICS = (
    "premium",
    "revenue",
    "policies_bound",
    "list_policies",
    "bind_rate",
    "pipeline",
    "plan_vs_actual",
    "renewals_due",
)
FILTER_FIELDS = ("line_of_business", "region", "country", "broker", "client_name", "underwriter", "business_type")
GROUP_FIELDS = FILTER_FIELDS + ("month", "quarter")


@dataclass
class Period:
    start: pd.Timestamp
    end: pd.Timestamp
    label: str


@dataclass
class QuerySpec:
    metric: str
    period: Period | None = None  # None -> the metric's default period
    filters: dict[str, str] = field(default_factory=dict)
    group_by: str | None = None
    top_n: int | None = None
    compare_last_year: bool = False

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"unknown metric: {self.metric!r}")
        for key in self.filters:
            if key not in FILTER_FIELDS:
                raise ValueError(f"unknown filter field: {key!r}")
        if self.group_by is not None and self.group_by not in GROUP_FIELDS:
            raise ValueError(f"unknown group_by: {self.group_by!r}")
