"""Premium metrics used by the exec dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

DATE_COLS = ["quote_date", "bound_date", "effective_date", "expiry_date", "updated_at"]

# The policy system uses several spellings for the same region. Every label seen in
# the export must be listed here; an unknown one fails loudly in clean() instead of
# showing up as an extra bar on the region chart.
REGION_MAP = {
    "US": "US",
    "USA": "US",
    "LATAM": "LATAM",
    "LatAm": "LATAM",
    "Latin America": "LATAM",
    "APAC": "APAC",
    "Asia Pacific": "APAC",
    "EMEA": "EMEA",
}


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "policies.csv", parse_dates=DATE_COLS)


def load_fx() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "fx_rates.csv")


def load_plan() -> pd.DataFrame:
    """Finance's monthly GWP targets (USD) per line of business, from plan_2026.csv."""
    plan = pd.read_csv(DATA_DIR / "plan_2026.csv")
    dupes = plan[plan.duplicated(["month", "line_of_business"], keep=False)]
    if not dupes.empty:
        raise ValueError(f"Duplicate plan rows: {dupes[['month', 'line_of_business']].values.tolist()}")
    return plan


def as_of_date(raw: pd.DataFrame | None = None) -> pd.Timestamp:
    raw = load_raw() if raw is None else raw
    return raw["updated_at"].max().normalize()


def clean(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    raw = load_raw() if raw is None else raw
    df = raw[~raw["is_test"]].copy()

    df = df.sort_values(["policy_id", "version"]).drop_duplicates("policy_id", keep="last")

    df["broker"] = df["broker"].fillna("Direct")

    unknown = set(df["region"].dropna()) - set(REGION_MAP)
    if unknown:
        raise ValueError(f"Unmapped region labels: {sorted(unknown)}; add them to REGION_MAP")
    df["region"] = df["region"].map(REGION_MAP)

    fx = load_fx()
    df["fx_month"] = df["bound_date"].fillna(df["quote_date"]).dt.strftime("%Y-%m")
    df = df.merge(fx, how="left", left_on=["fx_month", "currency"], right_on=["month", "currency"])
    missing = df[df["units_per_usd"].isna()]
    if not missing.empty:
        pairs = sorted(set(zip(missing["fx_month"], missing["currency"])))
        raise ValueError(f"No FX rate for (month, currency): {pairs}")
    df["premium_usd"] = df["premium_local"] / df["units_per_usd"]
    df["arbol_revenue_usd"] = df["premium_usd"] * df["arbol_fee_pct"]

    return df.drop(columns=["month", "fx_month"]).reset_index(drop=True)


def bound(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "bound"]


def _in_range(s: pd.Series, start, end) -> pd.Series:
    return (s >= pd.Timestamp(start)) & (s <= pd.Timestamp(end))


def gwp(df: pd.DataFrame, start, end) -> float:
    b = bound(df)
    return float(b.loc[_in_range(b["bound_date"], start, end), "premium_usd"].sum())


def arbol_revenue(df: pd.DataFrame, start, end) -> float:
    b = bound(df)
    return float(b.loc[_in_range(b["bound_date"], start, end), "arbol_revenue_usd"].sum())


def policies_bound(df: pd.DataFrame, start, end) -> pd.DataFrame:
    b = bound(df)
    return b[_in_range(b["bound_date"], start, end)].sort_values("bound_date")


def gwp_by(df: pd.DataFrame, dim: str, start, end) -> pd.Series:
    b = policies_bound(df, start, end)
    return b.groupby(dim)["premium_usd"].sum().sort_values(ascending=False)


def monthly_gwp(df: pd.DataFrame) -> pd.DataFrame:
    b = bound(df).copy()
    b["year"] = b["bound_date"].dt.year
    b["month"] = b["bound_date"].dt.month
    return b.pivot_table(index="month", columns="year", values="premium_usd", aggfunc="sum").fillna(0.0)


def decided_quotes(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """Quotes with quote_date in range whose latest status is no longer "quoted"."""
    q = df[_in_range(df["quote_date"], start, end)]
    return q[q["status"] != "quoted"]


def bind_rate(df: pd.DataFrame, start, end) -> float:
    """Share of decided quotes (quote_date in range) whose latest status is bound.

    Cancelled policies were bound and then cancelled; like premium, they don't count
    as bound. They stay in the denominator because the quote was decided.
    """
    decided = decided_quotes(df, start, end)
    if decided.empty:
        return float("nan")
    return float((decided["status"] == "bound").mean())


def open_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "quoted"].sort_values("premium_usd", ascending=False)


def renewals_due(df: pd.DataFrame, as_of, days: int = 90, end=None) -> pd.DataFrame:
    """Bound policies expiring soon. With `end`, the window is as_of + 1 day .. end."""
    b = bound(df)
    if end is None:
        return b[_in_range(b["expiry_date"], as_of, pd.Timestamp(as_of) + pd.Timedelta(days=days))].sort_values(
            "expiry_date"
        )
    return b[_in_range(b["expiry_date"], pd.Timestamp(as_of) + pd.Timedelta(days=1), end)].sort_values("expiry_date")


def bind_rate_by_quarter(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """Bind rate per quote_date quarter ("2025Q1"), with decided and still-open quote counts."""
    q = df[_in_range(df["quote_date"], start, end)]
    label = q["quote_date"].dt.to_period("Q").astype(str)
    rows = {}
    for lab, g in q.groupby(label):
        decided = decided_quotes(g, start, end)
        rows[lab] = {
            "bind_rate": float((decided["status"] == "bound").mean()) if len(decided) else float("nan"),
            "decided": len(decided),
            "still_open": int((g["status"] == "quoted").sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["bind_rate", "decided", "still_open"])


def _daily_plan(plan: pd.DataFrame | None = None) -> pd.DataFrame:
    """Spread each monthly target evenly over the days of its month."""
    plan = load_plan() if plan is None else plan
    rows = []
    for r in plan.itertuples(index=False):
        days = pd.date_range(pd.Period(r.month, "M").start_time, pd.Period(r.month, "M").end_time.normalize())
        rows.append(
            pd.DataFrame({"date": days, "line_of_business": r.line_of_business, "plan_usd": r.plan_gwp_usd / len(days)})
        )
    return pd.concat(rows, ignore_index=True)


def plan_gwp(start, end, plan: pd.DataFrame | None = None) -> pd.Series:
    """Planned GWP per line of business for start..end (inclusive).

    Monthly targets are prorated by calendar day, so a range ending Oct 11 counts
    11/31 of October's target. Raises if the range falls outside the plan's months.
    """
    daily = _daily_plan(plan)
    if pd.Timestamp(start) < daily["date"].min() or pd.Timestamp(end) > daily["date"].max():
        raise ValueError(f"Plan covers {daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d} only")
    d = daily[_in_range(daily["date"], start, end)]
    return d.groupby("line_of_business")["plan_usd"].sum()


def plan_vs_actual(df: pd.DataFrame, start, end, plan: pd.DataFrame | None = None) -> pd.DataFrame:
    """Actual vs planned GWP per line of business, with a Total row."""
    out = pd.DataFrame(
        {"plan_usd": plan_gwp(start, end, plan), "actual_usd": gwp_by(df, "line_of_business", start, end)}
    ).fillna(0.0)
    out.loc["Total"] = out.sum()
    out["variance_usd"] = out["actual_usd"] - out["plan_usd"]
    out["pct_of_plan"] = out["actual_usd"] / out["plan_usd"]
    out.index.name = "line_of_business"
    return out
