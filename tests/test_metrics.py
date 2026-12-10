"""Pins the data rules from the data notes, so a regression fails the test run.

Unit tests use small synthetic frames; the last block checks the real export.
"""

import math

import pandas as pd
import pytest

import metrics as m


def _row(**kw):
    base = dict(
        policy_id="P1",
        version=1,
        updated_at="2026-03-01",
        status="bound",
        client_name="Acme",
        broker="Atlas Risk Partners",
        line_of_business="Energy",
        region="US",
        country="United States",
        currency="USD",
        premium_local=1000.0,
        arbol_fee_pct=0.1,
        quote_date="2026-02-01",
        bound_date="2026-03-01",
        effective_date="2026-04-01",
        expiry_date="2027-03-31",
        is_test=False,
    )
    base.update(kw)
    return base


def _raw(*rows):
    df = pd.DataFrame(rows)
    for c in m.DATE_COLS:
        df[c] = pd.to_datetime(df[c])
    return df


@pytest.fixture
def fx(monkeypatch):
    rates = pd.DataFrame(
        {
            "month": ["2026-02", "2026-03", "2026-02", "2026-03"],
            "currency": ["USD", "USD", "EUR", "EUR"],
            "units_per_usd": [1.0, 1.0, 0.8, 0.5],
        }
    )
    monkeypatch.setattr(m, "load_fx", lambda: rates)


def test_latest_version_wins(fx):
    df = m.clean(_raw(_row(version=1, premium_local=1000.0), _row(version=2, premium_local=3000.0)))
    assert len(df) == 1
    assert df.loc[0, "premium_local"] == 3000.0


def test_latest_version_wins_regardless_of_row_order(fx):
    df = m.clean(_raw(_row(version=2, status="cancelled"), _row(version=1, status="bound")))
    assert df.loc[0, "status"] == "cancelled"


def test_test_policies_excluded(fx):
    df = m.clean(
        _raw(_row(), _row(policy_id="T1", client_name="TEST CLIENT - DO NOT USE", premium_local=25e6, is_test=True))
    )
    assert list(df["policy_id"]) == ["P1"]


def test_fx_uses_bound_month(fx):
    # EUR quoted in Feb (0.8) and bound in Mar (0.5): the bound month's rate applies.
    df = m.clean(_raw(_row(currency="EUR", premium_local=1000.0)))
    assert df.loc[0, "premium_usd"] == pytest.approx(2000.0)
    assert df.loc[0, "arbol_revenue_usd"] == pytest.approx(200.0)


def test_missing_fx_rate_fails_loudly(fx):
    with pytest.raises(ValueError, match="No FX rate"):
        m.clean(_raw(_row(currency="GBP")))


def test_blank_broker_is_direct(fx):
    df = m.clean(_raw(_row(broker=None)))
    assert df.loc[0, "broker"] == "Direct"


@pytest.mark.parametrize(
    "label, expected",
    [
        ("US", "US"),
        ("USA", "US"),
        ("LATAM", "LATAM"),
        ("LatAm", "LATAM"),
        ("Latin America", "LATAM"),
        ("APAC", "APAC"),
        ("Asia Pacific", "APAC"),
        ("EMEA", "EMEA"),
    ],
)
def test_region_labels_normalized(fx, label, expected):
    assert m.clean(_raw(_row(region=label))).loc[0, "region"] == expected


def test_unknown_region_fails_loudly(fx):
    with pytest.raises(ValueError, match="Unmapped region"):
        m.clean(_raw(_row(region="North America")))


def test_only_bound_counts_as_premium(fx):
    df = m.clean(
        _raw(
            _row(policy_id="B", status="bound"),
            _row(policy_id="C", status="cancelled"),
            _row(policy_id="Q", status="quoted", bound_date=None),
            _row(policy_id="N", status="not_taken_up", bound_date=None),
        )
    )
    assert m.gwp(df, "2026-01-01", "2026-12-31") == pytest.approx(1000.0)
    assert list(m.policies_bound(df, "2026-01-01", "2026-12-31")["policy_id"]) == ["B"]


def test_premium_counts_on_bound_date(fx):
    # Quoted in Feb, bound in Mar: counts in March, not February.
    df = m.clean(_raw(_row()))
    assert m.gwp(df, "2026-02-01", "2026-02-28") == 0.0
    assert m.gwp(df, "2026-03-01", "2026-03-31") == pytest.approx(1000.0)


def test_bind_rate_counts_cancelled_as_not_bound(fx):
    df = m.clean(
        _raw(
            _row(policy_id="B", status="bound"),
            _row(policy_id="C", status="cancelled"),
            _row(policy_id="N", status="not_taken_up", bound_date=None),
            _row(policy_id="Q", status="quoted", bound_date=None),  # still open: excluded
        )
    )
    assert m.bind_rate(df, "2026-01-01", "2026-12-31") == pytest.approx(1 / 3)


def test_bind_rate_nan_when_nothing_decided(fx):
    df = m.clean(_raw(_row(status="quoted", bound_date=None)))
    assert math.isnan(m.bind_rate(df, "2026-01-01", "2026-12-31"))


# --- the real export -------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    raw = m.load_raw()
    return raw, m.clean(raw)


def test_real_as_of_date(real):
    raw, _ = real
    assert m.as_of_date(raw) == pd.Timestamp("2026-10-11")


def test_real_one_row_per_policy_no_tests(real):
    _, df = real
    assert df["policy_id"].is_unique
    assert not df["is_test"].any()


def test_real_regions_are_canonical(real):
    _, df = real
    assert set(df["region"]) == {"US", "LATAM", "APAC", "EMEA"}


def test_real_every_row_has_usd_premium(real):
    _, df = real
    assert df["premium_usd"].notna().all()


# --- plan ------------------------------------------------------------------


@pytest.fixture
def plan():
    return pd.DataFrame(
        {
            "month": ["2026-01", "2026-01", "2026-02", "2026-02"],
            "line_of_business": ["Energy", "Agriculture", "Energy", "Agriculture"],
            "plan_gwp_usd": [3100.0, 310.0, 2800.0, 280.0],
        }
    )


def test_plan_whole_months(plan):
    p = m.plan_gwp("2026-01-01", "2026-02-28", plan)
    assert p["Energy"] == pytest.approx(5900.0)
    assert p["Agriculture"] == pytest.approx(590.0)


def test_plan_prorates_partial_month_by_day(plan):
    # Jan in full + 14 of Feb's 28 days.
    p = m.plan_gwp("2026-01-01", "2026-02-14", plan)
    assert p["Energy"] == pytest.approx(3100.0 + 1400.0)


def test_plan_range_outside_plan_fails(plan):
    with pytest.raises(ValueError, match="Plan covers"):
        m.plan_gwp("2025-12-01", "2026-01-31", plan)


def test_plan_vs_actual(fx, plan):
    df = m.clean(_raw(_row(line_of_business="Energy", premium_local=4000.0, bound_date="2026-02-15")))
    out = m.plan_vs_actual(df, "2026-02-01", "2026-02-28", plan)
    assert out.loc["Energy", "actual_usd"] == pytest.approx(4000.0)
    assert out.loc["Energy", "variance_usd"] == pytest.approx(1200.0)
    assert out.loc["Agriculture", "actual_usd"] == 0.0
    assert out.loc["Total", "plan_usd"] == pytest.approx(3080.0)
    assert out.loc["Total", "actual_usd"] == pytest.approx(4000.0)


def test_real_plan_matches_policy_data(real):
    _, df = real
    plan = m.load_plan()
    assert sorted(plan["month"].unique()) == [f"2026-{i:02d}" for i in range(1, 13)]
    assert set(plan["line_of_business"]) == set(df["line_of_business"])
    assert len(plan) == 12 * 6
    assert plan["plan_gwp_usd"].sum() == pytest.approx(70_939_000.0)
