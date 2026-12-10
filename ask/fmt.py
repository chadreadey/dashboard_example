"""Money formatting, identical to usd() in app.py."""

from __future__ import annotations


def usd(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    return f"${x / 1e3:,.0f}K"
