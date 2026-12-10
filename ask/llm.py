"""Fallback for questions the rules can't place: ask a small LOCAL model which metric it is about.

Client and policy data must never leave the machine, so this only talks to the local
llamafile server (OpenAI-compatible); there is no hosted endpoint and no real API key.
The server ignores response_format/json_schema and enforces only a GBNF `grammar`, so the
answer is constrained that way. The result is a guess: the app shows it for the user to confirm.
"""

from __future__ import annotations

import re

import openai

from ask.spec import METRICS

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
_CHOICES = (*METRICS, "unsupported")
GRAMMAR = "root ::= " + " | ".join(f'"{m}"' for m in _CHOICES)

_SYSTEM = """Pick the one metric a question about an insurance book is asking for. Answer with the metric name only.
premium: premium, written, gwp, gross, how much, where are we
revenue: revenue, what we keep, our cut, not the gross
policies_bound: how many policies, how many deals, bound
list_policies: which policies, what closed, what did we bind, list
bind_rate: bind rate, hit rate, conversion
pipeline: pipeline, open quotes, quoted, not yet bound, sitting
plan_vs_actual: plan, target, budget
renewals_due: renewals, up for renewal, expiring
unsupported: loss ratio, claims, profit, forecasts, why questions"""

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def classify(question: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 10.0) -> str | None:
    """One of METRICS or "unsupported"; None when the server is down, slow, or answers off-list."""
    try:  # a guess is optional: whatever goes wrong (transport, status, malformed reply), there is no guess
        client = openai.OpenAI(base_url=base_url, api_key="local", timeout=timeout, max_retries=0)
        resp = client.chat.completions.create(
            model="local",
            temperature=0,
            max_tokens=10,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": question + " /no_think"},
            ],
            extra_body={"grammar": GRAMMAR},
        )
        content = resp.choices[0].message.content
        if not isinstance(content, str):
            return None
        answer = _THINK.sub("", content).strip()
    except Exception:
        return None
    return answer if answer in _CHOICES else None
