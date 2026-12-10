# Ask box: design

**Status:** agreed in conversation 2026-12-10; implementation plan in
`docs/superpowers/plans/2026-12-10-ask-box.md`.

## Problem

Execs (CEO, CFO, Head of Underwriting, Head of Sales) ask the same questions every
Monday. They want one number, said plainly, that matches the dashboard, and they
always ask where it came from. A wrong number is unacceptable; "I can't answer that"
is fine. Last month a spreadsheet number that included test policies reached the board.

The questions they actually asked:

- "where are we for the year? and vs last year?"
- "what closed last week"
- "are we on plan" / "how far behind plan is energy"
- "biggest clients this year?" ... then "ok and just APAC"
- "how much LATAM have we done"
- "what's our actual revenue, not the gross number"
- "is the bind rate getting better or worse"
- "biggest deal last quarter"
- "what's sitting in pipeline"
- "what's up for renewal before year end"
- "who's sending us the most business" (meaning brokers)
- "how much have we done with Gulf Coast Energy Trading?" ... then "same thing but just this quarter"
- "loss ratio?" (can't answer: claims are in a different system)
- "why is energy so far behind?"

## Constraints

- **The shipped tool uses only the firm's local model** (Security / Legal: client and
  policy data must not go to outside AI APIs). A llamafile serves an OpenAI-compatible
  API at `http://127.0.0.1:8080/v1`, model `local` (Qwen3 0.6B Q4_K_M, llamafile 0.9.3).
- Every number comes from `metrics.py`, which already applies the data notes: latest
  version only, test policies removed, FX at the bound month, only `bound` counts,
  canonical regions, blank broker = Direct, premium dated by `bound_date`, plan
  prorated by day.
- Client names are distinct as written ("Grand Lakes Resorts" and "Grand Lakes Ski
  Resort" are two clients). Match exact names only.
- The data's as-of date comes from `metrics.as_of_date()` (2026-10-11, a Sunday),
  never the system clock.

## What we measured (2026-12-10, local server)

- `response_format` / `json_schema` are ignored by this server; `extra_body={"grammar": ...}`
  (GBNF) is enforced: valid output every time, ~0.3 s per question.
- Filling a full query, the model set region "US" on every question and got period
  and grouping mostly wrong. Choosing only the question type: 3 of 15 correct.
- Conclusion: the model cannot be trusted to read questions. Rules do the reading;
  the model is a fallback whose guess a person confirms before any number is shown.

## Design

1. **Rule-based reader.** Matches closed vocabularies built from the data (6 lines of
   business, 4 regions and their variants, 15 countries, 7 brokers incl. Direct,
   6 underwriters, 140 clients, new/renewal) plus period phrases and question-type
   keywords. Client names are matched first and removed from the text: 23 of the 140
   names contain a line-of-business word, e.g. "Energy" in "Gulf Coast Energy Trading".
2. **Declines in code.** Loss ratio, claims, losses, profit, forecasts and "why"
   questions get a plain refusal with the reason. "Why" questions also offer the
   relevant facts.
3. **Clarify, never guess.** A partial client name that matches one or more clients
   gets "Did you mean …?" with the options. The plan only has line of business and
   month, so plan questions filtered by anything else are declined.
4. **Follow-ups.** A message with no question type of its own ("ok and just APAC",
   "same thing but just this quarter") modifies the previous query.
5. **Model fallback.** Only when the rules find no question type and there is no
   previous query. The model picks the type from a fixed list using a grammar; the
   app shows "I read this as …" with controls and waits for confirmation.
6. **Provenance.** Every answer shows the definition, the date range, the filters,
   the policy count, and the rows behind it.

## Query functions

| Metric | Returns | Date the period applies to | Default period |
|---|---|---|---|
| `premium` | bound GWP, USD | bound_date | YTD |
| `revenue` | Arbol revenue, USD (GWP shown alongside) | bound_date | YTD |
| `policies_bound` | count of bound policies | bound_date | YTD |
| `list_policies` | bound policy rows, sorted by premium, total + count | bound_date | YTD |
| `bind_rate` | bound ÷ decided quotes; cancelled = not bound | quote_date | YTD |
| `pipeline` | open quotes: total, count, rows | quote_date | all open |
| `plan_vs_actual` | plan, actual, variance, % (2026 only) | bound_date | YTD |
| `renewals_due` | bound policies expiring after the as-of date | expiry_date | next 90 days |

Shared filters: line_of_business, region, country, broker, client_name, underwriter,
business_type. Options: group_by (line_of_business, region, country, broker,
client_name, underwriter, business_type, month, quarter), top_n, compare_last_year.

## Periods (as of 2026-10-11)

| Phrase | Range |
|---|---|
| this year, YTD, for the year, (default) | 2026-01-01 – 2026-10-11 |
| vs last year (comparison) | same window one year earlier: 2025-01-01 – 2025-10-11 |
| last year, 2025 | 2025-01-01 – 2025-12-31 |
| last week, last 7 days, this week | 2026-10-05 – 2026-10-11 |
| last 30 days | 2026-09-12 – 2026-10-11 |
| this month | 2026-10-01 – 2026-10-11 |
| last month | 2026-09-01 – 2026-09-30 |
| this quarter | 2026-10-01 – 2026-10-11 |
| last quarter | 2026-07-01 – 2026-09-30 |
| Q3, Q3 2025 | the quarter; no year = most recent one that has started |
| September, Sep 2025 | the month; no year = most recent one that has started |
| before year end, rest of the year (renewals) | 2026-10-12 – 2026-12-31 |
| all time, ever, in total | 2024-01-01 – 2026-10-11 |

Ranges ending after the as-of date are cut at the as-of date for everything except
renewals. Future-only ranges ("next month", "next quarter") are declined as forecasts.

## Success criteria

- Every exec question and its rewordings gives the expected query; every answered
  number matches the dashboard to the dollar.
- Wrong answers: zero. A miss must be a decline, a clarifying question, or a
  model guess waiting for confirmation.
- The app still runs if the local model server is down.
