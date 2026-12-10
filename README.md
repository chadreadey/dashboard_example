# Premium Dashboard

Weekly premium dashboard for the exec team.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Ask a question

The box at the bottom of the dashboard answers questions like "how much LATAM have we done" or
"top brokers this year". Rules read the question and every number comes from `metrics.py`, the
same functions behind the tiles, so an answer always matches the dashboard. Each answer shows its
period and filters, and "Where did this number come from?" lists the definition, the policy count
and the rows behind it. Questions the data can't answer (loss ratio, forecasts, "why") get a plain
"I can't answer that"; ambiguous ones (two clients called "Gulf Coast") get a clarifying question.

When no rule matches, a small local model guesses which metric is meant, and the box asks you to
confirm before showing any number. The model runs on this machine only; no question or policy data
goes to an outside AI service. Start it before the app (the box still works without it, it just
declines questions the rules can't read):

```bash
# Qwen3 0.6B as a llamafile: OpenAI-compatible server on 127.0.0.1:8080
chmod +x Qwen_Qwen3-0.6B-Q4_K_M.llamafile
./Qwen_Qwen3-0.6B-Q4_K_M.llamafile --server --nobrowser --host 127.0.0.1 --port 8080
```

### Evaluate it

`ask/eval_cases.py` holds 42 questions from the exec meetings with the query each must produce.

```bash
python scripts/eval_ask.py             # rules only; exits 1 if any answer is WRONG
python scripts/eval_ask.py --with-llm  # also shows what the local model guesses for unreadable questions
python -m pytest -q                    # full test suite, including the app via Streamlit's AppTest
```

Each case prints `OK`, `MISS` (no answer where one was expected: safe, but a gap) or `WRONG` (an
answer with the wrong query), then a summary line
`answered N | correct N | declined/clarified N | unknown N | WRONG N`.

## Layout

- `app.py` - the Streamlit dashboard
- `metrics.py` - metric definitions
- `ask/` - the Ask box: reader (rules), queries (over `metrics.py`), engine, local-model fallback
- `scripts/eval_ask.py` - scores the reader against `ask/eval_cases.py`
- `data/policies.csv` - policy export
- `data/fx_rates.csv` - monthly FX rates (local currency units per 1 USD)

## Glossary

- **Premium** - what the client pays us for a policy
- **Quote** - a price we've offered; the client hasn't agreed yet
- **Bound** - the client agreed and the policy is live
- **GWP (gross written premium)** - total premium of bound policies
- **Arbol revenue** - the part of the premium Arbol keeps (the rest goes to the investors who take the risk)
- **Bind rate** - share of quotes that end up bound

## TODO

- [x] "Ask a question" box so people can ask anything about the data
