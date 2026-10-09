# Premium Dashboard

Weekly premium dashboard for the exec team.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Layout

- `app.py` - the Streamlit dashboard
- `metrics.py` - metric definitions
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

- [ ] "Ask a question" box so people can ask anything about the data
