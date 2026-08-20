# GulfCart Agentic Analytics

Deterministic budget-vs-actual variance pipeline for **GulfCart**, a UAE quick-commerce grocery operation (Dubai, Abu Dhabi, Sharjah). Synthetic P&L lines are generated, decomposed into price and volume variance, narrated by a rule-based commentary agent, unit-tested, and independently re-checked by an audit verifier.

## Layout

```
data/       synthetic generator + gulfcart_pnl.csv
engine/     price / volume variance engine
agent/      commentary narrator (no LLM required)
audit/      independent recon and artefact checks
tests/      unittest suite
outputs/    variance table, commentary, audit log
```

## Pipeline

```bash
pip install -r requirements.txt
python data/generate_data.py
python -m engine.variance_engine
python -m unittest discover -s tests -v
python -m audit.audit_verifier
```

## Variance identities

For each line:

- Budget sales = budget qty × budget unit price (AED)
- Actual sales = actual qty × actual unit price (AED)
- Price variance = (actual price − budget price) × actual qty
- Volume variance = (actual qty − budget qty) × budget price
- Total sales variance = actual sales − budget sales

Price + volume reconciles to total sales variance (float-safe, 0.01 AED).

## Seed

`data/generate_data.py` uses seed **42** so outputs are reproducible.
