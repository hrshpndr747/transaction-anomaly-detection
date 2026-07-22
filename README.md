# Streaming Transaction Anomaly Detection Platform

A portfolio-grade data science and ML engineering project that simulates payment
transactions, creates stateful behavioural features, compares a rules baseline
with an Isolation Forest model, and serves scored alerts through an API and dashboard.

## Milestone 1 included here

This starter repository deliberately begins without Kafka/Redpanda so that the
data logic and evaluation can be tested first.

```text
Synthetic transaction generator
        |
        v
Stateful feature builder
        |
        +--> Rule-based baseline
        |
        +--> Isolation Forest
        |
        v
Combined risk score --> CSV --> FastAPI / Streamlit
```

The generator creates hidden ground-truth labels only for offline evaluation.
The detection components never receive those labels.

## Set up

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the simulation

```bash
python run_local.py --transactions 5000 --seed 42
```

Outputs:

- `data/transactions_scored.csv`
- `reports/metrics.json`

## Start the dashboard

```bash
streamlit run dashboard.py
```

## Start the API

```bash
uvicorn api:app --reload
```

Routes:

- `GET /health`
- `GET /alerts?limit=20`
- `GET /transactions?limit=20`

## Recommended next milestones

1. Replace the local loop with Redpanda topics:
   - `transactions.raw`
   - `transactions.scored`
   - `alerts.high_risk`
2. Store transactions and alerts in PostgreSQL.
3. Add ADWIN-based drift monitoring.
4. Add model-version tracking and periodic retraining.
5. Containerize the producer, consumer, API, dashboard, database, and broker.
6. Add load testing and report events processed per second.
7. Create an analyst feedback flow for confirmed and false-positive alerts.

## Important project rule

Do not present synthetic data as real banking data. State clearly that this is
an educational fraud/anomaly-detection simulation.
