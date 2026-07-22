from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "transactions_scored.csv"

app = FastAPI(
    title="Transaction Anomaly Detection API",
    version="0.1.0",
    description="Serves transactions and alerts produced by the local simulation.",
)


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="No scored data found. Run `python run_local.py` first.",
        )
    return pd.read_csv(DATA_PATH)


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {"status": "ok", "data_available": DATA_PATH.exists()}


@app.get("/alerts")
def alerts(
    limit: int = Query(default=20, ge=1, le=500),
    minimum_score: float = Query(default=0.35, ge=0.0, le=1.0),
) -> list[dict]:
    df = load_data()
    result = (
        df[df["combined_score"] >= minimum_score]
        .sort_values(["combined_score", "event_time"], ascending=[False, False])
        .head(limit)
    )
    return result.to_dict(orient="records")


@app.get("/transactions")
def transactions(
    limit: int = Query(default=20, ge=1, le=500),
) -> list[dict]:
    df = load_data()
    result = df.sort_values("event_time", ascending=False).head(limit)
    return result.to_dict(orient="records")
