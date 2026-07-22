from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .features import StatefulFeatureBuilder
from .generator import SyntheticTransactionGenerator
from .model import RollingIsolationForest
from .rules import RuleEngine


def run_simulation(
    n_transactions: int,
    seed: int,
    anomaly_rate: float,
    output_dir: Path,
    alert_threshold: float = 0.35,
) -> dict[str, float | int]:
    generator = SyntheticTransactionGenerator(
        seed=seed,
        anomaly_rate=anomaly_rate,
    )
    feature_builder = StatefulFeatureBuilder()
    rules = RuleEngine()
    model = RollingIsolationForest(seed=seed)

    rows: list[dict] = []

    for _ in range(n_transactions):
        tx = generator.next_transaction()
        features = feature_builder.transform(tx)
        rule_score, reasons = rules.score(features, amount=tx.amount)
        model_score = model.update_and_score(features)
        combined_score = min(1.0, 0.58 * rule_score + 0.42 * model_score)

        row = tx.to_dict()
        row.update(features)
        row.update(
            {
                "rule_score": round(rule_score, 6),
                "model_score": round(model_score, 6),
                "combined_score": round(combined_score, 6),
                "rule_reasons": ",".join(reasons),
                "is_alert": int(combined_score >= alert_threshold),
            }
        )
        rows.append(row)

    df = pd.DataFrame(rows)
    y_true = df["label_is_anomaly"].astype(int)
    y_pred = df["is_alert"].astype(int)
    y_score = df["combined_score"].astype(float)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float | int] = {
        "transactions": int(len(df)),
        "generated_anomalies": int(y_true.sum()),
        "alerts": int(y_pred.sum()),
        "average_precision": round(float(average_precision_score(y_true, y_score)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_alerts_per_1000": round(float(fp / max(len(df), 1) * 1000), 3),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "alert_threshold": alert_threshold,
    }

    data_dir = output_dir / "data"
    report_dir = output_dir / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(data_dir / "transactions_scored.csv", index=False)
    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics
