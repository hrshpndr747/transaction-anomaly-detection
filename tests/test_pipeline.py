from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anomaly_platform.features import StatefulFeatureBuilder
from anomaly_platform.generator import SyntheticTransactionGenerator
from anomaly_platform.pipeline import run_simulation


def test_generator_and_features() -> None:
    generator = SyntheticTransactionGenerator(seed=1, n_users=10, anomaly_rate=0.1)
    builder = StatefulFeatureBuilder()
    tx = generator.next_transaction()
    features = builder.transform(tx)

    assert tx.amount > 0
    assert 0 <= tx.merchant_risk <= 1
    assert "log_amount" in features
    assert "country_mismatch" in features


def test_small_pipeline(tmp_path: Path) -> None:
    metrics = run_simulation(
        n_transactions=500,
        seed=7,
        anomaly_rate=0.05,
        output_dir=tmp_path,
    )
    assert metrics["transactions"] == 500
    assert (tmp_path / "data" / "transactions_scored.csv").exists()
    assert (tmp_path / "reports" / "metrics.json").exists()
