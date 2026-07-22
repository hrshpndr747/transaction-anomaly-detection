from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from anomaly_platform.pipeline import run_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local transaction anomaly-detection simulation."
    )
    parser.add_argument("--transactions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anomaly-rate", type=float, default=0.025)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.transactions < 100:
        raise SystemExit("--transactions must be at least 100.")
    if not 0 < args.anomaly_rate < 0.5:
        raise SystemExit("--anomaly-rate must be between 0 and 0.5.")

    metrics = run_simulation(
        n_transactions=args.transactions,
        seed=args.seed,
        anomaly_rate=args.anomaly_rate,
        output_dir=ROOT,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
