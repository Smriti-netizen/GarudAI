#!/usr/bin/env python3
"""Train Isolation Forest with train/calib/test splits; persist model + metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.model import AnomalyDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Isolation Forest detector.")
    parser.add_argument("--contamination", type=float, default=None)
    args = parser.parse_args()

    settings = get_settings()
    df = load_processed()
    print(f"Loaded {len(df):,} flows from {settings.processed_csv}")

    detector = AnomalyDetector(contamination=args.contamination)
    detector, train_df, calib_df, test_df = detector.fit_with_splits(df)
    metrics = detector.evaluate(test_df, eval_split="held_out_test")
    model_path = detector.save()
    metrics_path = detector.save_metrics(metrics)

    print(
        f"Splits -> train={len(train_df):,} calib={len(calib_df):,} "
        f"test={len(test_df):,} (threshold calibrated on calib only)"
    )
    print(f"Model saved -> {model_path}")
    print(f"Metrics saved -> {metrics_path}")
    print(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
