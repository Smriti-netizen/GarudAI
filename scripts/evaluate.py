#!/usr/bin/env python3
"""Evaluate a saved Isolation Forest against labeled flows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.model import AnomalyDetector


def main() -> None:
    settings = get_settings()
    df = load_processed()
    detector = AnomalyDetector.load()
    metrics = detector.evaluate(df)
    detector.save_metrics(metrics)
    print(json.dumps(metrics.to_dict(), indent=2))
    print(f"Wrote {settings.metrics_path}")


if __name__ == "__main__":
    main()
