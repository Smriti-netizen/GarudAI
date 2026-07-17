#!/usr/bin/env python3
"""Train supervised Random Forest attack classifier (held-out stratified eval)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.attribution.classifier import AttackClassifier


def main() -> None:
    settings = get_settings()
    df = load_processed()
    print(f"Loaded {len(df):,} flows from {settings.processed_csv}")

    clf = AttackClassifier()
    clf, metrics, train_df, test_df = clf.fit_eval_split(df, test_size=0.25)
    metrics.n_train = len(train_df)
    metrics.n_test = len(test_df)

    model_path = clf.save()
    metrics_path = clf.save_metrics(metrics)

    print(f"Train={len(train_df):,} | test={len(test_df):,} | classes={len(clf.classes_)}")
    print(f"Model saved -> {model_path}")
    print(f"Metrics saved -> {metrics_path}")
    print(
        json.dumps(
            {
                "accuracy": metrics.accuracy,
                "macro_f1": metrics.macro_f1,
                "weighted_f1": metrics.weighted_f1,
                "labels": metrics.labels,
                "per_class_f1": {k: v["f1"] for k, v in metrics.per_class.items()},
                "note": metrics.note,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
