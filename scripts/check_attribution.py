#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline


def main() -> None:
    df = load_processed()
    det = AnomalyDetector.load()
    pipeline = build_pipeline(det, df)
    scored = DetectionAgent(det, df).scored_flows
    for label in ["DoS Hulk", "PortScan", "SSH-Patator", "Bot", "DDoS"]:
        sub = scored[scored["label"] == label].sort_values("anomaly_score", ascending=False)
        if sub.empty:
            continue
        flow_id = str(sub.iloc[0]["flow_id"])
        result = pipeline.run(flow_id)
        attr = result.get("attribution") or {}
        resp = result.get("response") or {}
        print(
            f"{label}: tech={attr.get('technique_id')} "
            f"conf={float(attr.get('confidence', 0)):.2f} "
            f"action={resp.get('action')} path={result.get('path')}"
        )


if __name__ == "__main__":
    main()
