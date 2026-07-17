#!/usr/bin/env python3
"""Run the multi-agent LangGraph pipeline on one flow (compact demo output)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline


def _compact(result: dict) -> dict:
    det = result.get("detection") or {}
    attr = result.get("attribution") or {}
    camp = result.get("campaign_summary") or {}
    resp = result.get("response") or {}
    return {
        "flow_id": result.get("flow_id"),
        "path": result.get("path"),
        "detection": {
            "src_ip": det.get("src_ip"),
            "anomaly_score": det.get("anomaly_score"),
            "escalate": det.get("escalate"),
            "label": det.get("label"),
        },
        "attribution": {
            "technique_id": attr.get("technique_id"),
            "tactic": attr.get("tactic"),
            "confidence": attr.get("confidence"),
            "source": attr.get("source"),
            "predicted_label": attr.get("predicted_label"),
        },
        "campaign": {
            "current_stage": camp.get("current_stage"),
            "predicted_next_tactic": camp.get("predicted_next_tactic"),
            "predicted_technique_id": camp.get("predicted_technique_id"),
            "confidence": camp.get("confidence"),
            "narrative": camp.get("narrative"),
            "source": camp.get("source"),
        },
        "response": {
            "action": resp.get("action"),
            "blast_radius": resp.get("blast_radius"),
            "escalate_to_human": resp.get("escalate_to_human"),
            "reason": resp.get("reason"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow-id", default=None, help="Flow id to analyze")
    parser.add_argument("--demo", action="store_true", help="Pick a high-scoring attack flow")
    parser.add_argument("--verbose", action="store_true", help="Dump full state JSON")
    args = parser.parse_args()

    df = load_processed()
    detector = AnomalyDetector.load()
    pipeline = build_pipeline(detector, df)

    flow_id = args.flow_id
    if args.demo or not flow_id:
        flow_id = DetectionAgent(detector, df).pick_demo_attack_flow()
        print(f"Demo flow_id={flow_id}")

    result = pipeline.run(flow_id)
    payload = result if args.verbose else _compact(result)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
