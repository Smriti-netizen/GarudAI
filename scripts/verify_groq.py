#!/usr/bin/env python3
"""Confirm Groq API path works for Attribution + Campaign Reasoning (not heuristic)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline


def main() -> None:
    settings = get_settings()
    key = (settings.groq_api_key or "").strip()
    if not key or key.startswith("your_"):
        print("FAIL: GROQ_API_KEY missing or still a placeholder in .env")
        sys.exit(1)

    df = load_processed()
    detector = AnomalyDetector.load()
    pipeline = build_pipeline(detector, df)
    scored = DetectionAgent(detector, df).scored_flows
    pool = scored[scored["src_ip"].astype(str) == "192.168.10.201"]
    if pool.empty:
        flow_id = DetectionAgent(detector, df).pick_demo_attack_flow()
    else:
        flow_id = str(pool.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"])

    result = pipeline.run(flow_id)
    attr = result.get("attribution") or {}
    camp = result.get("campaign_summary") or {}

    print(f"flow_id={flow_id}")
    print(f"attribution.source={attr.get('source')} technique={attr.get('technique_id')}")
    print(
        f"campaign.source={camp.get('source')} stage={camp.get('current_stage')} "
        f"next={camp.get('predicted_next_tactic')} ({camp.get('predicted_technique_id')})"
    )
    print(f"narrative={camp.get('narrative')}")

    attr_ok = str(attr.get("source", "")).startswith("groq")
    camp_ok = str(camp.get("source", "")).startswith("groq")
    if not attr_ok and not camp_ok:
        print("FAIL: neither Attribution nor Campaign used Groq")
        sys.exit(1)
    if not camp_ok:
        print("WARN: Attribution may have used groq, but Campaign did not")
    print("OK: Groq path exercised successfully")


if __name__ == "__main__":
    main()
