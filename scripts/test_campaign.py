#!/usr/bin/env python3
"""Standalone sanity check for campaign linking + heuristic reasoning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline


def main() -> None:
    df = load_processed()
    detector = AnomalyDetector.load()
    pipeline = build_pipeline(detector, df)
    campaigns = pipeline.get_all_campaign_summaries()

    print(f"Attackers with campaigns: {len(campaigns)}")
    for ip in ["192.168.10.201", "192.168.10.202", "192.168.10.203", "192.168.10.204"]:
        if ip not in campaigns:
            print(f"  {ip}: MISSING")
            continue
        s = campaigns[ip]["summary"]
        print(
            f"  {ip}: events={s['event_count']} stages={s['stages_seen']} "
            f"current={s['current_stage']} next={s['predicted_next_tactic']} "
            f"({s['predicted_technique_id']}) conf={s['confidence']:.2f}"
        )
        print(f"    {s['narrative']}")

    # Sample one live pipeline run on campaign IP
    scored = pipeline.detection_agent.scored_flows
    pool = scored[scored["src_ip"].astype(str) == "192.168.10.201"]
    if not pool.empty:
        fid = str(pool.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"])
        result = pipeline.run(fid)
        print("\nLive run path:", " -> ".join(result.get("path", [])))
        print(json.dumps(result.get("campaign_summary"), indent=2, default=str)[:1200])


if __name__ == "__main__":
    main()
