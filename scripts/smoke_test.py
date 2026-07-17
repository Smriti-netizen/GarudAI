#!/usr/bin/env python3
"""Smoke test: detection -> attribution -> campaign -> response."""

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
    detector = AnomalyDetector.load()
    metrics = detector.evaluate(df)
    assert 0.0 <= metrics.f1 <= 1.0

    pipeline = build_pipeline(detector, df)

    # Prefer a scripted campaign attacker if present
    scored = DetectionAgent(detector, df).scored_flows
    campaign_pool = scored[
        (scored["is_attack"] == 1) & (scored["src_ip"].astype(str) == "192.168.10.201")
    ]
    if not campaign_pool.empty:
        flow_id = str(
            campaign_pool.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"]
        )
    else:
        flow_id = DetectionAgent(detector, df).pick_demo_attack_flow()

    result = pipeline.run(flow_id)

    assert result.get("detection") is not None
    assert "detection" in result.get("path", [])
    if result.get("escalated"):
        assert result.get("attribution") is not None
        assert result.get("response") is not None
        assert result["attribution"]["technique_id"].startswith("T")
        assert "campaign_linking" in result.get("path", [])
        assert "campaign_reasoning" in result.get("path", [])
        attr_source = str(result["attribution"].get("source", ""))
        assert attr_source.startswith("classifier") or attr_source.startswith("heuristic"), (
            f"Unexpected attribution source: {attr_source}"
        )
        summary = result.get("campaign_summary") or {}
        assert summary.get("current_stage") is not None
        assert summary.get("narrative")

        # Multi-flow campaigns should expose more than one event when src_ip is shared
        tl = result.get("campaign_timeline") or {}
        events = tl.get("events") or []
        if str(result["detection"].get("src_ip")) == "192.168.10.201":
            assert len(events) >= 2, "Expected multi-event campaign for 192.168.10.201"

    quiet_id = str(scored.sort_values("anomaly_score").iloc[0]["flow_id"])
    quiet = pipeline.run(quiet_id)
    if not quiet.get("escalated"):
        assert "attribution" not in quiet.get("path", [])

    # Bulk campaign index should include at least one attacker
    campaigns = pipeline.get_all_campaign_summaries()
    assert isinstance(campaigns, dict)
    assert len(campaigns) >= 1

    print("SMOKE OK")
    print(
        f"detector_f1={metrics.f1:.3f} demo_flow={flow_id} "
        f"path={result.get('path')} campaigns={len(campaigns)}"
    )
    if result.get("attribution"):
        a = result["attribution"]
        print(
            f"attribution: source={a.get('source')} "
            f"label={a.get('predicted_label')} "
            f"technique={a.get('technique_id')} conf={a.get('confidence')}"
        )
    if result.get("campaign_summary"):
        cs = result["campaign_summary"]
        print(
            f"campaign: stage={cs.get('current_stage')} "
            f"next={cs.get('predicted_next_tactic')} "
            f"tech={cs.get('predicted_technique_id')} "
            f"source={cs.get('source')}"
        )


if __name__ == "__main__":
    main()
