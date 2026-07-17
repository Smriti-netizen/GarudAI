#!/usr/bin/env python3
"""Run ~20 attack flows and confirm both auto-contain and human escalate appear."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyber_resilience.config import get_settings
from cyber_resilience.data.preprocess import load_processed
from cyber_resilience.detection.agent import DetectionAgent
from cyber_resilience.detection.model import AnomalyDetector
from cyber_resilience.graph.pipeline import build_pipeline


def main() -> None:
    # Don't burn Groq daily token quota on a 20-flow batch
    import os

    os.environ["FORCE_HEURISTIC"] = "1"

    settings = get_settings()
    print(
        f"Thresholds: AUTO_CONF={settings.response_auto_confidence} "
        f"BLAST_MAX={settings.response_blast_radius_max} "
        f"(FORCE_HEURISTIC=1 for this batch)"
    )

    df = load_processed()
    detector = AnomalyDetector.load()
    pipeline = build_pipeline(detector, df)
    scored = DetectionAgent(detector, df).scored_flows
    attacks = scored[scored["is_attack"] == 1].sort_values(
        "anomaly_score", ascending=False
    )

    # Mix early campaign IPs with high-severity random attacks
    preferred = attacks[
        attacks["src_ip"].astype(str).isin(
            ["192.168.10.201", "192.168.10.202", "192.168.10.203", "192.168.10.204"]
        )
    ]
    other = attacks[~attacks.index.isin(preferred.index)]
    sample = pd_concat_head(preferred, 8, other, 12)

    counts: Counter[str] = Counter()
    rows = []
    for flow_id in sample["flow_id"].astype(str).tolist():
        result = pipeline.run(flow_id)
        if not result.get("escalated"):
            continue
        resp = result.get("response") or {}
        action = resp.get("action", "none")
        counts[action] += 1
        camp = result.get("campaign_summary") or {}
        rows.append(
            {
                "flow_id": flow_id,
                "src_ip": (result.get("detection") or {}).get("src_ip"),
                "technique": (result.get("attribution") or {}).get("technique_id"),
                "stage": camp.get("current_stage"),
                "attr_conf": (result.get("attribution") or {}).get("confidence"),
                "blast": resp.get("blast_radius"),
                "action": action,
            }
        )

    print(f"Decisions on {len(rows)} escalated flows:")
    for r in rows:
        print(
            f"  {r['src_ip']} {r['technique']} stage={r['stage']} "
            f"conf={float(r['attr_conf'] or 0):.2f} blast={float(r['blast'] or 0):.2f} "
            f"-> {r['action']}"
        )
    print("Counts:", dict(counts))

    auto = counts.get("auto_contain_simulated", 0)
    human = counts.get("escalate_human", 0)
    if auto < 1 or human < 1:
        print("FAIL: need both auto_contain_simulated and escalate_human in the batch.")
        sys.exit(1)
    print("OK: genuine mix of auto-contain and human escalation.")


def pd_concat_head(preferred, n_pref, other, n_other):
    import pandas as pd

    parts = []
    if not preferred.empty:
        parts.append(preferred.head(n_pref))
    if not other.empty:
        parts.append(other.head(n_other))
    if not parts:
        raise SystemExit("No attack flows available")
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    main()
