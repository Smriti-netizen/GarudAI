from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from cyber_resilience.config import get_settings
from cyber_resilience.detection.model import AnomalyDetector


@dataclass
class DetectionDecision:
    flow_id: str
    src_ip: str
    dst_ip: str
    anomaly_score: float
    escalate: bool
    reason: str
    label: str | None = None
    features: dict[str, float] = field(default_factory=dict)
    session_context: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "anomaly_score": self.anomaly_score,
            "escalate": self.escalate,
            "reason": self.reason,
            "label": self.label,
            "features": self.features,
            "session_context": self.session_context,
        }


class DetectionAgent:
    """
    Agent 1 — scores flows and decides whether to escalate.

    Decision boundary: escalate iff anomaly_score >= threshold (or forced by context request).
    Can also expand session context for a given IP when Attribution asks for more signal.
    """

    def __init__(self, detector: AnomalyDetector, flows: pd.DataFrame) -> None:
        self.detector = detector
        self.flows = flows
        self.settings = get_settings()
        self._scored = detector.score_dataframe(flows)

    @property
    def scored_flows(self) -> pd.DataFrame:
        return self._scored

    def decide(self, flow_id: str, force_escalate: bool = False) -> DetectionDecision:
        row = self._row(flow_id)
        score = float(row["anomaly_score"])
        threshold = self.detector.score_threshold
        escalate = force_escalate or score >= threshold
        if force_escalate:
            reason = (
                f"Forced escalation after Attribution context request "
                f"(score={score:.3f}, threshold={threshold:.3f})."
            )
        elif escalate:
            reason = (
                f"Anomaly score {score:.3f} exceeds detection threshold {threshold:.3f}; "
                "session warrants attribution."
            )
        else:
            reason = (
                f"Anomaly score {score:.3f} below threshold {threshold:.3f}; "
                "treated as normal noise."
            )

        features = {
            c: float(row[c])
            for c in self.detector.feature_columns
            if c in row.index
        }
        return DetectionDecision(
            flow_id=str(row["flow_id"]),
            src_ip=str(row.get("src_ip", "unknown")),
            dst_ip=str(row.get("dst_ip", "unknown")),
            anomaly_score=score,
            escalate=escalate,
            reason=reason,
            label=str(row["label"]) if "label" in row.index else None,
            features=features,
            session_context=self.get_session_context(str(row.get("src_ip", "unknown")), minutes=10),
        )

    def get_session_context(self, src_ip: str, minutes: int = 10, limit: int = 20) -> list[dict]:
        """Return recent flows for an IP — used when Attribution requests more context."""
        df = self._scored
        subset = df[df["src_ip"].astype(str) == str(src_ip)].copy()
        if subset.empty:
            return []
        if "timestamp" in subset.columns:
            subset = subset.sort_values("timestamp")
        else:
            subset = subset.sort_values("flow_id")
        tail = subset.tail(limit)
        records = []
        for _, r in tail.iterrows():
            records.append(
                {
                    "flow_id": str(r["flow_id"]),
                    "dst_ip": str(r.get("dst_ip", "")),
                    "anomaly_score": float(r["anomaly_score"]),
                    "syn_flag_count": float(r.get("syn_flag_count", 0)),
                    "flow_packets_per_s": float(r.get("flow_packets_per_s", 0)),
                    "flow_bytes_per_s": float(r.get("flow_bytes_per_s", 0)),
                    "label": str(r.get("label", "")),
                }
            )
        return records

    def pick_demo_attack_flow(self) -> str:
        """Choose a high-scoring true-attack flow for the Streamlit walkthrough."""
        df = self._scored
        attacks = df[df["is_attack"] == 1]
        if attacks.empty:
            return str(df.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"])
        return str(attacks.sort_values("anomaly_score", ascending=False).iloc[0]["flow_id"])

    def _row(self, flow_id: str) -> pd.Series:
        hits = self._scored[self._scored["flow_id"].astype(str) == str(flow_id)]
        if hits.empty:
            raise KeyError(f"Unknown flow_id: {flow_id}")
        return hits.iloc[0]
