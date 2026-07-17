from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cyber_resilience.config import LOGS_DIR, get_settings


@dataclass
class ResponseDecision:
    action: str  # "auto_contain_simulated" | "escalate_human"
    simulated_action: str | None
    escalate_to_human: bool
    blast_radius: float
    confidence: float
    reason: str
    audit_record: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "simulated_action": self.simulated_action,
            "escalate_to_human": self.escalate_to_human,
            "blast_radius": self.blast_radius,
            "confidence": self.confidence,
            "reason": self.reason,
            "audit_record": self.audit_record,
        }


# Simulated containment playbooks — never touch real infrastructure
PLAYBOOKS: dict[str, str] = {
    "T1046": "SIMULATED: rate-limit source IP and alert SOC on port-scan pattern",
    "T1498": "SIMULATED: blackhole high-volume source prefixes at edge ACL (dry-run log)",
    "T1499": "SIMULATED: enable syn-cookie / connection throttle on target service (dry-run)",
    "T1110": "SIMULATED: temporary lockout + MFA challenge on targeted auth service (dry-run)",
    "T1190": "SIMULATED: WAF rule draft for suspicious HTTP payloads (pending human approve)",
    "T1041": "SIMULATED: quarantine host egress for large outbound transfer (dry-run)",
    "T1048": "SIMULATED: isolate endpoint VLAN + capture PCAP (dry-run)",
    "T1095": "SIMULATED: block C2-like beacon destinations (dry-run)",
    "T1071": "SIMULATED: proxy deny-list for anomalous app-layer destinations (dry-run)",
    "T1021": "SIMULATED: restrict lateral remote-service access from source (dry-run)",
}


class ResponseAgent:
    """
    Decides auto-log simulated containment vs human escalation.

    Decision rule:
      auto if confidence >= RESPONSE_AUTO_CONFIDENCE AND blast_radius <= RESPONSE_BLAST_RADIUS_MAX
      else escalate to human review

    Blast radius weights fan-out, technique severity, and kill-chain stage depth.
    """

    def __init__(self, audit_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.audit_path = audit_path or self.settings.audit_log_path
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

    def decide(
        self,
        *,
        technique_id: str,
        technique_name: str,
        confidence: float,
        anomaly_score: float,
        src_ip: str,
        dst_ip: str,
        session_context: list[dict[str, Any]] | None = None,
        justification: str = "",
        campaign_summary: dict[str, Any] | None = None,
    ) -> ResponseDecision:
        stage_reached = 0
        if campaign_summary:
            stage_reached = int(
                campaign_summary.get("current_stage")
                or campaign_summary.get("furthest_stage")
                or 0
            )

        blast = self.estimate_blast_radius(
            anomaly_score=anomaly_score,
            session_context=session_context or [],
            technique_id=technique_id,
            stage_reached=stage_reached,
        )
        auto_ok = (
            confidence >= self.settings.response_auto_confidence
            and blast <= self.settings.response_blast_radius_max
        )
        playbook = PLAYBOOKS.get(
            technique_id,
            "SIMULATED: open incident ticket and monitor source IP (dry-run)",
        )

        if auto_ok:
            action = "auto_contain_simulated"
            escalate = False
            reason = (
                f"Confidence {confidence:.2f} >= {self.settings.response_auto_confidence:.2f} "
                f"and blast radius {blast:.2f} <= {self.settings.response_blast_radius_max:.2f}; "
                f"logging simulated containment for {technique_id}."
            )
            if stage_reached:
                reason += f" Kill-chain stage reached: {stage_reached}/7."
            simulated = playbook
        else:
            action = "escalate_human"
            escalate = True
            reasons = []
            if confidence < self.settings.response_auto_confidence:
                reasons.append(
                    f"confidence {confidence:.2f} below auto threshold "
                    f"{self.settings.response_auto_confidence:.2f}"
                )
            if blast > self.settings.response_blast_radius_max:
                reasons.append(
                    f"blast radius {blast:.2f} exceeds max "
                    f"{self.settings.response_blast_radius_max:.2f}"
                )
            if stage_reached >= 4:
                reasons.append(
                    f"attacker already at kill-chain stage {stage_reached}/7"
                )
            reason = "Human-in-the-loop required: " + "; ".join(reasons) + "."
            simulated = None

        audit = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "escalate_to_human": escalate,
            "technique_id": technique_id,
            "technique_name": technique_name,
            "confidence": confidence,
            "blast_radius": blast,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "anomaly_score": anomaly_score,
            "stage_reached": stage_reached,
            "campaign_narrative": (campaign_summary or {}).get("narrative"),
            "simulated_action": simulated,
            "reason": reason,
            "attribution_justification": justification,
        }
        self._append_audit(audit)

        return ResponseDecision(
            action=action,
            simulated_action=simulated,
            escalate_to_human=escalate,
            blast_radius=blast,
            confidence=confidence,
            reason=reason,
            audit_record=audit,
        )

    @staticmethod
    def estimate_blast_radius(
        *,
        anomaly_score: float,
        session_context: list[dict[str, Any]],
        technique_id: str,
        stage_reached: int = 0,
    ) -> float:
        """
        0-1 blast radius from fan-out + severity + kill-chain depth.
        O(n) in session context size.
        """
        unique_dst = {c.get("dst_ip") for c in session_context if c.get("dst_ip")}
        # Softer fanout so early-stage, focused attackers can auto-contain in demos
        fanout = min(1.0, len(unique_dst) / 25.0)
        impact_boost = 0.15 if technique_id in {"T1498", "T1499", "T1041"} else 0.0
        stage_term = 0.10 * (max(0, min(7, stage_reached)) / 7.0)
        return max(
            0.0,
            min(1.0, 0.40 * anomaly_score + 0.30 * fanout + impact_boost + stage_term),
        )

    def _append_audit(self, record: dict[str, Any]) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def read_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(encoding="utf-8").strip().splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        return records[-limit:]
